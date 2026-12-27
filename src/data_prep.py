"""Ingestion, integrity audit and missingness profiling for UCI Air Quality.

Pipeline
--------
1. ``load_raw``           read the workbook exactly as stored (never modified).
2. ``build_timestamp``    Date + Time -> explicit, strictly parsed datetime.
3. ``to_clean_frame``     -200 sentinel -> NaN, timestamp index, float64 columns.
4. ``complete_cases``     per-specification complete cases that KEEP the original
                          timestamps (no index reset), so chronological splits see
                          the true gaps.
5. ``run_audit``          JSON-serialisable report of every check below.

Missing-data policy (primary analysis)
--------------------------------------
* NMHC(GT) is dropped (about 90% missing, observed only in the first weeks).
* Rows are kept only where the target and every selected feature are observed.
  No imputation of the target, ever. No interpolation across sensor outages.
* Short-gap interpolation is *only quantified* (``count_recoverable_rows``);
  it is applied nowhere in this module.

Run ``python -m src.data_prep`` to print the audit and write
``results/data_audit.json``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src import config

# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #


def file_sha256(path: Path) -> str:
    """SHA-256 hex digest of a file (provenance check)."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_raw(path: Path = config.RAW_XLSX, sheet: str = config.RAW_SHEET) -> pd.DataFrame:
    """Read the raw workbook as stored and verify its column schema.

    Raises
    ------
    FileNotFoundError
        If the workbook is missing (see data/README.md for download steps).
    ValueError
        If the columns differ from ``config.RAW_COLUMNS`` (name or order).
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Raw workbook not found at {path}. See data/README.md for download steps."
        )
    raw = pd.read_excel(path, sheet_name=sheet)
    if tuple(raw.columns) != config.RAW_COLUMNS:
        raise ValueError(
            f"Unexpected columns.\n  expected: {list(config.RAW_COLUMNS)}\n  got:      {list(raw.columns)}"
        )
    return raw


# --------------------------------------------------------------------------- #
# Timestamps
# --------------------------------------------------------------------------- #


def build_timestamp(raw: pd.DataFrame) -> pd.Series:
    """Combine ``Date`` and ``Time`` into one strictly parsed datetime Series.

    ``Date`` is a datetime column at midnight; ``Time`` holds ``datetime.time``
    objects. Both are rendered to text and parsed with one explicit format, so
    any malformed value raises instead of being silently coerced to NaT.
    """
    date = raw[config.DATE_COL]
    time = raw[config.TIME_COL]
    if not pd.api.types.is_datetime64_any_dtype(date):
        raise TypeError(f"{config.DATE_COL!r} must be datetime-typed, got {date.dtype}")
    if (date != date.dt.normalize()).any():
        raise ValueError(f"{config.DATE_COL!r} carries a time-of-day component")
    if not time.map(lambda t: isinstance(t, dt.time)).all():
        raise TypeError(f"{config.TIME_COL!r} must contain only datetime.time objects")

    text = date.dt.strftime("%Y-%m-%d") + " " + time.astype(str)
    ts = pd.to_datetime(text, format=config.TIMESTAMP_FORMAT)
    return ts.rename(config.TIMESTAMP_COL)


def validate_timestamps(ts: pd.Series | pd.DatetimeIndex, freq: str = config.EXPECTED_FREQ) -> dict[str, Any]:
    """Check monotonicity, duplicates, NaT and spacing of a timestamp sequence."""
    idx = pd.DatetimeIndex(ts)
    step = pd.Timedelta(1, unit=freq)
    diffs = idx.to_series().diff().dropna()
    n_off_grid = int((diffs != step).sum())
    return {
        "n": int(len(idx)),
        "start": idx.min().isoformat() if len(idx) else None,
        "end": idx.max().isoformat() if len(idx) else None,
        "n_nat": int(idx.isna().sum()),
        "n_duplicates": int(idx.duplicated().sum()),
        "monotonic_increasing": bool(idx.is_monotonic_increasing),
        "n_diffs": int(len(diffs)),
        "n_diffs_not_equal_step": n_off_grid,
        "contiguous": bool(n_off_grid == 0 and idx.isna().sum() == 0),
        "dtype": str(idx.dtype),
    }


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #


def replace_sentinel(
    df: pd.DataFrame,
    columns: Sequence[str],
    sentinel: float = config.MISSING_SENTINEL,
) -> pd.DataFrame:
    """Return a copy with values *exactly equal* to ``sentinel`` set to NaN.

    Exact equality is deliberate: a ``< 0`` rule would destroy the legitimate
    sub-zero temperatures in ``T``. Columns are cast to float64 first so integer
    columns (``NMHC(GT)``) can hold NaN. The input is never modified.
    """
    out = df.copy()
    for col in columns:
        values = out[col].astype("float64")
        out[col] = values.mask(values == sentinel)
    return out


def to_clean_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw workbook -> float64 measurements on a contiguous hourly ``DatetimeIndex``.

    All 13 measurement columns are kept (including NMHC(GT)) so the audit can
    describe them; column selection happens in ``complete_cases``.
    """
    ts = build_timestamp(raw)
    report = validate_timestamps(ts)
    if not (report["contiguous"] and report["monotonic_increasing"] and report["n_duplicates"] == 0):
        raise ValueError(f"Timestamp integrity check failed: {report}")

    clean = replace_sentinel(raw, config.MEASUREMENT_COLUMNS)
    clean = clean.drop(columns=[config.DATE_COL, config.TIME_COL])
    # freq="h" makes pandas itself verify the hourly grid.
    clean.index = pd.DatetimeIndex(ts.to_numpy(), name=config.TIMESTAMP_COL, freq=config.EXPECTED_FREQ)
    return clean


def load_clean(path: Path = config.RAW_XLSX) -> pd.DataFrame:
    """Convenience: ``to_clean_frame(load_raw(path))``."""
    return to_clean_frame(load_raw(path))


def complete_cases(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Rows where every column in ``columns`` is observed, original timestamps kept.

    The index is NOT reset: gaps stay visible so ``TimeSeriesSplit`` boundaries
    and any ``gap`` correspond to real elapsed time ordering. The returned frame
    no longer has a regular frequency.
    """
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"Columns not in frame: {missing}")
    if len(set(columns)) != len(columns):
        raise ValueError(f"Duplicate columns requested: {list(columns)}")
    out = df.loc[:, list(columns)].dropna(how="any").copy()
    out.index = pd.DatetimeIndex(out.index, name=df.index.name, freq=None)
    return out


def primary_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Primary virtual-sensor design: X = 5 metal-oxide sensors + T, RH, AH; y = CO(GT)."""
    return design_dataset(df, "primary")


def design_dataset(df: pd.DataFrame, name: str) -> tuple[pd.DataFrame, pd.Series]:
    """(X, y) for a design in ``config.DESIGNS`` on that design's declared sample.

    "own" sample: complete cases on target + features. "matched": complete cases
    on all 12 non-NMHC columns, so designs that add analysers are compared with
    the primary design on identical rows.
    """
    spec = config.DESIGNS[name]
    target = str(spec["target"])
    features = list(spec["features"])  # type: ignore[arg-type]
    if spec["sample"] == "own":
        sample_cols = [target, *features]
    elif spec["sample"] == "matched":
        sample_cols = list(config.MATCHED_SAMPLE_COLUMNS)
    else:
        raise ValueError(f"Unknown sample type {spec['sample']!r} for design {name!r}")
    cc = complete_cases(df, sample_cols)
    return cc.loc[:, features].copy(), cc[target].copy()


# --------------------------------------------------------------------------- #
# Missingness profiling
# --------------------------------------------------------------------------- #


def missing_runs(mask: pd.Series) -> pd.DataFrame:
    """Maximal runs of consecutive ``True`` values in a boolean Series.

    On a contiguous hourly index, ``length`` (rows) equals the outage in hours.
    """
    m = mask.to_numpy(dtype=bool)
    edges = np.diff(np.concatenate(([0], m.astype(np.int8), [0])))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1) - 1
    return pd.DataFrame(
        {
            "start": mask.index[starts],
            "end": mask.index[ends],
            "length": (ends - starts + 1).astype(np.int64),
        }
    )


def missingness_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column missing count/fraction, observed window and run statistics."""
    rows = []
    for col in df.columns:
        mask = df[col].isna()
        runs = missing_runs(mask)
        observed = df.index[~mask.to_numpy()]
        rows.append(
            {
                "column": col,
                "n_missing": int(mask.sum()),
                "frac_missing": float(mask.mean()),
                "n_observed": int((~mask).sum()),
                "first_observed": observed.min() if len(observed) else pd.NaT,
                "last_observed": observed.max() if len(observed) else pd.NaT,
                "n_missing_runs": int(len(runs)),
                "longest_run": int(runs["length"].max()) if len(runs) else 0,
            }
        )
    return pd.DataFrame(rows).set_index("column")


def shared_missing_mask(df: pd.DataFrame, columns: Sequence[str]) -> tuple[bool, pd.Series]:
    """Whether ``columns`` share one identical missingness mask, plus the union mask."""
    masks = df.loc[:, list(columns)].isna()
    identical = bool(masks.eq(masks.iloc[:, 0], axis=0).all().all())
    return identical, masks.any(axis=1).rename("any_missing")


def count_recoverable_rows(
    df: pd.DataFrame,
    target: str,
    features: Sequence[str],
    max_gap: int = config.SHORT_GAP_MAX_HOURS,
) -> dict[str, int]:
    """Quantify (do NOT apply) a short-gap predictor interpolation sensitivity.

    A row counts as recoverable when the target is observed, at least one
    feature is missing, and every missing feature at that row sits in a run of
    length <= ``max_gap`` bounded by observed values on both sides (no
    extrapolation at the series edges). The target is never imputed.
    Requires a contiguous index so run length equals elapsed hours.
    """
    if df.index.freq is None:
        raise ValueError("count_recoverable_rows requires a regular (contiguous) index")
    n = len(df)
    ok_short = np.ones(n, dtype=bool)
    any_missing = np.zeros(n, dtype=bool)
    for col in features:
        mask = df[col].isna()
        any_missing |= mask.to_numpy()
        short_interior = np.zeros(n, dtype=bool)
        runs = missing_runs(mask)
        for start, length in zip(df.index.get_indexer(runs["start"]), runs["length"], strict=True):
            stop = start + length  # exclusive
            interior = start > 0 and stop < n
            if interior and length <= max_gap:
                short_interior[start:stop] = True
        ok_short &= ~mask.to_numpy() | short_interior
    target_ok = df[target].notna().to_numpy()
    complete = target_ok & ~any_missing
    recoverable = target_ok & any_missing & ok_short
    return {
        "max_gap_hours": int(max_gap),
        "n_complete_cases": int(complete.sum()),
        "n_recoverable_rows": int(recoverable.sum()),
    }


# --------------------------------------------------------------------------- #
# Physical sanity and provenance
# --------------------------------------------------------------------------- #


def physical_sanity(df: pd.DataFrame) -> pd.DataFrame:
    """Observed ranges vs declared plausibility bounds (report only, never drop)."""
    rows = []
    for col in df.columns:
        s = df[col].dropna()
        lo, hi = config.PLAUSIBLE_BOUNDS.get(col, (None, None))
        rows.append(
            {
                "column": col,
                "unit": config.COLUMN_UNITS.get(col, ""),
                "n_observed": int(len(s)),
                "min": float(s.min()) if len(s) else np.nan,
                "max": float(s.max()) if len(s) else np.nan,
                "lower_bound": lo,
                "upper_bound": hi,
                "n_below": int((s < lo).sum()) if lo is not None else 0,
                "n_above": int((s > hi).sum()) if hi is not None else 0,
                "n_negative": int((s < 0).sum()),
            }
        )
    return pd.DataFrame(rows).set_index("column")


def no2_exceeds_nox(df: pd.DataFrame) -> dict[str, int | float]:
    """Soft check: NO2 is a component of NOx, so NO2 [ppb] <= NOx [ppb] expected.

    NO2 is converted from ug/m^3 at 25 deg C / 1 atm; the true factor depends on
    temperature and pressure, so a handful of marginal violations is expected.
    """
    both = df.loc[:, ["NO2(GT)", "NOx(GT)"]].dropna()
    no2_ppb = both["NO2(GT)"] / config.NO2_UGM3_PER_PPB_25C
    return {
        "n_pairs": int(len(both)),
        "n_no2_ppb_gt_nox_ppb": int((no2_ppb > both["NOx(GT)"]).sum()),
        "conversion_ugm3_per_ppb": config.NO2_UGM3_PER_PPB_25C,
    }


def _r2(y: np.ndarray, yhat: np.ndarray) -> float:
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - ss_res / ss_tot


def redundancy_screen(df: pd.DataFrame, max_degree: int = 3) -> dict[str, Any]:
    """Provenance screen for near-deterministic relations between columns.

    * ``C6H6(GT)`` vs ``PT08.S2(NMHC)``: exact functional-dependence test
      (single-valued and strictly increasing) plus polynomial R^2 (x
      standardised before fitting for numerical conditioning). If C6H6 is a
      strictly monotone function of S2, the "reference" benzene column is a
      calibration-curve transform of the sensor, not an independent measurement.
    * ``AH`` vs a linear map of absolute humidity derived from ``T`` and ``RH``
      via the Magnus/Bolton (1980) saturation vapour pressure
      e_s = 6.112 exp(17.67 T / (T + 243.5)) hPa,
      AH* = 216.74 * (RH/100) * e_s / (273.15 + T) g/m^3.
      Linear (a + b AH*) because UCI does not document the unit of AH.
    """
    out: dict[str, Any] = {}

    b = df.loc[:, ["C6H6(GT)", "PT08.S2(NMHC)"]].dropna()
    x = b["PT08.S2(NMHC)"].to_numpy()
    y = b["C6H6(GT)"].to_numpy()
    z = (x - x.mean()) / x.std()
    by_s2 = b.groupby("PT08.S2(NMHC)")["C6H6(GT)"]
    curve = by_s2.first().sort_index().to_numpy()
    out["c6h6_vs_s2"] = {
        "n": int(len(b)),
        "pearson_r": float(np.corrcoef(x, y)[0, 1]),
        "spearman_rho": float(b.corr(method="spearman").iloc[0, 1]),
        # Exact functional-dependence test: one C6H6 value per distinct S2 value,
        # strictly increasing in S2  =>  C6H6 = f(S2) for a monotone f.
        "n_distinct_s2": int(by_s2.ngroups),
        "n_s2_values_with_multiple_c6h6": int((by_s2.nunique() > 1).sum()),
        "strictly_increasing_in_s2": bool((np.diff(curve) > 0).all()),
        "poly_r2": {
            str(d): _r2(y, np.polynomial.polynomial.polyval(z, np.polynomial.polynomial.polyfit(z, y, d)))
            for d in range(1, max_degree + 1)
        },
    }

    m = df.loc[:, ["T", "RH", "AH"]].dropna()
    t, rh, ah = (m[c].to_numpy() for c in ("T", "RH", "AH"))
    e_s = 6.112 * np.exp(17.67 * t / (t + 243.5))
    ah_star = 216.74 * (rh / 100.0) * e_s / (273.15 + t)
    design = np.column_stack([np.ones_like(ah_star), ah_star])
    coef, *_ = np.linalg.lstsq(design, ah, rcond=None)
    # Contrast: AH regressed LINEARLY on T and RH (what a VIF auxiliary regression
    # sees). The gap to the Magnus fit is the share of the coupling that is
    # nonlinear and therefore invisible to linear collinearity diagnostics.
    lin = np.column_stack([np.ones_like(t), t, rh])
    lin_coef, *_ = np.linalg.lstsq(lin, ah, rcond=None)
    out["ah_vs_magnus"] = {
        "n": int(len(m)),
        "pearson_r": float(np.corrcoef(ah_star, ah)[0, 1]),
        "linear_fit_r2": _r2(ah, design @ coef),
        "intercept": float(coef[0]),
        "slope_per_gm3": float(coef[1]),
        "linear_in_t_rh_r2": _r2(ah, lin @ lin_coef),
    }
    return out


def target_short_gaps(
    df: pd.DataFrame,
    target: str = config.PRIMARY_TARGET,
    features: Sequence[str] = config.PRIMARY_FEATURES,
    max_gap: int = config.SHORT_GAP_MAX_HOURS,
) -> dict[str, Any]:
    """Describe short target gaps that a ``<= max_gap`` interpolation *would* fill.

    Reported, never applied: the target is not imputed (see data/README.md).
    "Runs" are gaps; "rows" are hours. ``sensors_observed`` restricts to target
    gaps in hours where every feature is observed (the only hours interpolation
    could add to the modelling sample).
    """

    def _describe(mask: pd.Series) -> dict[str, int]:
        runs = missing_runs(mask)
        short = runs["length"] <= max_gap
        return {
            "n_runs": int(len(runs)),
            "n_runs_le_max_gap": int(short.sum()),
            "n_rows_in_runs_le_max_gap": int(runs.loc[short, "length"].sum()),
            "n_single_hour_runs": int((runs["length"] == 1).sum()),
        }

    y_missing = df[target].isna()
    features_observed = df.loc[:, list(features)].notna().all(axis=1)
    runs = missing_runs(y_missing)
    single_hours = runs.loc[runs["length"] == 1, "start"].dt.hour.value_counts().sort_index()
    return {
        "target": target,
        "max_gap_hours": int(max_gap),
        "all_hours": _describe(y_missing),
        "sensors_observed": _describe(y_missing & features_observed),
        # Timing of single-hour gaps: a spike at one clock hour means a scheduled
        # instrument routine, i.e. the gaps are systematic, not missing at random.
        "single_hour_runs_by_hour_of_day": {int(h): int(n) for h, n in single_hours.items()},
    }


# --------------------------------------------------------------------------- #
# Full audit
# --------------------------------------------------------------------------- #


def _jsonable(obj: Any) -> Any:
    """Recursively convert pandas/NumPy objects into JSON-serialisable values."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, pd.DataFrame):
        return _jsonable(obj.reset_index().to_dict(orient="records"))
    if isinstance(obj, pd.Timestamp):
        return None if pd.isna(obj) else obj.isoformat()
    if obj is pd.NaT:
        return None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, float) and np.isnan(obj):
        return None
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def run_audit(path: Path = config.RAW_XLSX) -> dict[str, Any]:
    """Run every integrity / missingness / sanity check and return one report."""
    path = Path(path)
    sha = file_sha256(path)
    raw = load_raw(path)
    raw_before = raw.copy(deep=True)

    ts = build_timestamp(raw)
    clean = to_clean_frame(raw)
    if not raw.equals(raw_before):  # defensive: cleaning must not touch the raw frame
        raise RuntimeError("Raw frame was mutated during cleaning")

    measurement = list(config.MEASUREMENT_COLUMNS)
    sentinel_counts = {c: int((raw[c] == config.MISSING_SENTINEL).sum()) for c in measurement}
    raw_nan_counts = {c: int(raw[c].isna().sum()) for c in measurement}
    near_sentinel = {
        c: int(((raw[c] - config.MISSING_SENTINEL).abs().lt(1.0) & raw[c].ne(config.MISSING_SENTINEL)).sum())
        for c in measurement
    }

    t_obs = clean["T"].dropna()
    t_neg = t_obs[t_obs < 0]

    # Sensor block: the 5 metal-oxide sensors, met, and C6H6(GT) (see data/README.md).
    sensor_block = [*config.METAL_OXIDE_SENSORS, *config.METEOROLOGY, "C6H6(GT)"]
    block_identical, block_mask = shared_missing_mask(clean, sensor_block)
    block_runs = missing_runs(block_mask)

    nmhc_obs = clean["NMHC(GT)"].dropna()
    nmhc_window = clean.loc[nmhc_obs.index.min() : nmhc_obs.index.max(), "NMHC(GT)"]

    analyser_gaps = {}
    for col in ("CO(GT)", "NOx(GT)", "NO2(GT)"):
        mask = clean[col].isna()
        runs = missing_runs(mask)
        analyser_gaps[col] = {
            "n_missing_total": int(mask.sum()),
            "n_missing_where_sensor_block_observed": int((mask & ~block_mask).sum()),
            "n_missing_runs": int(len(runs)),
            "longest_run": int(runs["length"].max()),
        }

    non_nmhc = [c for c in measurement if c not in config.DROPPED_COLUMNS]
    primary_cols = [config.PRIMARY_TARGET, *config.PRIMARY_FEATURES]
    complete = {
        "all_non_nmhc_columns": int(len(complete_cases(clean, non_nmhc))),
        "primary_co_from_sensors_met": int(len(complete_cases(clean, primary_cols))),
    }
    x_primary, _ = primary_dataset(clean)
    primary_ts = validate_timestamps(x_primary.index)

    # The same correlation differs by sample; always report it with its n.
    pair = ["C6H6(GT)", "PT08.S2(NMHC)"]
    samples = {
        "all_valid_pairs": complete_cases(clean, pair),
        "primary_complete_cases": complete_cases(clean, list(dict.fromkeys([*primary_cols, *pair]))),
        "all_non_nmhc_complete_cases": complete_cases(clean, non_nmhc),
    }
    c6h6_r_by_sample = {
        name: {"n": int(len(s)), "pearson_r": float(s[pair[0]].corr(s[pair[1]]))} for name, s in samples.items()
    }

    report: dict[str, Any] = {
        "source": {
            "path": path.relative_to(config.REPO_ROOT).as_posix() if path.is_relative_to(config.REPO_ROOT) else str(path),
            "sheet": config.RAW_SHEET,
            "sha256": sha,
            "sha256_matches_expected": sha == config.RAW_XLSX_SHA256,
            "pandas_version": pd.__version__,
        },
        "raw_shape": list(raw.shape),
        "raw_dtypes": {c: str(t) for c, t in raw.dtypes.items()},
        "raw_nan_counts": raw_nan_counts,
        "timestamps": validate_timestamps(ts),
        "sentinel": {
            "value": config.MISSING_SENTINEL,
            "counts": sentinel_counts,
            "near_sentinel_non_exact_counts": near_sentinel,
        },
        "negative_temperature": {
            "n": int(len(t_neg)),
            "min": float(t_neg.min()) if len(t_neg) else None,
            "preserved_after_cleaning": int((clean["T"] < 0).sum()) == int(((raw["T"] < 0) & (raw["T"] != config.MISSING_SENTINEL)).sum()),
        },
        "missingness_summary": missingness_summary(clean),
        "sensor_block_outage": {
            "columns": sensor_block,
            "masks_identical": block_identical,
            "n_rows": int(block_mask.sum()),
            "n_runs": int(len(block_runs)),
            "runs": block_runs.sort_values("length", ascending=False),
        },
        "nmhc": {
            "n_observed": int(len(nmhc_obs)),
            "first_observed": nmhc_obs.index.min(),
            "last_observed": nmhc_obs.index.max(),
            "window_rows": int(len(nmhc_window)),
            "missing_inside_window": int(nmhc_window.isna().sum()),
        },
        "reference_analyser_gaps": analyser_gaps,
        "complete_cases": complete,
        "primary_complete_case_timestamps": primary_ts,
        "short_gap_interpolation_sensitivity": count_recoverable_rows(
            clean, config.PRIMARY_TARGET, config.PRIMARY_FEATURES
        ),
        "target_short_gaps_not_imputed": target_short_gaps(clean),
        "physical_sanity": physical_sanity(clean),
        "no2_vs_nox": no2_exceeds_nox(clean),
        "redundancy_screen": redundancy_screen(clean),
        "c6h6_s2_pearson_by_sample": c6h6_r_by_sample,
    }
    return _jsonable(report)


def write_audit(report: dict[str, Any], path: Path = config.DATA_AUDIT_JSON) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="ascii", newline="\n")
    return path


def _print_summary(r: dict[str, Any]) -> None:
    ts = r["timestamps"]
    print(f"source          : {r['source']['path']}  sha256 match={r['source']['sha256_matches_expected']}")
    print(f"raw shape       : {tuple(r['raw_shape'])}  raw NaNs={sum(r['raw_nan_counts'].values())}")
    print(f"timestamps      : {ts['start']} -> {ts['end']}  n={ts['n']} contiguous={ts['contiguous']} "
          f"dups={ts['n_duplicates']} NaT={ts['n_nat']} dtype={ts['dtype']}")
    nt = r["negative_temperature"]
    print(f"negative T      : n={nt['n']} min={nt['min']:.4f} preserved={nt['preserved_after_cleaning']}")
    print("missing (-200)  :")
    for row in r["missingness_summary"]:
        print(f"  {row['column']:<14} {row['n_missing']:>5} ({row['frac_missing']:.4f})  runs={row['n_missing_runs']:>3} longest={row['longest_run']:>4}")
    sb = r["sensor_block_outage"]
    print(f"sensor block    : identical masks={sb['masks_identical']} rows={sb['n_rows']} runs={sb['n_runs']} "
          f"longest={sb['runs'][0]['length']} ({sb['runs'][0]['start']} -> {sb['runs'][0]['end']})")
    nm = r["nmhc"]
    print(f"NMHC(GT)        : observed={nm['n_observed']} {nm['first_observed']} -> {nm['last_observed']} "
          f"(window {nm['window_rows']} rows, {nm['missing_inside_window']} missing inside)")
    for col, g in r["reference_analyser_gaps"].items():
        print(f"  {col:<8} missing total={g['n_missing_total']} where sensors observed={g['n_missing_where_sensor_block_observed']} longest run={g['longest_run']}")
    cc = r["complete_cases"]
    print(f"complete cases  : all non-NMHC={cc['all_non_nmhc_columns']}  primary={cc['primary_co_from_sensors_met']}")
    sg = r["short_gap_interpolation_sensitivity"]
    print(f"short-gap <= {sg['max_gap_hours']}h : would add {sg['n_recoverable_rows']} rows to {sg['n_complete_cases']}")
    tg = r["target_short_gaps_not_imputed"]
    for scope in ("all_hours", "sensors_observed"):
        g = tg[scope]
        print(f"  {tg['target']} gaps ({scope}): {g['n_runs']} runs; {g['n_runs_le_max_gap']} runs <= {tg['max_gap_hours']}h "
              f"covering {g['n_rows_in_runs_le_max_gap']} h; {g['n_single_hour_runs']} single-hour (NOT imputed)")
    print(f"  single-hour {tg['target']} gaps by clock hour: {tg['single_hour_runs_by_hour_of_day']}")
    flagged = [p for p in r["physical_sanity"] if p["n_below"] or p["n_above"]]
    print(f"plausibility    : {len(flagged)} column(s) outside declared bounds")
    nv = r["no2_vs_nox"]
    print(f"NO2 > NOx (ppb) : {nv['n_no2_ppb_gt_nox_ppb']} of {nv['n_pairs']} pairs")
    rs = r["redundancy_screen"]
    c6 = rs["c6h6_vs_s2"]
    print(f"C6H6 ~ S2       : r={c6['pearson_r']:.4f} rho={c6['spearman_rho']:.4f} poly R2="
          + ", ".join(f"deg{d}:{v:.6f}" for d, v in c6["poly_r2"].items()))
    print("                  r by sample: " + "; ".join(
        f"{k} n={v['n']} r={v['pearson_r']:.4f}" for k, v in r["c6h6_s2_pearson_by_sample"].items()))
    print(f"                  single-valued over {c6['n_distinct_s2']} distinct S2 values: "
          f"{c6['n_s2_values_with_multiple_c6h6'] == 0}; strictly increasing: {c6['strictly_increasing_in_s2']}")
    ah = rs["ah_vs_magnus"]
    print(f"AH ~ a + b*Magnus(T,RH): R2={ah['linear_fit_r2']:.4f} (r={ah['pearson_r']:.4f});  "
          f"AH ~ a + b*T + c*RH (linear): R2={ah['linear_in_t_rh_r2']:.4f}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Audit the raw UCI Air Quality workbook.")
    parser.add_argument("--no-write", action="store_true", help="print only; do not write results/data_audit.json")
    args = parser.parse_args(argv)
    report = run_audit()
    _print_summary(report)
    if not args.no_write:
        print(f"wrote           : {write_audit(report).relative_to(config.REPO_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
