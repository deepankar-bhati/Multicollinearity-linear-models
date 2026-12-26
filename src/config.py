"""Project-wide constants: paths, seed, raw schema, column roles, plausibility bounds.

Everything here is a *declared* constant. Nothing in this module is a measured
result: measured facts (missing counts, outage runs, complete-case sizes) are
computed in ``src.data_prep`` and never hardcoded.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- #
# Paths (all relative to the repository root, resolved from this file)
# --------------------------------------------------------------------------- #
REPO_ROOT: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = REPO_ROOT / "data"
DATA_RAW_DIR: Path = DATA_DIR / "raw"
DATA_PROCESSED_DIR: Path = DATA_DIR / "processed"
RESULTS_DIR: Path = REPO_ROOT / "results"
DOCS_DIR: Path = REPO_ROOT / "docs"
IMAGES_DIR: Path = DOCS_DIR / "images"

RAW_XLSX: Path = DATA_RAW_DIR / "AirQualityUCI.xlsx"
RAW_SHEET: str = "AirQualityUCI"
# SHA-256 of the exact workbook this project was built on (provenance check only;
# a mismatch is reported, not silently accepted).
RAW_XLSX_SHA256: str = "c92d102bb35cd4c0b42c0b6a1336c4065ccdca7069f80a6890ee1b7e3124bd5d"

DATA_AUDIT_JSON: Path = RESULTS_DIR / "data_audit.json"
DIAGNOSTICS_JSON: Path = RESULTS_DIR / "diagnostics.json"
MODELS_JSON: Path = RESULTS_DIR / "models.json"

# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
SEED: int = 42


def get_rng(seed: int = SEED) -> np.random.Generator:
    """Return a fresh, deterministically seeded NumPy Generator."""
    return np.random.default_rng(seed)


# --------------------------------------------------------------------------- #
# Raw schema
# --------------------------------------------------------------------------- #
MISSING_SENTINEL: float = -200.0  # exact value used by the UCI release; raw file has no NaN

DATE_COL: str = "Date"
TIME_COL: str = "Time"
TIMESTAMP_COL: str = "timestamp"
TIMESTAMP_FORMAT: str = "%Y-%m-%d %H:%M:%S"
EXPECTED_FREQ: str = "h"

RAW_COLUMNS: tuple[str, ...] = (
    "Date",
    "Time",
    "CO(GT)",
    "PT08.S1(CO)",
    "NMHC(GT)",
    "C6H6(GT)",
    "PT08.S2(NMHC)",
    "NOx(GT)",
    "PT08.S3(NOx)",
    "NO2(GT)",
    "PT08.S4(NO2)",
    "PT08.S5(O3)",
    "T",
    "RH",
    "AH",
)
MEASUREMENT_COLUMNS: tuple[str, ...] = RAW_COLUMNS[2:]

# --------------------------------------------------------------------------- #
# Column roles (physical meaning drives the modelling question)
# --------------------------------------------------------------------------- #
# Low-cost metal-oxide chemical sensors: hourly-averaged raw responses.
METAL_OXIDE_SENSORS: tuple[str, ...] = (
    "PT08.S1(CO)",
    "PT08.S2(NMHC)",
    "PT08.S3(NOx)",
    "PT08.S4(NO2)",
    "PT08.S5(O3)",
)
# Co-located reference ("ground truth") analysers.
REFERENCE_ANALYZERS: tuple[str, ...] = ("CO(GT)", "NMHC(GT)", "C6H6(GT)", "NOx(GT)", "NO2(GT)")
# Physically coupled meteorology (AH is a function of T and RH).
METEOROLOGY: tuple[str, ...] = ("T", "RH", "AH")

# NMHC(GT) is ~90% missing and only observed in the first ~7 weeks; keeping it
# would truncate the 13-month series. It is excluded from every model.
DROPPED_COLUMNS: tuple[str, ...] = ("NMHC(GT)",)

# Primary experiment: virtual-sensor calibration of CO from low-cost sensors + met.
PRIMARY_TARGET: str = "CO(GT)"
PRIMARY_FEATURES: tuple[str, ...] = METAL_OXIDE_SENSORS + METEOROLOGY

# All 12 non-NMHC measurement columns: the matched sample (n = 6,941) used
# whenever a design that adds reference analysers is compared with the primary.
MATCHED_SAMPLE_COLUMNS: tuple[str, ...] = tuple(c for c in MEASUREMENT_COLUMNS if c not in DROPPED_COLUMNS)

# Experiment designs. ``sample`` = "own": complete cases on target + features;
# "matched": complete cases on MATCHED_SAMPLE_COLUMNS. Each design is analysed
# on exactly one sample and every reported number carries that sample's n.
DESIGNS: dict[str, dict[str, object]] = {
    "primary": {
        "label": "PRIMARY: CO(GT) ~ 5 metal-oxide sensors + T, RH, AH",
        "target": PRIMARY_TARGET,
        "features": PRIMARY_FEATURES,
        "sample": "own",
    },
    "primary_matched": {
        "label": "Primary design on the matched sample (for comparison with analyser designs)",
        "target": PRIMARY_TARGET,
        "features": PRIMARY_FEATURES,
        "sample": "matched",
    },
    "redundancy_c6h6": {
        "label": "SECONDARY / sensor-derived redundancy: primary + C6H6(GT), a monotone function of PT08.S2",
        "target": PRIMARY_TARGET,
        "features": PRIMARY_FEATURES + ("C6H6(GT)",),
        "sample": "own",
    },
    "plus_analysers": {
        "label": "SECONDARY: primary + reference analysers NOx(GT), NO2(GT)",
        "target": PRIMARY_TARGET,
        "features": PRIMARY_FEATURES + ("NOx(GT)", "NO2(GT)"),
        "sample": "matched",
    },
    "all_non_nmhc_features": {
        "label": "SECONDARY: every non-NMHC column except the target (sensors + met + C6H6 + NOx + NO2)",
        "target": PRIMARY_TARGET,
        "features": PRIMARY_FEATURES + ("C6H6(GT)", "NOx(GT)", "NO2(GT)"),
        "sample": "matched",
    },
    "secondary_nox_target": {
        "label": "SECONDARY target: NOx(GT) ~ 5 metal-oxide sensors + T, RH, AH",
        "target": "NOx(GT)",
        "features": PRIMARY_FEATURES,
        "sample": "own",
    },
}

# --------------------------------------------------------------------------- #
# Units (UCI variable description) and plausibility bounds
# --------------------------------------------------------------------------- #
# Bounds are deliberately generous *plausibility* limits chosen for this project,
# not instrument specifications. Values outside them are reported, never dropped.
# ``None`` means unbounded on that side. Sensor responses have no documented
# physical unit or range, so only positivity is checked.
COLUMN_UNITS: dict[str, str] = {
    "CO(GT)": "mg/m^3",
    "PT08.S1(CO)": "sensor response (a.u.)",
    "NMHC(GT)": "ug/m^3",
    "C6H6(GT)": "ug/m^3",
    "PT08.S2(NMHC)": "sensor response (a.u.)",
    "NOx(GT)": "ppb",
    "PT08.S3(NOx)": "sensor response (a.u.)",
    "NO2(GT)": "ug/m^3",
    "PT08.S4(NO2)": "sensor response (a.u.)",
    "PT08.S5(O3)": "sensor response (a.u.)",
    "T": "deg C",
    "RH": "%",
    "AH": "absolute humidity (unit not documented by UCI)",
}
PLAUSIBLE_BOUNDS: dict[str, tuple[float | None, float | None]] = {
    "CO(GT)": (0.0, 50.0),
    "PT08.S1(CO)": (0.0, None),
    "NMHC(GT)": (0.0, 2000.0),
    "C6H6(GT)": (0.0, 200.0),
    "PT08.S2(NMHC)": (0.0, None),
    "NOx(GT)": (0.0, 5000.0),
    "PT08.S3(NOx)": (0.0, None),
    "NO2(GT)": (0.0, 1000.0),
    "PT08.S4(NO2)": (0.0, None),
    "PT08.S5(O3)": (0.0, None),
    "T": (-30.0, 50.0),
    "RH": (0.0, 100.0),
    "AH": (0.0, None),
}

# NO2 mass concentration -> mixing ratio at 25 deg C, 1 atm: ppb = (ug/m^3) / 1.88.
# Used only for the soft physical check NO2 <= NOx (NO2 is a component of NOx).
NO2_UGM3_PER_PPB_25C: float = 1.88

# Short-gap interpolation sensitivity: maximum predictor gap (hours) considered.
SHORT_GAP_MAX_HOURS: int = 3

# --------------------------------------------------------------------------- #
# Diagnostics conventions
# --------------------------------------------------------------------------- #
# Belsley, Kuh & Welsch (1980): condition index > 30 = strong dependence (10-30
# moderate); a dependency is flagged when >= 2 variables have VDP > 0.5 on it.
BKW_CI_MODERATE: float = 10.0
BKW_CI_STRONG: float = 30.0
BKW_VDP_THRESHOLD: float = 0.5
# Secondary VDP level for listing variables in competing dependencies (reporting only).
BKW_VDP_SECONDARY: float = 0.3
VIF_RULE_OF_THUMB: float = 10.0
ACF_MAX_LAG: int = 72

# --------------------------------------------------------------------------- #
# Modelling conventions
# --------------------------------------------------------------------------- #
OUTER_N_SPLITS: int = 5
INNER_N_SPLITS: int = 5
# sklearn TimeSeriesSplit ``gap`` counts ROWS (not clock hours). Ablation set;
# realised clock separation is reported per fold by models.fold_report.
GAP_ABLATION_ROWS: tuple[int, ...] = (0, 24, 72)
DEFAULT_GAP_ROWS: int = 24
# Ridge penalty grid in sklearn units (standardised X, sum-of-squares loss):
# alpha = n * k with k the correlation-form ridge constant. Wide on purpose.
ALPHA_GRID: np.ndarray = np.logspace(-4, 7, 221)

# --------------------------------------------------------------------------- #
# Evaluation / bootstrap conventions (Phase 4)
# --------------------------------------------------------------------------- #
LEAKY_KFOLD_SPLITS: int = 5
BOOTSTRAP_B: int = 1000
STATIONARY_MEAN_BLOCKS: tuple[int, ...] = (12, 24, 48)
# Coarser alpha grid for the variance/RMSE trade-off curve (Figure 08).
TRADEOFF_ALPHA_GRID: np.ndarray = np.logspace(-2, 4, 61)
# Round reference level for "how large must alpha be to remove this share of variance?"
# (analytical trace reduction). A benchmark for scale only, never a tuning target.
VARIANCE_REDUCTION_BENCHMARK: float = 0.25

# --------------------------------------------------------------------------- #
# Regime stress-test extension (secondary; the primary design stays p = 8 linear)
# --------------------------------------------------------------------------- #
# Every regime uses the primary rows and the primary 8 columns. ``squares``: squared
# standardised columns added; ``poly2``: full degree-2 expansion of the standardised
# columns; ``harmonics``: number of sin/cos pairs of the 24 h cycle (1 = 24 h, 2 = 24 + 12 h).
EXTENSION_BASELINE: str = "linear_p8"
EXTENSION_REGIMES: dict[str, dict[str, object]] = {
    "linear_p8": {"label": "Linear baseline", "p": 8, "squares": (), "poly2": False, "harmonics": 0},
    "s2sq_diurnal_p11": {"label": "S2^2 + sin/cos(24h)", "p": 11, "squares": ("PT08.S2(NMHC)",), "poly2": False, "harmonics": 1},
    "sensorsq_diurnal_p15": {"label": "All 5 sensor^2 + sin/cos(24h)", "p": 15, "squares": METAL_OXIDE_SENSORS, "poly2": False,
                             "harmonics": 1},
    "poly2_diurnal2_p48": {"label": "Poly2 + 2-harmonic diurnal", "p": 48, "squares": (), "poly2": True, "harmonics": 2},
}
EXTENSION_MODELS: tuple[str, ...] = ("OLS", "Ridge-TSCV", "PCR-TSCV")
# A test row is "extreme" when any standardised design column exceeds this many training SDs.
EXTREME_Z: float = 5.0
DECIMALS: dict[str, int] = {"r2": 4, "rmse": 4, "mae": 4}
METRICS_JSON: Path = RESULTS_DIR / "metrics.json"
SUMMARY_MD: Path = RESULTS_DIR / "summary.md"
FIG_DPI: int = 220
LJUNG_BOX_LAGS: tuple[int, ...] = (1, 6, 12, 24, 48)
TS_TEST_ALPHA: float = 0.05
