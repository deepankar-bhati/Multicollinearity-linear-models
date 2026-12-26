"""Tests for src.data_prep.

Two layers:
* Synthetic tests: exact, hand-checkable behaviour of every helper. Always run.
* Raw-file regression tests: facts about the pinned AirQualityUCI.xlsx (guarded
  by its SHA-256). Skipped if the workbook is absent, e.g. on a fresh clone.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest
from pandas.api.types import is_datetime64_any_dtype

from src import config, data_prep

# --------------------------------------------------------------------------- #
# Synthetic fixtures
# --------------------------------------------------------------------------- #


def _synthetic_raw(n: int = 6) -> pd.DataFrame:
    """Minimal frame with the raw schema: hourly from 2004-03-10 22:00 (crosses midnight)."""
    start = pd.Timestamp("2004-03-10 22:00:00")
    stamps = pd.date_range(start, periods=n, freq="h")
    data: dict[str, object] = {
        "Date": stamps.normalize(),
        "Time": [s.time() for s in stamps],
    }
    rng = config.get_rng()
    for col in config.MEASUREMENT_COLUMNS:
        data[col] = rng.uniform(1.0, 10.0, size=n)
    data["NMHC(GT)"] = np.arange(100, 100 + n, dtype=np.int64)
    return pd.DataFrame(data, columns=list(config.RAW_COLUMNS))


# --------------------------------------------------------------------------- #
# Sentinel handling
# --------------------------------------------------------------------------- #


def test_sentinel_exact_match_only_and_negative_values_kept():
    df = pd.DataFrame({"T": [-200.0, -1.9, -0.025, 0.0, 25.0, -199.9, -200.0001]})
    out = data_prep.replace_sentinel(df, ["T"])
    expected = pd.Series([np.nan, -1.9, -0.025, 0.0, 25.0, -199.9, -200.0001], name="T")
    pd.testing.assert_series_equal(out["T"], expected)


def test_sentinel_integer_column_becomes_float_with_nan():
    df = pd.DataFrame({"NMHC(GT)": np.array([150, -200, 7], dtype=np.int64)})
    out = data_prep.replace_sentinel(df, ["NMHC(GT)"])
    assert out["NMHC(GT)"].dtype == np.float64
    assert out["NMHC(GT)"].isna().tolist() == [False, True, False]


def test_replace_sentinel_does_not_mutate_input():
    df = pd.DataFrame({"a": [-200.0, 1.0], "b": [-200, 2]})
    before = df.copy(deep=True)
    data_prep.replace_sentinel(df, ["a", "b"])
    pd.testing.assert_frame_equal(df, before)


# --------------------------------------------------------------------------- #
# Timestamps
# --------------------------------------------------------------------------- #


def test_build_timestamp_crosses_midnight_and_is_datetime():
    raw = _synthetic_raw(6)
    ts = data_prep.build_timestamp(raw)
    assert is_datetime64_any_dtype(ts)
    assert ts.name == config.TIMESTAMP_COL
    assert ts.tolist() == list(pd.date_range("2004-03-10 22:00", periods=6, freq="h"))


def test_build_timestamp_rejects_non_time_objects():
    raw = _synthetic_raw(3)
    raw["Time"] = ["22:00:00", "23:00:00", "00:00:00"]
    with pytest.raises(TypeError):
        data_prep.build_timestamp(raw)


def test_build_timestamp_rejects_sub_second_time():
    raw = _synthetic_raw(2)
    raw["Time"] = [dt.time(22, 0, 0), dt.time(23, 0, 0, 5)]
    with pytest.raises(ValueError):
        data_prep.build_timestamp(raw)


def test_validate_timestamps_detects_gap_duplicate_and_disorder():
    good = pd.date_range("2004-01-01", periods=5, freq="h")
    assert data_prep.validate_timestamps(good)["contiguous"]

    gap = good.delete(2)
    r = data_prep.validate_timestamps(gap)
    assert not r["contiguous"] and r["n_diffs_not_equal_step"] == 1

    dup = good.append(good[-1:])
    r = data_prep.validate_timestamps(dup)
    assert r["n_duplicates"] == 1 and not r["contiguous"]

    shuffled = good[[0, 2, 1, 3, 4]]
    assert not data_prep.validate_timestamps(shuffled)["monotonic_increasing"]


def test_to_clean_frame_rejects_non_contiguous_raw():
    raw = _synthetic_raw(6).drop(index=3).reset_index(drop=True)
    with pytest.raises(ValueError, match="Timestamp integrity"):
        data_prep.to_clean_frame(raw)


def test_to_clean_frame_structure_and_no_raw_mutation():
    raw = _synthetic_raw(6)
    raw.loc[1, "CO(GT)"] = -200.0
    raw.loc[2, "T"] = -1.5
    before = raw.copy(deep=True)
    clean = data_prep.to_clean_frame(raw)

    pd.testing.assert_frame_equal(raw, before)
    assert list(clean.columns) == list(config.MEASUREMENT_COLUMNS)
    assert clean.index.name == config.TIMESTAMP_COL
    assert is_datetime64_any_dtype(clean.index)
    assert clean.index.freqstr == "h"
    assert (clean.dtypes == np.float64).all()
    assert np.isnan(clean["CO(GT)"].iloc[1])
    assert clean["T"].iloc[2] == -1.5


# --------------------------------------------------------------------------- #
# Missingness helpers
# --------------------------------------------------------------------------- #


def test_missing_runs_exact():
    idx = pd.date_range("2004-01-01", periods=10, freq="h")
    mask = pd.Series([1, 1, 0, 0, 1, 0, 1, 1, 1, 1], index=idx, dtype=bool)
    runs = data_prep.missing_runs(mask)
    assert runs["length"].tolist() == [2, 1, 4]
    assert runs["start"].tolist() == [idx[0], idx[4], idx[6]]
    assert runs["end"].tolist() == [idx[1], idx[4], idx[9]]


def test_missing_runs_empty():
    mask = pd.Series(False, index=pd.date_range("2004-01-01", periods=3, freq="h"))
    assert len(data_prep.missing_runs(mask)) == 0


def test_complete_cases_keeps_original_timestamps():
    idx = pd.date_range("2004-01-01", periods=6, freq="h", name="timestamp")
    df = pd.DataFrame(
        {"y": [1.0, np.nan, 3.0, 4.0, 5.0, 6.0], "x": [1.0, 2.0, 3.0, np.nan, 5.0, 6.0], "z": np.nan},
        index=idx,
    )
    cc = data_prep.complete_cases(df, ["y", "x"])
    assert list(cc.index) == [idx[0], idx[2], idx[4], idx[5]]  # gaps preserved, no reset
    assert list(cc.columns) == ["y", "x"]  # unused all-NaN column does not drop rows
    assert cc.index.freq is None
    with pytest.raises(KeyError):
        data_prep.complete_cases(df, ["nope"])


def test_complete_cases_returns_independent_copy():
    idx = pd.date_range("2004-01-01", periods=3, freq="h")
    df = pd.DataFrame({"y": [1.0, 2.0, 3.0]}, index=idx)
    cc = data_prep.complete_cases(df, ["y"])
    cc.iloc[0, 0] = 999.0
    assert df.iloc[0, 0] == 1.0


def test_count_recoverable_rows_rules():
    idx = pd.date_range("2004-01-01", periods=12, freq="h")
    nan = np.nan
    df = pd.DataFrame(
        {
            #     0    1    2    3    4    5    6    7    8    9   10   11
            "y": [1., 1., 1., 1., 1., 1., nan, 1., 1., 1., 1., 1.],
            "a": [nan, 1., nan, 1., nan, nan, nan, nan, 1., 1., 1., nan],
            "b": [1., 1., 1., 1., 1., 1., 1., 1., 1., nan, 1., 1.],
        },
        index=pd.DatetimeIndex(idx, freq="h"),
    )
    # a: run@0 (edge, not recoverable), run@2 len1 (ok), run@4-7 len4 (> 3, no),
    #    run@11 (edge, no). b: run@9 len1 (ok). Row 6 has missing y: never counted.
    r = data_prep.count_recoverable_rows(df, "y", ["a", "b"], max_gap=3)
    assert r == {"max_gap_hours": 3, "n_complete_cases": 4, "n_recoverable_rows": 2}
    with pytest.raises(ValueError):
        data_prep.count_recoverable_rows(df.iloc[[0, 2, 3]], "y", ["a"])


def test_shared_missing_mask():
    df = pd.DataFrame({"a": [np.nan, 1, np.nan], "b": [np.nan, 2, np.nan], "c": [1, np.nan, 1]})
    same, union = data_prep.shared_missing_mask(df, ["a", "b"])
    assert same and union.tolist() == [True, False, True]
    same, union = data_prep.shared_missing_mask(df, ["a", "c"])
    assert not same and union.all()


def test_jsonable_handles_nan_and_timestamps():
    out = data_prep._jsonable({"t": pd.Timestamp("2004-01-01"), "x": np.float64("nan"), "n": np.int64(3), "z": pd.NaT})
    assert out == {"t": "2004-01-01T00:00:00", "x": None, "n": 3, "z": None}


# --------------------------------------------------------------------------- #
# Raw-file regression tests (pinned workbook)
# --------------------------------------------------------------------------- #

requires_raw = pytest.mark.skipif(not config.RAW_XLSX.is_file(), reason="raw workbook not present")


@pytest.fixture(scope="module")
def raw_and_clean():
    sha_before = data_prep.file_sha256(config.RAW_XLSX)
    raw = data_prep.load_raw()
    raw_copy = raw.copy(deep=True)
    clean = data_prep.to_clean_frame(raw)
    return {"raw": raw, "raw_copy": raw_copy, "clean": clean, "sha_before": sha_before}


@requires_raw
def test_raw_file_hash_and_schema(raw_and_clean):
    assert raw_and_clean["sha_before"] == config.RAW_XLSX_SHA256
    raw = raw_and_clean["raw"]
    assert raw.shape == (9357, 15)
    assert tuple(raw.columns) == config.RAW_COLUMNS
    assert is_datetime64_any_dtype(raw["Date"])
    assert int(raw[list(config.MEASUREMENT_COLUMNS)].isna().sum().sum()) == 0


@requires_raw
def test_raw_frame_and_file_not_mutated(raw_and_clean):
    pd.testing.assert_frame_equal(raw_and_clean["raw"], raw_and_clean["raw_copy"])
    assert data_prep.file_sha256(config.RAW_XLSX) == raw_and_clean["sha_before"]


@requires_raw
def test_raw_timestamps_contiguous_hourly(raw_and_clean):
    idx = raw_and_clean["clean"].index
    assert is_datetime64_any_dtype(idx)
    assert idx[0] == pd.Timestamp("2004-03-10 18:00:00")
    assert idx[-1] == pd.Timestamp("2005-04-04 14:00:00")
    r = data_prep.validate_timestamps(idx)
    assert r["contiguous"] and r["n_diffs"] == 9356 and r["n_duplicates"] == 0 and r["n_nat"] == 0


@requires_raw
def test_raw_negative_temperatures_preserved(raw_and_clean):
    t = raw_and_clean["clean"]["T"]
    neg = t[t < 0]
    assert len(neg) == 14
    assert neg.min() == pytest.approx(-1.9, abs=1e-6)
    assert int((raw_and_clean["clean"] == config.MISSING_SENTINEL).sum().sum()) == 0


@requires_raw
def test_raw_missingness_structure(raw_and_clean):
    clean = raw_and_clean["clean"]
    n_missing = clean.isna().sum()
    assert n_missing["NMHC(GT)"] == 8443
    assert n_missing["CO(GT)"] == 1683
    assert n_missing["NOx(GT)"] == 1639
    assert n_missing["NO2(GT)"] == 1642

    block = [*config.METAL_OXIDE_SENSORS, *config.METEOROLOGY, "C6H6(GT)"]
    identical, mask = data_prep.shared_missing_mask(clean, block)
    assert identical and int(mask.sum()) == 366
    runs = data_prep.missing_runs(mask)
    assert len(runs) == 16 and runs["length"].max() == 76  # 366 rows, NOT one block

    nmhc = clean["NMHC(GT)"].dropna()
    assert len(nmhc) == 914
    assert nmhc.index.max() == pd.Timestamp("2004-05-01 00:00:00")


@requires_raw
def test_raw_complete_case_counts(raw_and_clean):
    clean = raw_and_clean["clean"]
    non_nmhc = [c for c in config.MEASUREMENT_COLUMNS if c != "NMHC(GT)"]
    assert len(data_prep.complete_cases(clean, non_nmhc)) == 6941
    X, y = data_prep.primary_dataset(clean)
    assert len(X) == len(y) == 7344
    assert list(X.columns) == list(config.PRIMARY_FEATURES)
    assert X.index.equals(y.index) and X.index.is_monotonic_increasing
    assert not X.isna().any().any() and not y.isna().any()


@requires_raw
def test_raw_c6h6_is_monotone_function_of_s2(raw_and_clean):
    screen = data_prep.redundancy_screen(raw_and_clean["clean"])["c6h6_vs_s2"]
    assert screen["n_s2_values_with_multiple_c6h6"] == 0
    assert screen["strictly_increasing_in_s2"]
    assert screen["spearman_rho"] == pytest.approx(1.0, abs=1e-12)


# --------------------------------------------------------------------------- #
# Short gaps and further raw-data facts
# --------------------------------------------------------------------------- #


def test_complete_cases_rejects_duplicate_columns():
    df = pd.DataFrame({"a": [1.0], "b": [2.0]}, index=pd.date_range("2004-01-01", periods=1, freq="h"))
    with pytest.raises(ValueError, match="Duplicate"):
        data_prep.complete_cases(df, ["a", "b", "a"])


def test_target_short_gaps_counts_runs_and_rows_separately():
    idx = pd.DatetimeIndex(pd.date_range("2004-01-01", periods=12, freq="h"), freq="h")
    nan = np.nan
    df = pd.DataFrame(
        {
            #     0    1    2    3    4    5    6    7    8    9   10   11
            "y": [1., nan, 1., nan, nan, 1., nan, nan, nan, nan, 1., nan],
            "x": [1., 1., 1., 1., nan, 1., 1., 1., 1., 1., 1., 1.],
        },
        index=idx,
    )
    # y gaps: [1] len1, [3-4] len2, [6-9] len4, [11] len1  -> 4 runs, 3 short, 4 h, 2 single
    # with x observed: [1], [3], [6-9], [11]                -> 4 runs, 3 short, 3 h, 3 single
    r = data_prep.target_short_gaps(df, "y", ["x"], max_gap=3)
    assert r["all_hours"] == {"n_runs": 4, "n_runs_le_max_gap": 3, "n_rows_in_runs_le_max_gap": 4, "n_single_hour_runs": 2}
    assert r["sensors_observed"] == {"n_runs": 4, "n_runs_le_max_gap": 3, "n_rows_in_runs_le_max_gap": 3, "n_single_hour_runs": 3}


@requires_raw
def test_raw_target_short_gaps(raw_and_clean):
    r = data_prep.target_short_gaps(raw_and_clean["clean"])
    assert r["all_hours"] == {"n_runs": 187, "n_runs_le_max_gap": 155, "n_rows_in_runs_le_max_gap": 166, "n_single_hour_runs": 145}
    assert r["sensors_observed"]["n_rows_in_runs_le_max_gap"] == 164


@requires_raw
def test_raw_ah_linear_vs_magnus(raw_and_clean):
    ah = data_prep.redundancy_screen(raw_and_clean["clean"])["ah_vs_magnus"]
    assert ah["linear_in_t_rh_r2"] == pytest.approx(0.8820, abs=5e-5)
    assert ah["linear_fit_r2"] == pytest.approx(0.9976, abs=5e-5)
    assert ah["linear_fit_r2"] > ah["linear_in_t_rh_r2"]


@requires_raw
def test_raw_single_hour_co_gaps_cluster_at_0400(raw_and_clean):
    by_hour = data_prep.target_short_gaps(raw_and_clean["clean"])["single_hour_runs_by_hour_of_day"]
    assert by_hour[4] == 131 and sum(by_hour.values()) == 145
