"""Tests for src.diagnostics.

Synthetic designs with known answers prove the math (VIF identities, exact
collinearity, intercept handling, BKW scaling behaviour, gap-aware time-series
statistics). Raw-file tests pin the measured dataset facts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tsa.stattools import acf, pacf

from src import config, data_prep, diagnostics

# --------------------------------------------------------------------------- #
# Synthetic helpers
# --------------------------------------------------------------------------- #


def _design(n: int = 2000, noise: float = 0.3, offset: float = 0.0) -> pd.DataFrame:
    rng = config.get_rng()
    x1 = rng.normal(size=n)
    x2 = x1 + noise * rng.normal(size=n)  # correlated with x1
    x3 = rng.normal(size=n)  # independent
    return pd.DataFrame({"x1": x1 + offset, "x2": x2 + offset, "x3": x3 + offset})


def _ar1(n: int, phi: float, seed: int = config.SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    e = rng.normal(size=n)
    x = np.empty(n)
    x[0] = e[0] / np.sqrt(1 - phi**2)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


def _hourly(values: np.ndarray, start: str = "2004-01-01") -> pd.Series:
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="h", name="timestamp"))


# --------------------------------------------------------------------------- #
# Correlation
# --------------------------------------------------------------------------- #


def test_top_pairs_sorted_by_absolute_value():
    corr = pd.DataFrame([[1, -0.95, 0.2], [-0.95, 1, 0.5], [0.2, 0.5, 1]], index=list("abc"), columns=list("abc"))
    tp = diagnostics.top_pairs(corr)
    assert tp[["var_a", "var_b"]].values.tolist() == [["a", "b"], ["b", "c"], ["a", "c"]]
    assert tp["r"].tolist() == [-0.95, 0.5, 0.2]


def test_spearman_detects_monotone_nonlinear_dependence_pearson_understates():
    x = np.linspace(0.1, 5, 500)
    X = pd.DataFrame({"x": x, "y": np.exp(x)})
    m = diagnostics.correlation_matrices(X)
    assert m["spearman"].loc["x", "y"] == pytest.approx(1.0)
    assert m["pearson"].loc["x", "y"] < 0.9


# --------------------------------------------------------------------------- #
# VIF
# --------------------------------------------------------------------------- #


def test_vif_matches_inverse_correlation_and_two_variable_formula():
    X = _design()
    t = diagnostics.vif_table(X)
    np.testing.assert_allclose(t["vif"], t["vif_from_inverse_correlation"], rtol=1e-10)
    np.testing.assert_allclose(t["tolerance"] * t["vif"], 1.0, rtol=1e-12)
    np.testing.assert_allclose(t["r2_j"], 1 - 1 / t["vif"], rtol=1e-12)
    # Two-variable case: VIF = 1 / (1 - r^2) exactly.
    two = X[["x1", "x2"]]
    r = two.corr().iloc[0, 1]
    np.testing.assert_allclose(diagnostics.vif_table(two)["vif"], 1 / (1 - r**2), rtol=1e-10)
    assert "const" not in t.index


def test_vif_independent_columns_near_one():
    rng = config.get_rng()
    X = pd.DataFrame(rng.normal(size=(5000, 4)), columns=list("abcd"))
    assert diagnostics.vif_table(X)["vif"].max() < 1.01


@pytest.mark.filterwarnings("ignore:The design matrix is rank-deficient")
def test_vif_exact_collinearity_is_effectively_infinite():
    X = _design()
    X["x4"] = X["x1"] + X["x3"]  # exact linear dependence
    # statsmodels clips R_j^2 at 1 - 1e-15, so "infinite" shows up as ~1e12-1e15.
    assert diagnostics.vif_table(X).loc[["x1", "x3", "x4"], "vif"].min() > 1e10


def test_vif_translation_invariant_only_with_intercept():
    base = _design(offset=0.0)
    shifted = _design(offset=1000.0)  # same data, columns shifted by +1000
    v0 = diagnostics.vif_intercept_variants(base)
    v1 = diagnostics.vif_intercept_variants(shifted)
    # Correct VIF (with constant) ignores location shifts.
    np.testing.assert_allclose(v0["with_constant_raw"], v1["with_constant_raw"], rtol=1e-8)
    # Without a constant and without standardising: uncentered R^2 explodes.
    assert (v1["no_constant_raw"] > 100 * v1["with_constant_raw"]).all()
    # statsmodels' default standardisation centres columns, which restores the right answer.
    np.testing.assert_allclose(v1["no_constant_standardized"], v1["with_constant_raw"], rtol=1e-8)


# --------------------------------------------------------------------------- #
# BKW
# --------------------------------------------------------------------------- #


def test_bkw_vdp_columns_sum_to_one_and_ci_sorted():
    X = _design()
    b = diagnostics.bkw(np.column_stack([np.ones(len(X)), X.to_numpy()]), ["const", *X.columns])
    vdp = b["vdp"][["const", *X.columns]]
    np.testing.assert_allclose(vdp.sum(axis=0), 1.0, rtol=1e-12)
    assert np.all(np.diff(b["condition_indices"]) >= 0) and b["condition_indices"][0] == pytest.approx(1.0)


def test_bkw_orthogonal_design_all_condition_indices_one():
    q, _ = np.linalg.qr(config.get_rng().normal(size=(200, 4)))
    b = diagnostics.bkw(q, list("abcd"))
    np.testing.assert_allclose(b["condition_indices"], 1.0, atol=1e-12)
    assert b["dependencies"] == []


def test_bkw_exact_dependency_flagged_with_its_variables():
    X = _design(noise=0.3)
    X["x4"] = X["x1"] + X["x3"] + 1e-6 * config.get_rng().normal(size=len(X))
    v = diagnostics.bkw_variants(X)["centered_unit_length_no_intercept"]
    worst = max(v["dependencies"], key=lambda d: d["condition_index"])
    assert worst["condition_index"] > 1e4 and worst["strong_dependency"]
    assert set(worst["variables_vdp_gt_threshold"]) == {"x1", "x3", "x4"}


def test_bkw_centered_variant_equals_sqrt_eigen_ratio_and_is_scale_invariant():
    X = _design()
    v = diagnostics.bkw_variants(X)
    lam = np.sort(np.linalg.eigvalsh(np.corrcoef(X.to_numpy(), rowvar=False)))
    np.testing.assert_allclose(v["centered_unit_length_no_intercept"]["condition_indices"], np.sqrt(lam[-1] / lam[::-1]), rtol=1e-10)

    rescaled = X.assign(x3=X["x3"] * 1000.0)
    v2 = diagnostics.bkw_variants(rescaled)
    # Centered/scaled and unit-length variants: unchanged by a unit change.
    for name in ("centered_unit_length_no_intercept", "unit_length_with_intercept"):
        np.testing.assert_allclose(v[name]["condition_indices"], v2[name]["condition_indices"], rtol=1e-8)
    # Raw variant: the max condition index is driven by units.
    assert v2["raw_with_intercept"]["max_condition_index"] > 100 * v["raw_with_intercept"]["max_condition_index"]


def test_bkw_centered_with_intercept_adds_singular_value_one():
    X = _design(offset=50.0)
    v = diagnostics.bkw_variants(X)
    mu_no = v["centered_unit_length_no_intercept"]["vdp"]["singular_value"].to_numpy()
    mu_with = v["centered_unit_length_with_intercept"]["vdp"]["singular_value"].to_numpy()
    np.testing.assert_allclose(np.sort(mu_with), np.sort(np.append(mu_no, 1.0)), rtol=1e-10)


def test_bkw_unit_length_exposes_dependence_on_intercept_that_centering_hides():
    rng = config.get_rng()
    n = 1000
    X = pd.DataFrame({"big_mean": 1000 + rng.normal(size=n), "other": rng.normal(size=n)})
    v = diagnostics.bkw_variants(X)
    assert v["unit_length_with_intercept"]["max_condition_index"] > 100  # const ~ big_mean
    assert v["centered_unit_length_no_intercept"]["max_condition_index"] < 1.2  # invisible after centring


def test_eigen_spectrum_identities():
    X = _design()
    e = diagnostics.eigen_spectrum(X)
    lam = e["eigenvalues_desc"]
    assert e["sum_eigenvalues"] == pytest.approx(X.shape[1])
    assert e["determinant"] == pytest.approx(np.prod(lam), rel=1e-10)
    assert e["sqrt_condition_number"] == pytest.approx(np.sqrt(lam[0] / lam[-1]))


# --------------------------------------------------------------------------- #
# Time series
# --------------------------------------------------------------------------- #


def test_gap_aware_acf_equals_standard_acf_without_gaps():
    x = _ar1(3000, 0.7)
    rho = diagnostics.gap_aware_acf(_hourly(x), nlags=24)
    np.testing.assert_allclose(rho, acf(x, nlags=24, fft=False), atol=1e-12)


def test_gap_aware_acf_never_pairs_across_a_gap():
    # Two blocks, constant within each. Concatenated, lag-1 pairs would straddle the
    # join. On the grid with a 5 h gap there are no lag-1 pairs across it.
    block_a, block_b = np.full(50, 1.0), np.full(50, -1.0)
    grid = pd.concat([_hourly(block_a), _hourly(block_b, start="2004-01-03 07:00")])
    grid = diagnostics.to_hourly_grid(grid)
    assert grid.isna().sum() == 5
    e = grid.to_numpy()
    pairs_lag1 = ~np.isnan(e[1:]) & ~np.isnan(e[:-1])
    assert pairs_lag1.sum() == 98  # 49 + 49; none bridge the gap


def test_pacf_from_acf_matches_statsmodels_levinson_durbin():
    x = _ar1(3000, 0.6)
    ours = diagnostics.pacf_from_acf(acf(x, nlags=20, fft=False))
    np.testing.assert_allclose(ours, pacf(x, nlags=20, method="ldb"), atol=1e-10)


def test_ljung_box_from_acf_matches_statsmodels_without_gaps():
    x = _ar1(2000, 0.3)
    lags = [1, 6, 12]
    ours = diagnostics.ljung_box_from_acf(acf(x, nlags=12, fft=False), len(x), lags)
    ref = acorr_ljungbox(x, lags=lags, return_df=True)
    np.testing.assert_allclose(ours["lb_stat"], ref["lb_stat"], rtol=1e-10)
    np.testing.assert_allclose(ours["lb_pvalue"], ref["lb_pvalue"], rtol=1e-8, atol=1e-300)


def test_gap_aware_durbin_watson_reduces_to_classical_and_tracks_rho():
    x = _ar1(5000, 0.8)
    x = x - x.mean()
    r = diagnostics.gap_aware_durbin_watson(_hourly(x))
    assert r["dw"] == pytest.approx(durbin_watson(x), rel=1e-12)
    assert r["dw"] == pytest.approx(2 * (1 - 0.8), abs=0.06)
    white = diagnostics.gap_aware_durbin_watson(_hourly(config.get_rng().normal(size=5000)))
    assert white["dw"] == pytest.approx(2.0, abs=0.08)


def test_durbin_watson_demean_matters_for_nonzero_mean_series():
    x = _ar1(5000, 0.5) + 20.0
    raw = diagnostics.gap_aware_durbin_watson(_hourly(x))["dw"]
    dm = diagnostics.gap_aware_durbin_watson(_hourly(x), demean=True)["dw"]
    assert raw < 0.1 and dm == pytest.approx(1.0, abs=0.08)


def test_stationarity_tests_on_white_noise_and_random_walk():
    rng = config.get_rng()
    wn = rng.normal(size=2000)
    rw = np.cumsum(rng.normal(size=2000))
    a_wn, k_wn = diagnostics._adf(wn), diagnostics._kpss(wn)
    a_rw, k_rw = diagnostics._adf(rw), diagnostics._kpss(rw)
    assert a_wn["reject_null_5pct"] and not k_wn["reject_null_5pct"]
    assert not a_rw["reject_null_5pct"] and k_rw["reject_null_5pct"]
    assert diagnostics.stationarity_conclusion(True, False).startswith("stationary")
    assert diagnostics.stationarity_conclusion(False, True).startswith("non-stationary")
    assert diagnostics.stationarity_conclusion(True, True).startswith("conflicting")
    assert k_wn["pvalue_note"] is None  # p inside the KPSS table
    assert k_rw["pvalue"] == pytest.approx(0.01) and "< 0.01" in k_rw["pvalue_note"]  # table bound reached


def test_series_diagnostics_rejects_nan_input():
    with pytest.raises(ValueError):
        diagnostics.series_diagnostics(_hourly(np.array([1.0, np.nan, 2.0] * 30)))


# --------------------------------------------------------------------------- #
# Raw-file regression tests
# --------------------------------------------------------------------------- #

requires_raw = pytest.mark.skipif(not config.RAW_XLSX.is_file(), reason="raw workbook not present")


@pytest.fixture(scope="module")
def clean():
    return data_prep.load_clean()


@requires_raw
def test_raw_design_sample_sizes(clean):
    n = {name: len(data_prep.design_dataset(clean, name)[0]) for name in config.DESIGNS}
    assert n["primary"] == 7344 and n["redundancy_c6h6"] == 7344
    assert n["primary_matched"] == n["plus_analysers"] == n["all_non_nmhc_features"] == 6941
    assert n["secondary_nox_target"] == 7396


@requires_raw
def test_raw_primary_collinearity_facts(clean):
    d = diagnostics.design_collinearity(clean, "primary")
    assert d["n"] == 7344
    assert d["max_abs_vif_identity_error"] < 1e-8
    assert d["max_vif_feature"] == "PT08.S2(NMHC)" and d["max_vif"] == pytest.approx(15.152, abs=5e-4)
    assert d["max_abs_pearson"] == pytest.approx(0.8983, abs=5e-5) and d["n_pairs_abs_pearson_gt_0_9"] == 0
    ci = d["max_condition_index_by_variant"]
    assert ci["raw_with_intercept"] == pytest.approx(39935.8, abs=0.05)  # units, not dependence
    assert ci["unit_length_with_intercept"] == pytest.approx(64.4, abs=0.05)
    assert ci["centered_unit_length_no_intercept"] == pytest.approx(10.85, abs=0.005)


@requires_raw
def test_raw_c6h6_redundancy_raises_vif_and_correlation(clean):
    prim = diagnostics.design_collinearity(clean, "primary")
    red = diagnostics.design_collinearity(clean, "redundancy_c6h6")
    assert red["n"] == prim["n"] == 7344  # same rows: the change is the column, not the sample
    assert red["max_vif"] > 4 * prim["max_vif"]
    assert red["n_pairs_abs_pearson_gt_0_9"] == 1
    assert red["top_pairs_spearman"].iloc[0]["r"] == pytest.approx(1.0, abs=1e-12)


@requires_raw
def test_raw_primary_residuals_strongly_autocorrelated(clean):
    ts = diagnostics.time_series_diagnostics(clean, "primary")
    res = ts["ols_residuals"]
    assert ts["n"] == res["n"] == 7344 and res["n_contiguous_segments"] == 196
    assert res["durbin_watson_gap_aware"]["dw"] < 1.0
    assert (res["ljung_box_gap_aware"]["lb_pvalue"] < 1e-10).all()


# --------------------------------------------------------------------------- #
# Additions after Phase 2 review
# --------------------------------------------------------------------------- #


def test_pair_pearson_acf_ignores_gap_attenuation():
    x = _ar1(4000, 0.8)
    s = _hourly(x)
    # Knock out every 10th hour: sum-ratio ACF shrinks by ~n_k/n, pair-Pearson does not.
    grid = s.mask(np.arange(len(s)) % 10 == 0)
    pp = diagnostics.pair_pearson_acf(grid, nlags=5)
    sr = diagnostics.gap_aware_acf(grid, nlags=5)
    full = acf(x, nlags=5, fft=False)
    # 3,999 lag-1 pairs; each of the 400 holes kills 2 pairs except the one at t=0 (kills 1).
    assert pp.loc[1, "n_pairs"] == 3999 - (2 * 400 - 1)
    assert abs(pp.loc[1, "r"] - full[1]) < abs(sr[1] - full[1])
    assert sr[1] < pp.loc[1, "r"]
    # Exactness: r_k equals np.corrcoef over the valid pairs.
    v = grid.to_numpy()
    a, b = v[:-3], v[3:]
    m = ~np.isnan(a) & ~np.isnan(b)
    assert pp.loc[3, "r"] == pytest.approx(np.corrcoef(a[m], b[m])[0, 1], abs=1e-14)
    assert pp.loc[3, "n_pairs"] == int(m.sum())


def test_diurnal_structure_first_crossing_is_not_decay():
    t = np.arange(24 * 200)
    x = np.sin(2 * np.pi * t / 24) + 0.3 * config.get_rng().normal(size=len(t))
    rho = acf(x, nlags=72, fft=False)
    ds = diagnostics.diurnal_structure(rho, len(x))
    assert ds["first_sign_change_lag"] == 6  # quarter period
    assert ds["n_lags_after_first_crossing_outside_band"] > 40  # oscillation persists
    assert ds["rho_at_multiples_of_24"]["72"] > 0.8


def test_fragmentation_summary_shares():
    seg = pd.DataFrame({"length": [10, 30, 60]})
    f = diagnostics.fragmentation_summary(seg, thresholds=(12, 58))
    assert f["by_min_length"]["12"] == {"n_segments": 2, "share_of_rows": 0.9}
    assert f["by_min_length"]["58"] == {"n_segments": 1, "share_of_rows": 0.6}
    assert f["median_hours"] == 30 and f["max_hours"] == 60


def test_heteroscedasticity_detects_variance_in_regressor():
    import statsmodels.api as sm
    rng = config.get_rng()
    n = 3000
    idx = pd.date_range("2004-01-01", periods=n, freq="h")
    x = rng.uniform(0, 3, size=n)
    homo = pd.Series(1 + 2 * x + rng.normal(size=n), index=idx)
    hetero = pd.Series(1 + 2 * x + x * rng.normal(size=n), index=idx)
    X = sm.add_constant(pd.DataFrame({"x": x}, index=idx))
    h0 = diagnostics.heteroscedasticity(sm.OLS(homo, X).fit())
    h1 = diagnostics.heteroscedasticity(sm.OLS(hetero, X).fit())
    assert h0["breusch_pagan"]["lm_pvalue"] > 0.01
    assert h1["breusch_pagan"]["lm_pvalue"] < 1e-10 and h1["white"]["lm_pvalue"] < 1e-10
    assert h1["excluded_partial_months"] == ["2004-01", "2004-05"]


def test_bkw_reports_competing_dependency_below_strict_threshold():
    # Chain x1 ~ x2 ~ x3: two near-dependencies share variables, so x3's variance is
    # split across two components (VDP ~0.48 / ~0.52). The weaker component then has
    # only one VDP > 0.5 and fails Belsley's strict rule, but is a real dependency.
    rng = config.get_rng()
    n = 5000
    x1 = rng.normal(size=n)
    x2 = x1 + 0.02 * rng.normal(size=n)
    x3 = x2 + 0.02 * rng.normal(size=n)
    x4 = rng.normal(size=n)
    X = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "x4": x4})
    deps = sorted(diagnostics.bkw_variants(X)["centered_unit_length_no_intercept"]["dependencies"],
                  key=lambda d: d["condition_index"])
    assert len(deps) == 2
    weaker, stronger = deps
    assert stronger["strong_dependency"] and not stronger["competing_dependency_candidate"]
    assert not weaker["strong_dependency"] and weaker["competing_dependency_candidate"]
    sec = {v["variable"] for v in weaker["variables_vdp_ge_secondary"]}
    assert sec == {"x1", "x3"} and "x4" not in sec


@requires_raw
def test_raw_primary_competing_dependency_and_target_signal(clean):
    d = diagnostics.design_collinearity(clean, "primary")
    deps = {round(x["condition_index"], 1): x for x in d["bkw"]["unit_length_with_intercept"]["dependencies"]}
    c46 = deps[46.6]
    assert not c46["strong_dependency"] and c46["competing_dependency_candidate"]
    vdp = {v["variable"]: v["vdp"] for v in c46["variables_vdp_ge_secondary"]}
    assert vdp["PT08.S1(CO)"] == pytest.approx(0.624, abs=5e-4) and vdp["PT08.S2(NMHC)"] == pytest.approx(0.477, abs=5e-4)
    assert deps[43.0]["strong_dependency"] and deps[64.4]["strong_dependency"]
    assert d["max_abs_predictor_target_feature"] == "PT08.S2(NMHC)"
    assert d["max_abs_predictor_target_pearson"] == pytest.approx(0.9155, abs=5e-5)
    assert d["max_abs_pearson"] < 0.9  # predictor-predictor


@requires_raw
def test_raw_pair_acf_fragmentation_and_heteroscedasticity(clean):
    ts = diagnostics.time_series_diagnostics(clean, "primary")
    pp = ts["target"]["acf_pair_pearson"].set_index("lag")
    assert pp.loc[24, "r"] == pytest.approx(0.6015, abs=5e-5) and pp.loc[24, "n_pairs"] == 6574
    rp = ts["ols_residuals"]["acf_pair_pearson"].set_index("lag")
    assert rp.loc[1, "r"] == pytest.approx(0.7481, abs=5e-5)
    assert rp.loc[59, "r"] < 0 and rp.loc[60, "r"] < 0 and rp.loc[72, "r"] > 0.1
    fr = ts["ols_residuals"]["fragmentation"]["by_min_length"]["58"]
    assert fr["n_segments"] == 61 and fr["share_of_rows"] == pytest.approx(0.5741, abs=5e-5)
    h = ts["ols_residual_heteroscedasticity"]
    assert h["full_months_max"]["month"] == "2004-11" and h["full_months_min"]["month"] == "2004-08"
    assert h["full_months_max_min_ratio"] == pytest.approx(2.525, abs=5e-3)
    assert h["breusch_pagan"]["lm_pvalue"] < 1e-100
