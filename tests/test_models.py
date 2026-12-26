"""Tests for src.models: closed forms, scaling conventions, HAC, splitting, PCR."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from src import config, data_prep, models

TOL = 1e-10

# --------------------------------------------------------------------------- #
# Synthetic data
# --------------------------------------------------------------------------- #


def _collinear(n: int = 800, seed: int = config.SEED) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    f = rng.normal(size=n)
    X = pd.DataFrame(
        {
            "a": 1000 + 50 * (f + 0.1 * rng.normal(size=n)),  # large mean, collinear with b
            "b": 3 * (f + 0.1 * rng.normal(size=n)),
            "c": rng.normal(size=n),
            "d": 0.5 * rng.normal(size=n) + 0.2 * f,
        },
        index=pd.date_range("2004-01-01", periods=n, freq="h", name="timestamp"),
    )
    y = pd.Series(2 + 0.01 * X["a"] + 0.5 * X["b"] - X["c"] + rng.normal(size=n), index=X.index)
    return X, y


def _Zyc():
    X, y = _collinear()
    Z, _, _ = models.standardize(X)
    yv = y.to_numpy()
    return Z, yv, yv - yv.mean()


# --------------------------------------------------------------------------- #
# Splitting: gap counts rows; clock separation reported
# --------------------------------------------------------------------------- #


def test_fold_report_rows_vs_clock_hours_with_data_gaps():
    full = pd.date_range("2004-01-01", periods=600, freq="h")
    # 590 rows -> test_size 98; fold 0 tests rows 100..197 and drops rows 76..99.
    # Deleting hours 85..94 puts a 10 h data gap inside fold 0's dropped rows.
    idx = full.delete(np.r_[85:95])
    rep = models.fold_report(idx, models.outer_splitter(gap=24, n_splits=5))
    assert rep["train_before_test"].all()
    assert (rep["gap_rows"] == 24).all()
    assert (rep["clock_gap_hours"] >= 25).all()  # >= gap + 1 always
    assert rep.loc[0, "clock_gap_hours"] == 35  # 24 rows span 34 clock hours -> 35 h separation
    assert (rep.loc[1:, "clock_gap_hours"] == 25).all()


def test_fold_report_gap_zero_adjacent_and_unsorted_rejected():
    idx = pd.date_range("2004-01-01", periods=120, freq="h")
    rep = models.fold_report(idx, models.outer_splitter(gap=0, n_splits=3))
    assert (rep["clock_gap_hours"] == 1).all()
    with pytest.raises(ValueError):
        models.fold_report(idx[::-1], models.outer_splitter(gap=0, n_splits=3))


def test_standardize_matches_standard_scaler():
    X, _ = _collinear()
    Z, mu, sd = models.standardize(X)
    sc = StandardScaler().fit(X)
    np.testing.assert_allclose(Z, sc.transform(X), atol=1e-12)
    np.testing.assert_allclose(Z.T @ Z / len(X), np.corrcoef(X.to_numpy(), rowvar=False), atol=1e-12)


# --------------------------------------------------------------------------- #
# OLS + HAC
# --------------------------------------------------------------------------- #


def test_newey_west_rule_of_thumb():
    assert models.newey_west_rule_of_thumb(100) == 4
    assert models.newey_west_rule_of_thumb(7344) == 10


def test_andrews_bandwidth_single_ar1_closed_form():
    rng = config.get_rng()
    n, phi = 20000, 0.6
    e = rng.normal(size=n)
    g = np.empty(n)
    g[0] = e[0]
    for t in range(1, n):
        g[t] = phi * g[t - 1] + e[t]
    s = pd.DataFrame({"g": g}, index=pd.date_range("2004-01-01", periods=n, freq="h"))
    out = models.andrews_bartlett_bandwidth(s)
    rho = out["per_score_ar1"]["g"]["rho"]
    # With one score, alpha(1) reduces to 4 rho^2 / (1 - rho^2)^2.
    assert out["alpha1"] == pytest.approx(4 * rho**2 / (1 - rho**2) ** 2, rel=1e-12)
    assert rho == pytest.approx(phi, abs=0.02)
    assert out["S_T"] == pytest.approx(1.1447 * (out["alpha1"] * n) ** (1 / 3), rel=1e-12)
    assert out["maxlags"] == int(np.ceil(out["S_T"]) - 1)


def test_clock_hac_equals_statsmodels_without_gaps():
    X, y = _collinear()
    res = sm.OLS(y, sm.add_constant(X)).fit()
    for L in (0, 5, 24):
        ours = models.hac_cov_clock(res.model.exog, res.resid.to_numpy(), X.index, L)
        ref = res.get_robustcov_results(cov_type="HAC", maxlags=L, use_correction=False).cov_params()
        np.testing.assert_allclose(ours, ref, rtol=1e-10, atol=1e-14)
    hc0 = res.get_robustcov_results(cov_type="HC0").cov_params()
    np.testing.assert_allclose(models.hac_cov_clock(res.model.exog, res.resid.to_numpy(), X.index, 0), hc0, rtol=1e-10)


def test_clock_hac_drops_cross_gap_pairs():
    X, y = _collinear()
    keep = np.r_[0:300, 400:800]  # 100-hour hole
    Xg, yg = X.iloc[keep], y.iloc[keep]
    res = sm.OLS(yg, sm.add_constant(Xg)).fit()
    clock = models.hac_cov_clock(res.model.exog, res.resid.to_numpy(), Xg.index, 50)
    rows = res.get_robustcov_results(cov_type="HAC", maxlags=50, use_correction=False).cov_params()
    assert not np.allclose(clock, rows)  # row-lag HAC pairs rows across the hole; clock HAC does not
    with pytest.raises(ValueError):
        models.hac_cov_clock(res.model.exog, res.resid.to_numpy(), Xg.index[::-1], 5)


def test_se_comparison_table_shape_and_consistency():
    X, y = _collinear()
    out = models.se_comparison(X, y, lags=[0, 12])
    t = out["table"]
    assert out["max_abs_coef_diff_sm_vs_sklearn"] < 1e-9
    # Clock and row HAC coincide without gaps; L=0 is HC0.
    np.testing.assert_allclose(t["se_hac_rows_L12"], t["se_hac_clock_L12"], rtol=1e-9)
    assert list(t.index) == ["const", *X.columns]


# --------------------------------------------------------------------------- #
# Ridge: closed forms, scaling, verification within 1e-10
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("alpha", [1e-6, 0.37, 5.0, 1234.5, 1e6])
def test_ridge_svd_normal_sklearn_agree(alpha):
    Z, y, yc = _Zyc()
    w_svd = models.ridge_coef_svd(Z, yc, alpha)
    w_ne = models.ridge_coef_normal(Z, yc, alpha)
    for solver in ("svd", "cholesky"):
        sk = Ridge(alpha=alpha, solver=solver).fit(Z, y)
        assert np.max(np.abs(w_svd - sk.coef_)) < TOL
        assert abs(sk.intercept_ - y.mean()) < TOL
    assert np.max(np.abs(w_svd - w_ne)) < TOL


def test_ridge_alpha_equals_n_times_correlation_form_k():
    """(R + kI) w_u = Z_u'y  <=>  (Z'Z + nk I) w = Z'y  with  w = w_u / sqrt(n)."""
    Z, y, yc = _Zyc()
    n = len(y)
    Zu = Z / np.sqrt(n)
    for k in (1e-4, 0.01, 0.3):
        w_u = np.linalg.solve(Zu.T @ Zu + k * np.eye(Z.shape[1]), Zu.T @ yc)
        w = Ridge(alpha=n * k, solver="svd").fit(Z, y).coef_
        assert np.max(np.abs(w - w_u / np.sqrt(n))) < TOL
        # and the (1/n)-scaled loss: alpha = n * lambda
        lam = k
        w_scaled = np.linalg.solve(Z.T @ Z / n + lam * np.eye(Z.shape[1]), Z.T @ yc / n)
        assert np.max(np.abs(w - w_scaled)) < TOL


def test_hkb_formula_by_hand_and_scale_consistency():
    Z, y, yc = _Zyc()
    n, p = Z.shape
    res = sm.OLS(yc, Z).fit()  # no constant needed: Z and y_c are centred
    b = res.params
    s2 = res.ssr / (n - p - 1)
    h = models.hkb_alpha(Z, yc)
    assert h["sigma2"] == pytest.approx(s2, rel=1e-12)
    assert h["alpha_sklearn"] == pytest.approx(p * s2 / (b @ b), rel=1e-10)
    assert h["alpha_formula_applied_in_Z_space"] == pytest.approx(h["alpha_sklearn"], rel=1e-12)
    # Correlation form directly on Z_u:
    bu = np.sqrt(n) * b
    assert h["k_correlation_form"] == pytest.approx(p * s2 / (bu @ bu), rel=1e-10)


def test_lw_canonical_equals_fitted_ss_and_naive_is_n_times_too_small():
    Z, y, yc = _Zyc()
    n, p = Z.shape
    lw = models.lw_alpha(Z, yc)
    assert lw["canonical_denominator"] == pytest.approx(lw["fitted_ss_denominator"], rel=1e-10)
    # By hand via eigen-decomposition of R:
    R = Z.T @ Z / n
    d, V = np.linalg.eigh(R)
    b, s2 = models.ols_sigma2(Z, yc)
    gamma = V.T @ (np.sqrt(n) * b)
    assert lw["k_correlation_form"] == pytest.approx(p * s2 / np.sum(d * gamma**2), rel=1e-10)
    assert lw["alpha_formula_applied_in_Z_space_WRONG"] * n == pytest.approx(lw["alpha_sklearn"], rel=1e-10)


def test_ridge_path_and_effective_df():
    Z, _, yc = _Zyc()
    alphas = np.array([0.0, 0.5, 10.0, 1e3])
    P = models.ridge_path(Z, yc, alphas)
    for i, a in enumerate(alphas):
        assert np.max(np.abs(P[i] - models.ridge_coef_svd(Z, yc, a))) < TOL
    df = models.effective_df(Z, alphas)
    assert df[0] == pytest.approx(Z.shape[1]) and np.all(np.diff(df) < 0)
    # df(alpha) = trace of the slope hat matrix Z (Z'Z + aI)^{-1} Z'
    H = Z @ np.linalg.solve(Z.T @ Z + 10.0 * np.eye(Z.shape[1]), Z.T)
    assert df[2] == pytest.approx(np.trace(H), rel=1e-10)


def test_gcv_matches_brute_force_hat_matrix():
    Z, _, yc = _Zyc()
    n = len(yc)
    alphas = np.array([0.1, 3.0, 300.0])
    g = models.gcv_curve(Z, yc, alphas)
    for i, a in enumerate(alphas):
        H = np.ones((n, n)) / n + Z @ np.linalg.solve(Z.T @ Z + a * np.eye(Z.shape[1]), Z.T)
        resid = yc - (H @ yc - yc.mean())  # yc has mean 0, so H yc fits y_c
        expected = (resid @ resid / n) / (1 - np.trace(H) / n) ** 2
        assert g[i] == pytest.approx(expected, rel=1e-10)


def test_inner_ts_cv_ridge_matches_gridsearch_pipeline():
    X, y = _collinear()
    alphas = np.logspace(-2, 4, 13)
    ours = models.inner_ts_cv_ridge(X, y, alphas, gap=10, n_splits=4)
    gs = GridSearchCV(models.ridge_pipeline(1.0), {"ridge__alpha": alphas},
                      cv=TimeSeriesSplit(n_splits=4, gap=10), scoring="neg_mean_squared_error").fit(X, y)
    np.testing.assert_allclose(ours["cv_rmse"], np.sqrt(-gs.cv_results_["mean_test_score"]), rtol=1e-9)
    assert ours["best_alpha"] == pytest.approx(gs.best_params_["ridge__alpha"])


def test_boundary_check():
    grid = np.logspace(-2, 2, 5)
    assert models.boundary_check(grid, 0.01)["pinned_to_boundary"]
    assert models.boundary_check(grid, 100.0)["pinned_to_boundary"]
    b = models.boundary_check(grid, 1.0)
    assert not b["pinned_to_boundary"] and b["decades_from_lower"] == pytest.approx(2.0)


def test_ridge_verification_table_within_tolerance():
    Z, y, _ = _Zyc()
    v = models.ridge_verification(Z, y, {"a": 0.5, "b": 50.0})
    assert (v["max_abs_svd_vs_normal"] < TOL).all() and (v["max_abs_svd_vs_sklearn"] < TOL).all()


# --------------------------------------------------------------------------- #
# PCR
# --------------------------------------------------------------------------- #


def test_pcr_orthonormal_loadings_and_backtransform():
    X, y = _collinear()
    for k in (1, 2, 4):
        pipe = models.pcr_pipeline(k).fit(X, y)
        V = pipe.named_steps["pca"].components_.T
        np.testing.assert_allclose(V.T @ V, np.eye(k), atol=1e-12)
        bt = models.pcr_backtransform(pipe)
        pred = bt["intercept_raw"] + X.to_numpy() @ bt["beta_raw"]
        assert np.max(np.abs(pred - pipe.predict(X))) < TOL
        Zs = pipe.named_steps["scaler"].transform(X)
        assert np.max(np.abs(bt["intercept_std"] + Zs @ bt["beta_std"] - pipe.predict(X))) < TOL
    # k = 1: beta_std is proportional to the first loading vector.
    pipe1 = models.pcr_pipeline(1).fit(X, y)
    b1 = models.pcr_backtransform(pipe1)["beta_std"]
    v1 = pipe1.named_steps["pca"].components_[0]
    np.testing.assert_allclose(b1 / np.linalg.norm(b1), np.sign(b1 @ v1) * v1, atol=1e-12)


def test_full_rank_pcr_equals_ols_and_r2_decomposes():
    X, y = _collinear()
    bt = models.pcr_backtransform(models.pcr_pipeline(X.shape[1]).fit(X, y))
    ols = LinearRegression().fit(X, y)
    assert np.max(np.abs(bt["beta_raw"] - ols.coef_)) < TOL
    comp = models.pc_target_contribution(X, y)
    assert comp["r2_contribution"].sum() == pytest.approx(ols.score(X, y), rel=1e-10)
    assert comp["variance_share"].sum() == pytest.approx(1.0)


def test_inner_ts_cv_pcr_range():
    X, y = _collinear()
    out = models.inner_ts_cv_pcr(X, y, gap=5, n_splits=3)
    assert 1 <= out["best_k"] <= X.shape[1] and len(out["cv_rmse"]) == X.shape[1]


# --------------------------------------------------------------------------- #
# Raw-file regression tests
# --------------------------------------------------------------------------- #

requires_raw = pytest.mark.skipif(not config.RAW_XLSX.is_file(), reason="raw workbook not present")


@pytest.fixture(scope="module")
def primary():
    return data_prep.design_dataset(data_prep.load_clean(), "primary")


@requires_raw
def test_raw_gap_ablation_clock_separation(primary):
    X, _ = primary
    ab = models.gap_ablation(X.index)
    assert ab["0"]["clock_gap_hours"].min() == 1
    assert ab["24"]["clock_gap_hours"].min() == 25
    assert ab["72"]["clock_gap_hours"].min() == 74
    for rep in ab.values():
        assert rep["train_before_test"].all() and (rep["n_test"] == 1224).all()


@requires_raw
def test_raw_ols_hac_bandwidths_and_inflation(primary):
    X, y = primary
    out = models.se_comparison(X, y)
    assert out["lags"]["nw_rule"] == 10 and out["lags"]["andrews"] == 42
    t = out["table"]
    ratio = t["se_hac_clock_L42"] / t["se_ols"]
    assert (ratio > 1.9).all()
    # Row- and clock-lag HAC agree closely (gaps are a small share of pairs).
    np.testing.assert_allclose(t["se_hac_rows_L42"], t["se_hac_clock_L42"], rtol=0.05)


@requires_raw
def test_raw_ridge_closed_forms_and_grid(primary):
    X, y = primary
    r = models.ridge_analysis(X, y, gap=config.DEFAULT_GAP_ROWS)
    assert r["hkb"]["alpha_sklearn"] == pytest.approx(0.848971, abs=5e-6)
    assert r["lw"]["alpha_sklearn"] == pytest.approx(1.018403, abs=5e-6)
    for key in ("gcv", "loo"):
        assert not r[key]["boundary"]["pinned_to_boundary"]
    assert not r["inner_ts_cv"]["boundary"]["pinned_to_boundary"]
    assert (r["verification"]["max_abs_svd_vs_sklearn"] < TOL).all()
    assert (r["verification"]["max_abs_svd_vs_normal"] < TOL).all()


@requires_raw
def test_raw_outer_fold_tuning_never_pinned(primary):
    X, y = primary
    tab = models.outer_fold_tuning(X, y, gap=config.DEFAULT_GAP_ROWS)
    assert not tab[["ts_cv_pinned", "gcv_pinned", "loo_pinned"]].any().any()
    assert (tab["n_train"].diff().dropna() > 0).all()


@requires_raw
def test_raw_pcr_identities(primary):
    X, y = primary
    pc = models.pcr_analysis(X, y, gap=config.DEFAULT_GAP_ROWS)
    assert pc["VtV_minus_I_max_abs"] < 1e-12
    assert pc["backtransform_pred_max_abs_diff"] < TOL
    assert pc["full_rank_pcr_vs_ols_coef_max_abs_diff"] < TOL
    comp = pc["components"]
    # Jolliffe: PC7 (0.51% of variance) explains more R^2 than PC5 and PC6 combined.
    assert comp.loc[6, "r2_contribution"] > comp.loc[4, "r2_contribution"] + comp.loc[5, "r2_contribution"]
