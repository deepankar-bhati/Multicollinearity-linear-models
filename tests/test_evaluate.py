"""Tests for src.evaluate: bootstrap schemes, weighted refits, variance algebra, summaries."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from src import config, evaluate, models

TOL = 1e-10


def _Zy(n: int = 300, seed: int = config.SEED):
    rng = np.random.default_rng(seed)
    f = rng.normal(size=n)
    X = np.column_stack([f + 0.1 * rng.normal(size=n), f + 0.1 * rng.normal(size=n), rng.normal(size=n)])
    y = 2 + X @ np.array([1.0, -0.5, 0.3]) + rng.normal(size=n)
    Z, _, _ = models.standardize(X)
    return Z, y


# --------------------------------------------------------------------------- #
# Stretches and resampling schemes
# --------------------------------------------------------------------------- #


def test_stretch_ids_at_microsecond_resolution():
    idx = pd.DatetimeIndex(pd.date_range("2004-01-01", periods=10, freq="h").delete([3, 4, 8]).as_unit("us"))
    assert str(idx.dtype) == "datetime64[us]"
    np.testing.assert_array_equal(evaluate.stretch_ids(idx), [0, 0, 0, 1, 1, 1, 2])


def test_calendar_block_weights_whole_days_and_nstar():
    idx = pd.date_range("2004-01-01 18:00", periods=24 * 5, freq="h").delete(np.r_[30:50])
    W, info = evaluate.calendar_block_weights(idx, B=50, rng=np.random.default_rng(1), days_per_block=1)
    days = idx.normalize()
    for b in range(5):
        per_day = pd.Series(W[b], index=idx).groupby(days).nunique()
        assert (per_day == 1).all()  # every row of a day shares its draw count
    counts_per_day = pd.Series(W[0], index=idx).groupby(days).first()
    assert counts_per_day.sum() == info["n_blocks"] == days.nunique()
    assert info["nstar_min"] <= info["nstar_mean"] <= info["nstar_max"]
    W2, _ = evaluate.calendar_block_weights(idx, B=50, rng=np.random.default_rng(1), days_per_block=1)
    np.testing.assert_array_equal(W, W2)  # deterministic given the seed


def test_stationary_blocks_never_cross_a_gap_and_realised_length_reported():
    idx = pd.date_range("2004-01-01", periods=400, freq="h").delete(np.r_[50:52, 120:121, 300:310])
    sid = evaluate.stretch_ids(idx)
    rows, lengths, _ = evaluate.stationary_within_stretch_indices(sid, 24, len(idx), np.random.default_rng(3))
    assert len(rows) == len(idx) == lengths.sum()
    start = 0
    for L in lengths:
        block = rows[start : start + L]
        assert np.all(np.diff(block) == 1) and len(set(sid[block])) == 1
        start += L
    _, info = evaluate.stationary_block_weights(idx, 24, B=30, rng=np.random.default_rng(3))
    assert info["realized_mean_block_hours"] < 24  # truncated by stretch ends
    assert info["nstar_min"] == info["nstar_max"] == len(idx)


def test_stationary_blocks_reach_nominal_length_without_gaps():
    idx = pd.date_range("2004-01-01", periods=20000, freq="h")
    _, info = evaluate.stationary_block_weights(idx, 12, B=5, rng=np.random.default_rng(0))
    assert info["realized_mean_block_hours"] == pytest.approx(12, rel=0.08)


# --------------------------------------------------------------------------- #
# Weighted refits equal explicit replication
# --------------------------------------------------------------------------- #


def test_weighted_moments_equal_explicit_replication():
    Z, y = _Zy()
    rng = np.random.default_rng(5)
    W = rng.integers(0, 3, size=(3, len(y))).astype(float)
    mom = evaluate.weighted_moments(Z, y, W)
    ols = evaluate.coefs_from_moments(mom)
    rid = evaluate.coefs_from_moments(mom, alpha=7.5)
    pcr = evaluate.coefs_from_moments(mom, k=2)
    for b in range(3):
        rep = np.repeat(np.arange(len(y)), W[b].astype(int))
        Zr, yr = Z[rep], y[rep]
        assert np.max(np.abs(ols[b] - LinearRegression().fit(Zr, yr).coef_)) < TOL
        assert np.max(np.abs(rid[b] - Ridge(alpha=7.5, solver="svd").fit(Zr, yr).coef_)) < TOL
        pca = PCA(n_components=2, svd_solver="full").fit(Zr)
        lr = LinearRegression().fit(pca.transform(Zr), yr)
        assert np.max(np.abs(pcr[b] - pca.components_.T @ lr.coef_)) < 1e-9
    full = evaluate.coefs_from_moments(mom, k=Z.shape[1])
    np.testing.assert_allclose(full, ols, atol=1e-10)


def test_reestimated_alphas_match_closed_forms_on_replicated_rows():
    Z, y = _Zy()
    W = np.random.default_rng(9).integers(0, 3, size=(2, len(y))).astype(float)
    mom = evaluate.weighted_moments(Z, y, W)
    for which, fn in (("HKB", models.hkb_alpha), ("LW", models.lw_alpha)):
        _, alphas = evaluate.reestimated_alpha_coefs(mom, which)
        for b in range(2):
            rep = np.repeat(np.arange(len(y)), W[b].astype(int))
            Zc = Z[rep] - Z[rep].mean(axis=0)
            yc = y[rep] - y[rep].mean()
            assert alphas[b] == pytest.approx(fn(Zc, yc)["alpha_sklearn"], rel=1e-10)


# --------------------------------------------------------------------------- #
# Analytical variance algebra
# --------------------------------------------------------------------------- #


def test_analytical_variance_at_zero_is_ols_and_vif():
    Z, y = _Zy()
    s2 = 0.7
    t = evaluate.analytical_variance(Z, s2, [0.0, 10.0])
    G = Z.T @ Z
    assert t.loc[0, "trace"] == pytest.approx(s2 * np.trace(np.linalg.inv(G)), rel=1e-10)
    assert t.loc[0, "trace_reduction_pct"] == pytest.approx(0.0, abs=1e-10)
    vif = np.diag(np.linalg.inv(np.corrcoef(Z, rowvar=False)))
    assert t.loc[0, "vif_analog_max"] == pytest.approx(vif.max(), rel=1e-9)
    A = np.linalg.inv(G + 10 * np.eye(3))
    assert t.loc[1, "trace"] == pytest.approx(s2 * np.trace(A @ G @ A), rel=1e-10)
    assert t.loc[1, "trace_reduction_pct"] > 0


def test_alpha_for_trace_reduction_solves_target():
    Z, _ = _Zy()
    a = evaluate.alpha_for_trace_reduction(Z, 0.25)
    t = evaluate.analytical_variance(Z, 1.0, [a])
    assert t.loc[0, "trace_reduction_pct"] == pytest.approx(25.0, abs=1e-6)


# --------------------------------------------------------------------------- #
# Metrics and summaries
# --------------------------------------------------------------------------- #


def test_regression_metrics_match_sklearn():
    rng = np.random.default_rng(2)
    y, yhat = rng.normal(size=50), rng.normal(size=50)
    m = evaluate.regression_metrics(y, yhat)
    assert m["rmse"] == pytest.approx(np.sqrt(mean_squared_error(y, yhat)))
    assert m["mae"] == pytest.approx(mean_absolute_error(y, yhat))
    assert m["r2"] == pytest.approx(r2_score(y, yhat))


def test_paired_comparison_and_summary():
    pf = pd.DataFrame({
        "fold": [0, 1, 2, 0, 1, 2], "model": ["A"] * 3 + ["B"] * 3,
        "n_train": [10, 20, 30] * 2, "n_test": [5, 5, 5] * 2,
        "r2": [0.80, 0.90, 0.85, 0.79, 0.88, 0.86], "rmse": [1.0] * 6, "mae": [1.0] * 6,
        "alpha": [np.nan] * 6, "k": [np.nan] * 6,
    })
    c = evaluate.paired_comparison(pf, "A", "B")
    d = np.array([0.01, 0.02, -0.01])
    assert c["mean_diff"] == pytest.approx(d.mean()) and c["sd_diff"] == pytest.approx(d.std(ddof=1))
    assert c["t"] == pytest.approx(d.mean() / (d.std(ddof=1) / np.sqrt(3)))
    assert not c["abs_mean_diff_exceeds_fold_sd"]
    s = evaluate.summarize(pf)
    assert s.loc[s.model == "A", "r2_std"].iloc[0] == pytest.approx(np.std([0.80, 0.90, 0.85], ddof=1))
    assert s.loc[s.model == "A", "n_test_total"].iloc[0] == 15


def test_fit_models_on_train_predict_matches_pipelines():
    rng = np.random.default_rng(4)
    n = 400
    idx = pd.date_range("2004-01-01", periods=n, freq="h")
    f = rng.normal(size=n)
    X = pd.DataFrame({"a": f + 0.1 * rng.normal(size=n), "b": f, "c": rng.normal(size=n)}, index=idx)
    y = pd.Series(X @ np.array([1.0, 0.5, -1.0]) + rng.normal(size=n), index=idx)
    fit = evaluate.fit_models_on_train(X, y, inner_gap=5)
    np.testing.assert_allclose(fit["OLS"].predict(X), LinearRegression().fit(X, y).predict(X), atol=1e-10)
    m = fit["Ridge-TSCV"]
    np.testing.assert_allclose(m.predict(X), models.ridge_pipeline(m.alpha).fit(X, y).predict(X), atol=1e-10)
    p = fit["PCR-TSCV"]
    np.testing.assert_allclose(p.predict(X), models.pcr_pipeline(p.k).fit(X, y).predict(X), atol=1e-10)


# --------------------------------------------------------------------------- #
# Regime stress-test extension
# --------------------------------------------------------------------------- #

EXTENSIONS = [r for r in config.EXTENSION_REGIMES if r != config.EXTENSION_BASELINE]


@pytest.fixture(scope="module")
def Xy8():
    rng = np.random.default_rng(config.SEED)
    n = 3600
    idx = pd.date_range("2004-03-10 18:00", periods=n, freq="h", name="timestamp")
    f = rng.normal(size=n)
    X = pd.DataFrame({c: 5 + f * (j % 3) + rng.normal(size=n) for j, c in enumerate(config.PRIMARY_FEATURES)}, index=idx)
    y = pd.Series(f + 0.2 * f**2 + np.sin(2 * np.pi * idx.hour / 24) + rng.normal(size=n), index=idx)
    return X, y


def test_regime_transform_columns_and_values(Xy8):
    X, _ = Xy8
    for name, spec in config.EXTENSION_REGIMES.items():
        t = evaluate.RegimeTransform.from_regime(name).fit(X)
        assert t.transform(X).shape == (len(X), spec["p"]) and len(set(t.names_)) == spec["p"]
        np.testing.assert_array_equal(t.unscaled(X).iloc[:, :8].to_numpy(), X.to_numpy())
    Z = models.standardize(X)[0]
    p8 = evaluate.RegimeTransform.from_regime("linear_p8").fit(X)
    np.testing.assert_allclose(p8.transform(X), Z, atol=1e-12)  # no added terms: the primary design
    t = evaluate.RegimeTransform.from_regime("s2sq_diurnal_p11").fit(X)
    assert t.names_[-3:] == ["S2^2", "sin24h", "cos24h"]
    expected = np.column_stack([Z, Z[:, 1] ** 2, np.sin(2 * np.pi * X.index.hour / 24), np.cos(2 * np.pi * X.index.hour / 24)])
    np.testing.assert_allclose(t.transform(X), models.standardize(expected)[0], atol=1e-10)
    names = evaluate.RegimeTransform.from_regime("poly2_diurnal2_p48").fit(X).names_
    assert {"T*AH", "T^2", "S1*S2", "sin12h", "cos12h"} <= set(names)


def test_regime_path_with_no_added_terms_reproduces_the_primary_models(Xy8):
    X, y = Xy8
    pf, _ = evaluate.regime_outer_cv(X, y, evaluate.RegimeTransform)
    ref = evaluate.outer_cv(X, y, models.outer_splitter(24), inner_gap=24)["per_fold"]
    for m in config.EXTENSION_MODELS:
        a, b = pf[pf.model == m].reset_index(), ref[ref.model == m].reset_index()
        np.testing.assert_allclose(a[["r2", "rmse", "mae"]], b[["r2", "rmse", "mae"]], atol=1e-10)
        if m == "Ridge-TSCV":
            np.testing.assert_array_equal(a["alpha"], b["alpha"])
        if m == "PCR-TSCV":
            np.testing.assert_array_equal(a["k"].astype(int), b["k"].astype(int))


def test_inner_cv_regime_matches_sklearn_pipeline_grid_search(Xy8):
    X, y = Xy8
    alphas = np.logspace(-2, 3, 11)
    r = evaluate.inner_ts_cv_regime(X, y, lambda: evaluate.RegimeTransform(poly2=True), alphas, gap=24)
    cv = TimeSeriesSplit(n_splits=config.INNER_N_SPLITS, gap=24)
    stages = (StandardScaler(), PolynomialFeatures(2, include_bias=False), StandardScaler())

    def grid(last, params):
        g = GridSearchCV(make_pipeline(*stages, *last), params, cv=cv, scoring="neg_mean_squared_error", refit=False).fit(X, y)
        return np.sqrt(-g.cv_results_["mean_test_score"])

    ridge = grid([Ridge(solver="svd")], {"ridge__alpha": alphas})
    ks = [1, 5, 20, 44]
    pcr = grid([PCA(svd_solver="full"), LinearRegression()], {"pca__n_components": ks})
    np.testing.assert_allclose(r["cv_rmse_alpha"], ridge, rtol=1e-9)
    np.testing.assert_allclose(r["cv_rmse_k"][np.array(ks) - 1], pcr, rtol=1e-9)
    assert r["best_alpha"] == alphas[np.argmin(ridge)]


def test_inner_cv_regime_rejects_blocks_with_fewer_rows_than_columns(Xy8):
    X, y = Xy8
    with pytest.raises(ValueError, match="rows for 48 columns"):
        evaluate.inner_ts_cv_regime(X.iloc[:300], y.iloc[:300], lambda: evaluate.RegimeTransform.from_regime("poly2_diurnal2_p48"))


def test_fold0_extrapolation_accounting(Xy8):
    X, y = Xy8
    pf, fits = evaluate.regime_outer_cv(X, y, lambda: evaluate.RegimeTransform.from_regime("poly2_diurnal2_p48"))
    z = evaluate.fold0_extrapolation(X, y, pf, fits[0])
    d = z["ridge_minus_ols_r2_by_fold"]
    assert z["delta_mean"] == pytest.approx(np.mean(d)) and z["delta_folds1to4_mean"] == pytest.approx(np.mean(d[1:]))
    assert z["share_of_total_gain_from_fold0"] == pytest.approx(d[0] / np.sum(d))
    assert z["beta_norm_ridge"] < z["beta_norm_ols"]
    top = z["top5_max_abs_z"]
    assert len(top) == 5 and top["max_abs_z"].is_monotonic_decreasing
    assert z["n_test_rows_extreme"] >= top["n_rows_extreme"].max()


def test_regime_extension_on_synthetic_rows(Xy8):
    X, y = Xy8
    primary = evaluate.outer_cv(X, y, models.outer_splitter(24), inner_gap=24)["per_fold"]
    e = evaluate.regime_extension(X, y, primary, B=30)
    base = e["regimes"][config.EXTENSION_BASELINE]
    ref = primary[primary.model.isin(config.EXTENSION_MODELS)].reset_index(drop=True)
    pd.testing.assert_frame_equal(base["per_fold"], ref.drop(columns="df"))  # baseline metrics are reused, not refitted
    for r in e["regimes"].values():
        v = r["variance"]
        assert 0 < v["analytical_trace_reduction_pct"] < 100 and v["bootstrap_trace_ridge"] < v["bootstrap_trace_ols"]
        s = r["summary"].set_index("model")
        assert s.loc["OLS", "r2_median"] == pytest.approx(np.median(r["per_fold"].query("model == 'OLS'")["r2"]))
    q = e["quadratic_ablation"]
    assert q["squared_feature"].tolist() == ["none", *config.PRIMARY_FEATURES]
    assert (q["p"].iloc[1:] == 11).all() and q.loc[0, "delta_r2_vs_harmonic_only"] == 0


@pytest.mark.skipif(not config.METRICS_JSON.is_file(), reason="results/metrics.json not generated")
def test_extension_json_has_all_keys_and_finite_values():
    M = json.loads(config.METRICS_JSON.read_text(encoding="ascii"))
    e = M["regime_extension"]
    assert set(e["regimes"]) == set(config.EXTENSION_REGIMES) and e["n"] == M["meta"]["n"]
    for name in EXTENSIONS:
        r = e["regimes"][name]
        assert r["p"] == config.EXTENSION_REGIMES[name]["p"] == len(r["features"])
        assert [s["model"] for s in r["summary"]] == list(config.EXTENSION_MODELS)
        assert len(r["per_fold"]) == config.OUTER_N_SPLITS * len(config.EXTENSION_MODELS)
        assert not any(f["pinned"] for f in r["per_fold"])
        numbers = [s[f"{m}_{a}"] for s in r["summary"] for m in ("r2", "rmse", "mae") for a in ("mean", "std", "median")]
        numbers += [r["max_vif"], r["max_ci_unit_length_with_intercept"], r["max_ci_zscore"], *r["variance"].values()]
        numbers += [f["r2"] for f in r["per_fold"]]
        assert all(isinstance(v, (int, float)) and math.isfinite(v) for v in numbers), name
    assert len(e["quadratic_ablation"]) == 9 and len(e["p48_fold0"]["top5_max_abs_z"]) == 5
    # Same rows, folds and bootstrap draws as the primary design.
    base = e["regimes"][config.EXTENSION_BASELINE]
    primary = {s["model"]: s for s in M["headline"]["primary_gap24_summary"]}
    for s in base["summary"]:
        assert s["r2_mean"] == primary[s["model"]]["r2_mean"] and s["rmse_mean"] == primary[s["model"]]["rmse_mean"]
    boot = next(b for b in M["headline"]["bootstrap_trace_reduction"] if b["scheme"] == "calendar_day" and b["model"] == "OLS")
    assert base["variance"]["bootstrap_trace_ols"] == pytest.approx(boot["trace_var"], rel=1e-10)


# --------------------------------------------------------------------------- #
# Supplementary analyses (raw data)
# --------------------------------------------------------------------------- #

requires_raw = pytest.mark.skipif(not config.RAW_XLSX.is_file(), reason="raw workbook not present")


@pytest.fixture(scope="module")
def clean():
    from src import data_prep
    return data_prep.load_clean()


@requires_raw
def test_raw_c6h6_is_a_basis_function_of_s2(clean):
    r = evaluate.c6h6_basis_comparison(clean)
    ols = r["table"].query("model == 'OLS'").set_index("design")["r2_mean"]
    assert (r["table"]["n"] == 7344).all()
    assert ols["primary"] == pytest.approx(0.8391, abs=5e-5)
    assert ols["+C6H6(GT)"] == pytest.approx(0.8754, abs=5e-5)
    assert abs(ols["+S2^2"] - ols["+C6H6(GT)"]) < 0.001  # the gain is reproduced by a curvature term
    assert r["c6h6_on_s2_and_s2sq_r2_in_sample"] > 0.9999


@requires_raw
def test_raw_nox_regime_shift(clean):
    r = evaluate.nox_fold_stats(clean)
    f = r["folds"].set_index("fold")
    assert r["n"] == 7396 and r["ols_in_sample_r2"] == pytest.approx(0.8414, abs=5e-5)
    assert f.loc[2, "test_mean"] > 2.5 * f.loc[2, "train_mean"]  # autumn level far above training level
    assert f.loc[2, "ols_pred_mean"] < f.loc[2, "test_mean"]
    assert f.loc[[1, 2], "ols_r2"].max() < 0.45 < 0.82 < f.loc[[3, 4], "ols_r2"].min()


@requires_raw
def test_raw_pcr_fold_breakdown_pc8(clean):
    from src import data_prep
    X, y = data_prep.design_dataset(clean, "primary")
    (b,) = evaluate.pcr_fold_breakdown(X, y)
    assert b["fold"] == 1 and b["chosen_k"] == 6
    tm = b["test_metrics_by_k"].set_index("k")["r2"]
    assert tm[6] == pytest.approx(0.7225, abs=5e-5) and tm[8] == pytest.approx(0.7952, abs=5e-5)
    assert tm[7] == pytest.approx(tm[6], abs=5e-5)  # PC7 adds nothing; the loss is PC8
    pc8 = b["training_pc_table"].set_index("component").loc[8]
    assert pc8["variance_share"] < 0.002 and pc8["test_corr2_with_target"] > 0.15


@requires_raw
def test_raw_quadratic_ablation(clean):
    from src import data_prep
    X, y = data_prep.design_dataset(clean, "primary")
    q = evaluate.quadratic_ablation(X, y).set_index("squared_feature")
    d = q["delta_r2_vs_harmonic_only"].drop("none")
    assert d.idxmax() == "PT08.S2(NMHC)" and d.idxmin() == "T"
    assert (d[list(config.METAL_OXIDE_SENSORS)] > 0.01).all()  # every sensor square helps
    assert (d[list(config.METEOROLOGY)] < 0.001).all()  # no meteorological square does
    assert q.loc["T", "r2_folds"][0] < q.loc["none", "r2_folds"][0] - 0.2  # T^2 fails by extrapolating in fold 0
    assert q.loc["none", "r2_mean"] < 0.8391  # the harmonic alone does not improve on the baseline
