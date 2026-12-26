"""Leakage guarantees for the chronological evaluation.

1. Train timestamps strictly precede test timestamps, and the realised clock
   separation meets the gap (>= 25 h for gap=24, >= 74 h for gap=72 on the data).
2. Test indices are identical across the gap ablation; only the training set
   shrinks (its most recent ``gap`` rows are dropped).
3. Mutating test-fold (and later) rows changes NOTHING that was fitted:
   scaler mean/scale, PCA components, chosen alpha and k, coefficients.
4. Random K-fold is demonstrably leaky (labelled baseline only).
5. The regime extension (two scalers + PolynomialFeatures) obeys the same rules in
   every outer AND inner split.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config, data_prep, evaluate, models


def _synthetic(n: int = 900, seed: int = config.SEED) -> tuple[pd.DataFrame, pd.Series]:
    """Hourly data with deliberate gaps, collinear predictors and an AR(1) error."""
    rng = np.random.default_rng(seed)
    full = pd.date_range("2004-03-10 18:00", periods=n + 60, freq="h", name="timestamp")
    idx = full.delete(np.r_[100:103, 400:430, 700:727])[:n]
    f = rng.normal(size=n)
    X = pd.DataFrame({"s1": f + 0.2 * rng.normal(size=n), "s2": f + 0.2 * rng.normal(size=n),
                      "t": rng.normal(size=n), "rh": rng.normal(size=n)}, index=idx)
    e = np.zeros(n)
    for i in range(1, n):
        e[i] = 0.7 * e[i - 1] + rng.normal(scale=0.5)
    y = pd.Series(1 + X["s1"] + 0.5 * X["s2"] - 0.3 * X["t"] + e, index=idx)
    return X, y


# --------------------------------------------------------------------------- #
# 1-2. Ordering, separation, identical test sets
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("gap", [0, 24, 72])
def test_train_strictly_before_test_and_gap_rows(gap):
    X, _ = _synthetic()
    for tr, te in models.outer_splitter(gap).split(X):
        assert X.index[tr].max() < X.index[te].min()
        assert te[0] - tr[-1] - 1 == gap
        sep_h = (X.index[te].min() - X.index[tr].max()) / pd.Timedelta(hours=1)
        assert sep_h >= gap + 1


def test_test_indices_identical_across_gap_ablation():
    X, _ = _synthetic()
    tests = {g: [te for _, te in models.outer_splitter(g).split(X)] for g in config.GAP_ABLATION_ROWS}
    trains = {g: [tr for tr, _ in models.outer_splitter(g).split(X)] for g in config.GAP_ABLATION_ROWS}
    for g in config.GAP_ABLATION_ROWS:
        for a, b in zip(tests[0], tests[g], strict=True):
            np.testing.assert_array_equal(a, b)
        for a, b in zip(trains[0], trains[g], strict=True):
            np.testing.assert_array_equal(b, a[: len(a) - g])  # only the most recent g rows are removed


# --------------------------------------------------------------------------- #
# 3. Mutating test (and future) rows leaves every fitted quantity unchanged
# --------------------------------------------------------------------------- #


def test_mutating_test_and_future_rows_changes_nothing_fitted():
    X, y = _synthetic()
    gap = 24
    splits = list(models.outer_splitter(gap).split(X))
    tr, te = splits[2]  # a middle fold: rows after the test block also exist
    _, fit_a = evaluate.evaluate_split(X, y, tr, te, inner_gap=gap)

    after = np.arange(te[0], len(X))  # test rows and everything later
    Xm, ym = X.copy(), y.copy()
    Xm.iloc[after] = Xm.iloc[after] * 10.0 + 999.0
    ym.iloc[after] = -ym.iloc[after] + 100.0
    rows_b, fit_b = evaluate.evaluate_split(Xm, ym, tr, te, inner_gap=gap)

    for name in evaluate.MODEL_ORDER:
        a, b = fit_a[name], fit_b[name]
        np.testing.assert_array_equal(a.mean, b.mean)
        np.testing.assert_array_equal(a.scale, b.scale)
        np.testing.assert_array_equal(a.coef_std, b.coef_std)
        assert a.intercept_std == b.intercept_std
        assert a.alpha == b.alpha and a.k == b.k
        if a.pca_components is not None:
            np.testing.assert_array_equal(a.pca_components, b.pca_components)
    # Sanity: the mutation did reach the scored rows.
    rows_a, _ = evaluate.evaluate_split(X, y, tr, te, inner_gap=gap)
    assert rows_a[0]["rmse"] != rows_b[0]["rmse"]


def test_scaler_statistics_come_from_training_rows_only():
    X, y = _synthetic()
    tr, te = list(models.outer_splitter(24).split(X))[1]
    _, fit = evaluate.evaluate_split(X, y, tr, te, inner_gap=24)
    np.testing.assert_allclose(fit["OLS"].mean, X.iloc[tr].mean().to_numpy(), rtol=1e-12)
    np.testing.assert_allclose(fit["OLS"].scale, X.iloc[tr].std(ddof=0).to_numpy(), rtol=1e-12)
    np.testing.assert_allclose(fit["PCR-TSCV"].mean, fit["OLS"].mean, rtol=1e-12)


# --------------------------------------------------------------------------- #
# 4. The leaky baseline really is leaky
# --------------------------------------------------------------------------- #


def test_random_kfold_baseline_is_leaky():
    X, _ = _synthetic()
    leaky = any(X.index[tr].max() > X.index[te].min() for tr, te in evaluate.leaky_kfold().split(X))
    assert leaky, "random K-fold must interleave train and test in time (it is the labelled leaky baseline)"


# --------------------------------------------------------------------------- #
# 5. Regime extension: both scalers and the expansion are fitted on training rows only
# --------------------------------------------------------------------------- #

EXTENSIONS = [r for r in config.EXTENSION_REGIMES if r != config.EXTENSION_BASELINE]


def _synthetic_primary_columns(n: int = 3600) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(config.SEED)
    idx = pd.date_range("2004-03-10 18:00", periods=n + 40, freq="h", name="timestamp").delete(np.r_[300:340])
    f = rng.normal(size=n)
    X = pd.DataFrame({c: 10 * j + f * (j % 3) + rng.normal(size=n) for j, c in enumerate(config.PRIMARY_FEATURES)}, index=idx)
    y = pd.Series(f + 0.3 * X.iloc[:, 1] ** 2 / 100 + rng.normal(size=n), index=idx)
    return X, y


@pytest.mark.parametrize("regime", EXTENSIONS)
def test_extension_mutating_test_and_future_rows_changes_nothing_fitted(regime):
    X, y = _synthetic_primary_columns()
    tr, te = list(models.outer_splitter(24).split(X))[3]  # rows after the test block also exist
    Xm, ym = X.copy(), y.copy()
    Xm.iloc[te[0]:] = Xm.iloc[te[0]:] * 10.0 + 999.0
    ym.iloc[te[0]:] = -ym.iloc[te[0]:] + 100.0

    def fit(Xs, ys):
        return evaluate.fit_regime_on_train(Xs.iloc[tr], ys.iloc[tr], lambda: evaluate.RegimeTransform.from_regime(regime), 24)

    a, b = fit(X, y), fit(Xm, ym)
    for s in ("scaler1_", "scaler2_"):
        np.testing.assert_array_equal(getattr(a.transform, s).mean_, getattr(b.transform, s).mean_)
        np.testing.assert_array_equal(getattr(a.transform, s).scale_, getattr(b.transform, s).scale_)
    assert a.alpha == b.alpha and a.k == b.k and a.intercept == b.intercept
    for m in config.EXTENSION_MODELS:
        np.testing.assert_array_equal(a.coefs[m], b.coefs[m])
        assert not np.allclose(a.predict(X.iloc[te], m), b.predict(Xm.iloc[te], m))  # the mutation did reach the test rows


@pytest.mark.parametrize("regime", EXTENSIONS)
def test_extension_transforms_only_ever_fit_on_rows_before_the_scored_block(regime, monkeypatch):
    X, y = _synthetic_primary_columns()
    seen = []
    original = evaluate.RegimeTransform.fit

    def spy(self, Xs):
        seen.append(Xs.index)
        return original(self, Xs)

    monkeypatch.setattr(evaluate.RegimeTransform, "fit", spy)
    evaluate.regime_outer_cv(X, y, lambda: evaluate.RegimeTransform.from_regime(regime), gap=24)
    expected = []
    for tr, te in models.outer_splitter(24).split(X):
        expected.append(X.index[tr])  # the outer refit, before its test block
        assert X.index[tr].max() < X.index[te].min()
        for itr, iva in models.outer_splitter(24, config.INNER_N_SPLITS).split(tr):
            expected.append(X.index[tr[itr]])  # every inner refit, before its validation block
            assert X.index[tr[itr]].max() < X.index[tr[iva]].min()
    assert len(seen) == len(expected) == config.OUTER_N_SPLITS * (1 + config.INNER_N_SPLITS)
    for s, e in zip(seen, expected, strict=True):
        pd.testing.assert_index_equal(s, e)


def test_extension_second_stage_statistics_come_from_training_rows_only():
    X, _ = _synthetic_primary_columns()
    tr, te = list(models.outer_splitter(24).split(X))[1]
    t = evaluate.RegimeTransform.from_regime("poly2_diurnal2_p48").fit(X.iloc[tr])
    Z = t.transform(X.iloc[tr])
    np.testing.assert_allclose(Z.mean(axis=0), 0, atol=1e-10)
    np.testing.assert_allclose(Z.std(axis=0), 1, atol=1e-10)
    assert np.abs(t.transform(X.iloc[te]).mean(axis=0)).max() > 0.01  # test rows are scaled, not re-centred


# --------------------------------------------------------------------------- #
# Raw data: realised clock separation on the primary sample
# --------------------------------------------------------------------------- #

requires_raw = pytest.mark.skipif(not config.RAW_XLSX.is_file(), reason="raw workbook not present")


@requires_raw
@pytest.mark.parametrize("gap,min_hours", [(0, 1), (24, 25), (72, 74)])
def test_raw_primary_clock_separation(gap, min_hours):
    X, _ = data_prep.design_dataset(data_prep.load_clean(), "primary")
    for tr, te in models.outer_splitter(gap).split(X):
        assert X.index[tr].max() < X.index[te].min()
        assert (X.index[te].min() - X.index[tr].max()) / pd.Timedelta(hours=1) >= min_hours
    rep = models.fold_report(X.index, models.outer_splitter(gap))
    assert rep["clock_gap_hours"].min() == min_hours
