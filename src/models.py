"""Models under identical chronological folds: OLS (+HAC), Ridge (closed forms + CV), PCR.

Conventions (read before the code)
----------------------------------
Standardised space. Z = (X - mean) / sd with sd the population standard
deviation (ddof = 0), exactly as ``StandardScaler``. Then Z'Z = n R, where R is
the correlation matrix. Ridge is always fitted to (Z, y - ybar) with an
unpenalised intercept equal to ybar.

Penalty scaling. sklearn ``Ridge(alpha=a)`` minimises ||y_c - Z w||^2 + a ||w||^2,
so w = (Z'Z + a I)^{-1} Z'y_c. The classical estimators are defined in
*correlation form* Z_u = Z / sqrt(n) (Z_u'Z_u = R), with penalty k:
(R + k I) w_u = Z_u'y_c. Substituting Z = sqrt(n) Z_u gives a = n k and
w = w_u / sqrt(n). Equivalently, a (1/n)-scaled loss (1/n)||.||^2 + lambda||w||^2
corresponds to a = n lambda. Every alpha reported is in sklearn units; the
correlation-form k is reported next to it.

* HKB (Hoerl, Kennard & Baldwin 1975): k = p sigma^2 / (b_u'b_u). Because
  b_u = sqrt(n) b_z, n k_u = p sigma^2 / (b_z'b_z): the formula gives the same
  fitted model in either space.
* LW (Lawless & Wang 1976): k = p sigma^2 / sum_j d_j gamma_j^2, with d_j the
  eigenvalues of R and gamma = V'b_u (canonical coordinates). The denominator
  equals ||Z b_z||^2 in ANY scaling, so applying the formula naively in Z space
  gives an alpha n times too small. The conversion a = n k is mandatory here.
* sigma^2 = RSS_OLS / (n - p - 1) in both.

Chronological splitting. ``TimeSeriesSplit(gap=g)`` removes g ROWS between train
and test, not g clock hours. Complete-case rows have gaps, so the clock-hour
separation is reported for every fold (``fold_report``).

Run ``python -m src.models`` to print every model check and write
``results/models.json``. No test-fold metric is computed here (see ``src.evaluate``):
outer folds are used only to show what the inner, train-only tuning selects.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, Ridge, RidgeCV
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config, data_prep, diagnostics

# --------------------------------------------------------------------------- #
# Chronological splitting
# --------------------------------------------------------------------------- #


def outer_splitter(gap: int, n_splits: int = config.OUTER_N_SPLITS) -> TimeSeriesSplit:
    """Expanding-window splitter. ``gap`` counts ROWS removed before each test block."""
    return TimeSeriesSplit(n_splits=n_splits, gap=gap)


def fold_report(index: pd.DatetimeIndex, splitter: TimeSeriesSplit) -> pd.DataFrame:
    """Per fold: row counts, boundaries and the actual clock-hour separation.

    ``clock_gap_hours`` = first test timestamp - last train timestamp. With
    ``gap = g`` rows it is at least g + 1 hours, and more whenever data gaps fall
    in the dropped stretch.
    """
    if not index.is_monotonic_increasing:
        raise ValueError("index must be sorted chronologically")
    rows = []
    for k, (tr, te) in enumerate(splitter.split(np.arange(len(index)))):
        train_end, test_start = index[tr[-1]], index[te[0]]
        rows.append(
            {
                "fold": k,
                "n_train": int(len(tr)),
                "n_test": int(len(te)),
                "train_start": index[tr[0]],
                "train_end": train_end,
                "test_start": test_start,
                "test_end": index[te[-1]],
                "gap_rows": int(te[0] - tr[-1] - 1),
                "clock_gap_hours": float((test_start - train_end) / pd.Timedelta(hours=1)),
                "train_before_test": bool(index[tr].max() < index[te].min()),
            }
        )
    return pd.DataFrame(rows)


def gap_ablation(index: pd.DatetimeIndex, gaps: Sequence[int] = config.GAP_ABLATION_ROWS) -> dict[str, pd.DataFrame]:
    return {str(g): fold_report(index, outer_splitter(g)) for g in gaps}


# --------------------------------------------------------------------------- #
# Standardisation
# --------------------------------------------------------------------------- #


def standardize(X: pd.DataFrame | np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Z = (X - mean) / sd (ddof = 0), identical to ``StandardScaler``."""
    A = np.asarray(X, dtype=float)
    mean = A.mean(axis=0)
    sd = A.std(axis=0, ddof=0)
    return (A - mean) / sd, mean, sd


# --------------------------------------------------------------------------- #
# Model 1: OLS with ordinary, HC3 and Newey-West HAC standard errors
# --------------------------------------------------------------------------- #


def newey_west_rule_of_thumb(n: int) -> int:
    """Newey & West (1994) rule of thumb: L = floor(4 (n / 100)^(2/9))."""
    return int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))


def _lag1_pairs(g_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a, b = g_grid[:-1], g_grid[1:]
    m = ~np.isnan(a) & ~np.isnan(b)
    return a[m], b[m]


def andrews_bartlett_bandwidth(scores: pd.DataFrame) -> dict[str, Any]:
    """Andrews (1991) AR(1) plug-in bandwidth for the Bartlett kernel.

    For each score series g_a (columns of ``scores`` on a timestamp index), fit
    AR(1) by least squares on pairs exactly 1 hour apart: rho_a, innovation
    variance s_a^2. Then
      alpha(1) = sum_a 4 rho_a^2 s_a^4 / ((1-rho_a)^6 (1+rho_a)^2)
                 / sum_a s_a^4 / (1-rho_a)^4,
      S_T = 1.1447 (alpha(1) T)^(1/3).
    Bartlett weights are 1 - j / S_T; statsmodels uses 1 - j / (L + 1), so
    L = ceil(S_T) - 1. Equal weights w_a = 1; scores should be built from
    standardised regressors so no column dominates by units.
    """
    num = den = 0.0
    per = {}
    for col in scores.columns:
        g = diagnostics.to_hourly_grid(scores[col]).to_numpy(dtype=float)
        prev, cur = _lag1_pairs(g)
        rho = float(np.dot(prev, cur) / np.dot(prev, prev))
        s2 = float(np.mean((cur - rho * prev) ** 2))
        per[col] = {"rho": rho, "innovation_var": s2}
        num += 4 * rho**2 * s2**2 / ((1 - rho) ** 6 * (1 + rho) ** 2)
        den += s2**2 / (1 - rho) ** 4
    alpha1 = num / den
    T = len(scores)
    s_t = 1.1447 * (alpha1 * T) ** (1.0 / 3.0)
    return {"alpha1": alpha1, "S_T": s_t, "maxlags": int(math.ceil(s_t) - 1), "per_score_ar1": per}


def hac_cov_clock(exog: np.ndarray, resid: np.ndarray, index: pd.DatetimeIndex, maxlags: int) -> np.ndarray:
    """Bartlett HAC covariance with lags counted in CLOCK hours (amplitude-modulated).

    Scores g_t = x_t e_t are placed on the full hourly grid with g_t = 0 in
    gaps (Parzen 1963; Datta & Du 2012, "amplitude-modulated" series). Then
      Gamma_j = sum_t g_t g_{t-j}'   (only pairs exactly j hours apart contribute),
      S = Gamma_0 + sum_{j=1}^{L} (1 - j/(L+1)) (Gamma_j + Gamma_j'),
      Cov = (X'X)^{-1} S (X'X)^{-1}.
    With no gaps this equals statsmodels' HAC (``use_correction=False``) exactly.
    """
    hours = ((index - index[0]) / pd.Timedelta(hours=1)).to_numpy()
    if not np.allclose(hours, np.round(hours)) or np.any(np.diff(hours) <= 0):
        raise ValueError("index must be strictly increasing on whole hours")
    pos = np.round(hours).astype(int)
    q = exog.shape[1]
    G = np.zeros((pos[-1] + 1, q))
    G[pos] = exog * resid[:, None]
    S = G.T @ G
    for j in range(1, maxlags + 1):
        gam = G[j:].T @ G[:-j]
        S += (1.0 - j / (maxlags + 1.0)) * (gam + gam.T)
    bread = np.linalg.inv(exog.T @ exog)
    return bread @ S @ bread


def ols_fit(X: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
    """OLS via statsmodels and sklearn, coefficients checked against each other."""
    exog = sm.add_constant(X, prepend=True, has_constant="raise")
    res = sm.OLS(y, exog).fit()
    lr = LinearRegression().fit(X, y)
    sk = np.concatenate([[lr.intercept_], lr.coef_])
    return {"statsmodels": res, "sklearn": lr, "max_abs_coef_diff_sm_vs_sklearn": float(np.max(np.abs(res.params.to_numpy() - sk)))}


def se_comparison(X: pd.DataFrame, y: pd.Series, lags: Sequence[int] | None = None) -> dict[str, Any]:
    """Coefficient SEs side by side: ordinary, HC3, HAC by row lags, HAC by clock lags.

    Lags: Newey-West rule of thumb, Andrews AR(1) plug-in, and fixed 24/48/72.
    Neither HAC version is perfect with 195 gaps. Row-lag HAC treats rows
    across a gap as adjacent. Clock-lag HAC respects elapsed time but simply
    has fewer pairs near gaps. Their agreement is itself a robustness check.
    """
    fit = ols_fit(X, y)
    res = fit["statsmodels"]
    exog = res.model.exog
    e = res.resid.to_numpy()
    n = len(y)

    Z, _, _ = standardize(X)
    scores = pd.DataFrame(Z * e[:, None], index=X.index, columns=X.columns)
    andrews = andrews_bartlett_bandwidth(scores)
    nw = newey_west_rule_of_thumb(n)
    lag_set = {"nw_rule": nw, "andrews": andrews["maxlags"], "24": 24, "48": 48, "72": 72}
    if lags is not None:
        lag_set = {str(L): int(L) for L in lags}

    names = ["const", *X.columns]
    table = pd.DataFrame({"coef": res.params.to_numpy(), "se_ols": res.bse.to_numpy()}, index=pd.Index(names, name="term"))
    table["se_hc3"] = res.get_robustcov_results(cov_type="HC3").bse
    for label, L in lag_set.items():
        rows = res.get_robustcov_results(cov_type="HAC", maxlags=L, use_correction=False).bse
        clock = np.sqrt(np.diag(hac_cov_clock(exog, e, X.index, L)))
        table[f"se_hac_rows_L{L}"] = rows
        table[f"se_hac_clock_L{L}"] = clock
    table["coef_std"] = np.concatenate([[np.nan], res.params.to_numpy()[1:] * X.std(ddof=0).to_numpy()])
    return {
        "n": int(n),
        "r2_in_sample": float(res.rsquared),
        "sigma2_hat": float(res.scale),
        "max_abs_coef_diff_sm_vs_sklearn": fit["max_abs_coef_diff_sm_vs_sklearn"],
        "lags": lag_set,
        "andrews": andrews,
        "table": table,
    }


# --------------------------------------------------------------------------- #
# Model 2: Ridge
# --------------------------------------------------------------------------- #


def ridge_coef_svd(Z: np.ndarray, yc: np.ndarray, alpha: float) -> np.ndarray:
    """w = V diag(d / (d^2 + alpha)) U'y_c   (thin SVD Z = U diag(d) V')."""
    U, d, Vt = np.linalg.svd(Z, full_matrices=False)
    return Vt.T @ ((d / (d**2 + alpha)) * (U.T @ yc))


def ridge_coef_normal(Z: np.ndarray, yc: np.ndarray, alpha: float) -> np.ndarray:
    """w = (Z'Z + alpha I)^{-1} Z'y_c."""
    p = Z.shape[1]
    return np.linalg.solve(Z.T @ Z + alpha * np.eye(p), Z.T @ yc)


def ridge_path(Z: np.ndarray, yc: np.ndarray, alphas: np.ndarray) -> np.ndarray:
    """Coefficients for every alpha (rows) from one SVD."""
    U, d, Vt = np.linalg.svd(Z, full_matrices=False)
    uty = U.T @ yc
    shrink = d[None, :] / (d[None, :] ** 2 + np.asarray(alphas)[:, None])
    return (shrink * uty[None, :]) @ Vt


def effective_df(Z: np.ndarray, alphas: np.ndarray) -> np.ndarray:
    """df(alpha) = sum_j d_j^2 / (d_j^2 + alpha), d_j singular values of Z (slopes only)."""
    d2 = np.linalg.svd(Z, compute_uv=False) ** 2
    return (d2[None, :] / (d2[None, :] + np.asarray(alphas)[:, None])).sum(axis=1)


def ols_sigma2(Z: np.ndarray, yc: np.ndarray) -> tuple[np.ndarray, float]:
    """OLS slopes in Z space and sigma^2 = RSS / (n - p - 1) (intercept counted)."""
    n, p = Z.shape
    b, *_ = np.linalg.lstsq(Z, yc, rcond=None)
    rss = float(np.sum((yc - Z @ b) ** 2))
    return b, rss / (n - p - 1)


def hkb_alpha(Z: np.ndarray, yc: np.ndarray) -> dict[str, float]:
    """Hoerl-Kennard-Baldwin: k_u = p sigma^2 / (b_u'b_u) in correlation form; alpha = n k_u."""
    n, p = Z.shape
    b_z, s2 = ols_sigma2(Z, yc)
    b_u = np.sqrt(n) * b_z
    k_u = p * s2 / float(b_u @ b_u)
    return {"k_correlation_form": k_u, "alpha_sklearn": n * k_u, "sigma2": s2,
            "alpha_formula_applied_in_Z_space": p * s2 / float(b_z @ b_z)}


def lw_alpha(Z: np.ndarray, yc: np.ndarray) -> dict[str, float]:
    """Lawless-Wang: k_u = p sigma^2 / sum_j d_j gamma_j^2 (canonical, correlation form); alpha = n k_u.

    d_j = eigenvalues of R = Z_u'Z_u = (singular values of Z_u)^2, gamma = V'b_u.
    """
    n, p = Z.shape
    b_z, s2 = ols_sigma2(Z, yc)
    Zu = Z / np.sqrt(n)
    b_u = np.sqrt(n) * b_z
    _, sv, Vt = np.linalg.svd(Zu, full_matrices=False)
    d = sv**2
    gamma = Vt @ b_u
    denom = float(np.sum(d * gamma**2))
    k_u = p * s2 / denom
    return {"k_correlation_form": k_u, "alpha_sklearn": n * k_u, "sigma2": s2,
            "canonical_denominator": denom, "fitted_ss_denominator": float(np.sum((Z @ b_z) ** 2)),
            "alpha_formula_applied_in_Z_space_WRONG": p * s2 / float(np.sum((Z @ b_z) ** 2))}


def gcv_curve(Z: np.ndarray, yc: np.ndarray, alphas: np.ndarray) -> np.ndarray:
    """GCV(alpha) = (RSS(alpha) / n) / (1 - (df(alpha) + 1) / n)^2  (+1 for the intercept)."""
    n = Z.shape[0]
    U, d, _ = np.linalg.svd(Z, full_matrices=False)
    uty = U.T @ yc
    resid_perp = float(yc @ yc - uty @ uty)  # part of y_c outside col(Z)
    out = np.empty(len(alphas))
    for i, a in enumerate(alphas):
        f = d**2 / (d**2 + a)
        rss = resid_perp + float(np.sum(((1 - f) * uty) ** 2))
        out[i] = (rss / n) / (1 - (f.sum() + 1) / n) ** 2
    return out


def loo_alpha_sklearn(Z: np.ndarray, y: np.ndarray, alphas: np.ndarray) -> float:
    """sklearn RidgeCV default (cv=None): exact efficient leave-one-out via the SVD.

    Note: sklearn calls this mode "gcv_mode" but it computes LOO (hat-diagonal
    shortcut), not Golub-Heath-Wahba GCV; ``gcv_curve`` is the true GCV.
    Both assume exchangeable rows and are optimistic under autocorrelation.
    """
    return float(RidgeCV(alphas=alphas, gcv_mode="svd").fit(Z, y).alpha_)


def boundary_check(grid: np.ndarray, best: float) -> dict[str, Any]:
    i = int(np.argmin(np.abs(np.log10(grid) - np.log10(best))))
    return {
        "best": float(best),
        "index": i,
        "grid_min": float(grid[0]),
        "grid_max": float(grid[-1]),
        "pinned_to_boundary": bool(i == 0 or i == len(grid) - 1),
        "decades_from_lower": float(np.log10(best / grid[0])),
        "decades_from_upper": float(np.log10(grid[-1] / best)),
    }


def inner_ts_cv_ridge(
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray,
    alphas: np.ndarray = config.ALPHA_GRID,
    gap: int = 0,
    n_splits: int = config.INNER_N_SPLITS,
) -> dict[str, Any]:
    """Inner expanding-window CV for alpha on TRAINING data only.

    For each inner split the scaler is fitted on the inner-train rows only, and
    the whole alpha path comes from one SVD. Mean squared error is averaged over
    inner folds (equal-size blocks), as in GridSearchCV with neg MSE.
    """
    A = np.asarray(X, dtype=float)
    b = np.asarray(y, dtype=float)
    mse = np.zeros((n_splits, len(alphas)))
    for k, (tr, va) in enumerate(TimeSeriesSplit(n_splits=n_splits, gap=gap).split(A)):
        Ztr, mu, sd = standardize(A[tr])
        ybar = b[tr].mean()
        W = ridge_path(Ztr, b[tr] - ybar, alphas)  # (n_alpha, p)
        pred = ybar + ((A[va] - mu) / sd) @ W.T  # (n_va, n_alpha)
        mse[k] = np.mean((b[va][:, None] - pred) ** 2, axis=0)
    mean_mse = mse.mean(axis=0)
    best = float(alphas[int(np.argmin(mean_mse))])
    return {"alphas": alphas, "cv_rmse": np.sqrt(mean_mse), "fold_mse": mse, "best_alpha": best,
            "boundary": boundary_check(alphas, best), "gap_rows": int(gap), "n_splits": int(n_splits)}


def ridge_pipeline(alpha: float) -> Pipeline:
    return Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=alpha, solver="svd"))])


def ridge_verification(Z: np.ndarray, y: np.ndarray, alphas: dict[str, float]) -> pd.DataFrame:
    """Max |difference| between SVD, normal equations and sklearn Ridge for each alpha."""
    yc = y - y.mean()
    rows = []
    for name, a in alphas.items():
        w_svd = ridge_coef_svd(Z, yc, a)
        w_ne = ridge_coef_normal(Z, yc, a)
        sk = Ridge(alpha=a, solver="svd").fit(Z, y)
        rows.append({
            "estimator": name, "alpha": a,
            "max_abs_svd_vs_normal": float(np.max(np.abs(w_svd - w_ne))),
            "max_abs_svd_vs_sklearn": float(np.max(np.abs(w_svd - sk.coef_))),
            "abs_intercept_vs_ybar": float(abs(sk.intercept_ - y.mean())),
        })
    return pd.DataFrame(rows)


def ridge_analysis(X: pd.DataFrame, y: pd.Series, alphas: np.ndarray = config.ALPHA_GRID, gap: int = 0) -> dict[str, Any]:
    """All ridge quantities on one (training) sample: closed forms, GCV, LOO, inner TS-CV, path."""
    Z, _, _ = standardize(X)
    yv = y.to_numpy(dtype=float)
    yc = yv - yv.mean()
    hkb, lw = hkb_alpha(Z, yc), lw_alpha(Z, yc)
    gcv = gcv_curve(Z, yc, alphas)
    gcv_best = float(alphas[int(np.argmin(gcv))])
    loo_best = loo_alpha_sklearn(Z, yv, alphas)
    inner = inner_ts_cv_ridge(X, y, alphas, gap=gap)
    chosen = {"HKB": hkb["alpha_sklearn"], "LW": lw["alpha_sklearn"], "GCV": gcv_best,
              "LOO": loo_best, "TS-CV": inner["best_alpha"]}
    return {
        "n": int(len(y)),
        "p": int(X.shape[1]),
        "hkb": hkb,
        "lw": lw,
        "gcv": {"curve": gcv, "best_alpha": gcv_best, "boundary": boundary_check(alphas, gcv_best)},
        "loo": {"best_alpha": loo_best, "boundary": boundary_check(alphas, loo_best)},
        "inner_ts_cv": inner,
        "chosen_alphas": chosen,
        "df_at_chosen": {k: float(effective_df(Z, np.array([a]))[0]) for k, a in chosen.items()},
        "verification": ridge_verification(Z, yv, chosen),
        "path": ridge_path(Z, yc, alphas),
        "effective_df": effective_df(Z, alphas),
        "features": list(X.columns),
    }


# --------------------------------------------------------------------------- #
# Model 3: Principal component regression
# --------------------------------------------------------------------------- #


def pcr_pipeline(n_components: int) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=n_components, svd_solver="full")),
        ("ols", LinearRegression()),
    ])


def inner_ts_cv_pcr(X: pd.DataFrame, y: pd.Series, gap: int = 0, n_splits: int = config.INNER_N_SPLITS) -> dict[str, Any]:
    """Choose k in {1..p} by inner expanding-window CV on training data only."""
    p = X.shape[1]
    ks = list(range(1, p + 1))
    gs = GridSearchCV(pcr_pipeline(p), {"pca__n_components": ks},
                      cv=TimeSeriesSplit(n_splits=n_splits, gap=gap), scoring="neg_mean_squared_error", refit=False)
    gs.fit(X, y)
    rmse = np.sqrt(-gs.cv_results_["mean_test_score"])
    best = int(ks[int(np.argmin(rmse))])
    return {"k_grid": ks, "cv_rmse": rmse, "best_k": best, "gap_rows": int(gap), "n_splits": int(n_splits),
            "best_is_full_rank": bool(best == p)}


def pcr_backtransform(pipe: Pipeline) -> dict[str, np.ndarray | float]:
    """Map PCR to coefficients on standardised and raw predictors.

    Pipeline prediction: yhat = c + (Z - mu_pca) V_k gamma. Hence
      beta_std = V_k gamma,  intercept_std = c - mu_pca . beta_std,
      beta_raw = beta_std / sd,  intercept_raw = intercept_std - sum(beta_raw * mean).
    """
    sc, pca, ols = pipe.named_steps["scaler"], pipe.named_steps["pca"], pipe.named_steps["ols"]
    Vk = pca.components_.T
    beta_std = Vk @ ols.coef_
    icpt_std = float(ols.intercept_ - pca.mean_ @ beta_std)
    beta_raw = beta_std / sc.scale_
    icpt_raw = float(icpt_std - beta_raw @ sc.mean_)
    return {"beta_std": beta_std, "intercept_std": icpt_std, "beta_raw": beta_raw, "intercept_raw": icpt_raw}


def pc_target_contribution(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Per principal component: variance share and its contribution to R^2.

    PC scores are orthogonal and centred, so R^2(OLS on all PCs) = sum_j corr(y, t_j)^2.
    Jolliffe (1982): a low-variance PC can still carry a large share of R^2,
    and dropping it then costs fit.
    """
    pipe = pcr_pipeline(X.shape[1]).fit(X, y)
    pca = pipe.named_steps["pca"]
    T = pca.transform(pipe.named_steps["scaler"].transform(X))
    yv = y.to_numpy(dtype=float)
    r2 = np.array([np.corrcoef(T[:, j], yv)[0, 1] ** 2 for j in range(T.shape[1])])
    return pd.DataFrame({
        "component": np.arange(1, T.shape[1] + 1),
        "eigenvalue": pca.explained_variance_,
        "variance_share": pca.explained_variance_ratio_,
        "cumulative_variance_share": np.cumsum(pca.explained_variance_ratio_),
        "r2_contribution": r2,
        "cumulative_r2_in_eigen_order": np.cumsum(r2),
    })


def pcr_analysis(X: pd.DataFrame, y: pd.Series, gap: int = 0) -> dict[str, Any]:
    inner = inner_ts_cv_pcr(X, y, gap=gap)
    k = inner["best_k"]
    pipe = pcr_pipeline(k).fit(X, y)
    full = pcr_pipeline(X.shape[1]).fit(X, y)
    V = full.named_steps["pca"].components_.T
    bt = pcr_backtransform(pipe)
    yhat_pipe = pipe.predict(X)
    yhat_bt = bt["intercept_raw"] + X.to_numpy(dtype=float) @ bt["beta_raw"]
    ols = LinearRegression().fit(X, y)
    bt_full = pcr_backtransform(full)
    return {
        "n": int(len(y)),
        "inner_ts_cv": inner,
        "k": int(k),
        "VtV_minus_I_max_abs": float(np.max(np.abs(V.T @ V - np.eye(V.shape[1])))),
        "VVt_minus_I_max_abs": float(np.max(np.abs(V @ V.T - np.eye(V.shape[0])))),
        "backtransform_pred_max_abs_diff": float(np.max(np.abs(yhat_pipe - yhat_bt))),
        "full_rank_pcr_vs_ols_coef_max_abs_diff": float(np.max(np.abs(bt_full["beta_raw"] - ols.coef_))),
        "beta_std": pd.Series(bt["beta_std"], index=X.columns),
        "beta_raw": pd.Series(bt["beta_raw"], index=X.columns),
        "loadings": pd.DataFrame(V, index=X.columns, columns=[f"PC{j + 1}" for j in range(V.shape[1])]),
        "components": pc_target_contribution(X, y),
    }


# --------------------------------------------------------------------------- #
# Outer folds: what train-only tuning selects (no test metrics)
# --------------------------------------------------------------------------- #


def outer_fold_tuning(X: pd.DataFrame, y: pd.Series, gap: int) -> pd.DataFrame:
    rows = []
    for k, (tr, _te) in enumerate(outer_splitter(gap).split(X)):
        Xtr, ytr = X.iloc[tr], y.iloc[tr]
        r = ridge_analysis(Xtr, ytr, gap=gap)
        pc = inner_ts_cv_pcr(Xtr, ytr, gap=gap)
        rows.append({
            "fold": k, "n_train": int(len(tr)),
            "alpha_hkb": r["hkb"]["alpha_sklearn"], "alpha_lw": r["lw"]["alpha_sklearn"],
            "alpha_gcv": r["gcv"]["best_alpha"], "alpha_loo": r["loo"]["best_alpha"],
            "alpha_ts_cv": r["inner_ts_cv"]["best_alpha"],
            "ts_cv_pinned": r["inner_ts_cv"]["boundary"]["pinned_to_boundary"],
            "gcv_pinned": r["gcv"]["boundary"]["pinned_to_boundary"],
            "loo_pinned": r["loo"]["boundary"]["pinned_to_boundary"],
            "df_ts_cv": r["df_at_chosen"]["TS-CV"],
            "pcr_k": pc["best_k"],
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #


def run_models() -> dict[str, Any]:
    df = data_prep.load_clean()
    X, y = data_prep.design_dataset(df, "primary")
    return {
        "design": "primary",
        "n": int(len(y)),
        "alpha_grid": {"min": float(config.ALPHA_GRID[0]), "max": float(config.ALPHA_GRID[-1]), "n": int(len(config.ALPHA_GRID))},
        "gap_ablation_fold_reports": gap_ablation(X.index),
        "ols_se": se_comparison(X, y),
        "ridge_full_sample": ridge_analysis(X, y, gap=config.DEFAULT_GAP_ROWS),
        "pcr_full_sample": pcr_analysis(X, y, gap=config.DEFAULT_GAP_ROWS),
        "outer_fold_tuning": {str(g): outer_fold_tuning(X, y, g) for g in config.GAP_ABLATION_ROWS},
    }


def _to_json(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return _to_json(obj.tolist())
    if isinstance(obj, pd.Series):
        return {str(k): _to_json(v) for k, v in obj.items()}
    if isinstance(obj, pd.DataFrame):
        return _to_json(obj.reset_index().to_dict(orient="records"))
    if isinstance(obj, dict):
        return {str(k): _to_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json(v) for v in obj]
    return data_prep._jsonable(obj)


def write_models(report: dict[str, Any], path: Path = config.MODELS_JSON) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_to_json(report), indent=2, ensure_ascii=True) + "\n", encoding="ascii", newline="\n")
    return path


def _print_summary(r: dict[str, Any]) -> None:
    bar = "=" * 110
    print(bar)
    print(f"MODEL CHECKS - primary design, n={r['n']}. No test-fold metrics here (see src.evaluate).")
    print(bar)

    print("\nGAP ABLATION: sklearn TimeSeriesSplit gap counts ROWS; clock-hour separation per fold")
    for g, rep in r["gap_ablation_fold_reports"].items():
        cells = "  ".join(f"f{row.fold}:{row.clock_gap_hours:.0f}h" for row in rep.itertuples())
        print(f"  gap={g:>2} rows | n_train {rep.n_train.min()}-{rep.n_train.max()} n_test {rep.n_test.iloc[0]} | "
              f"clock sep {cells} | min {rep.clock_gap_hours.min():.0f}h | train<test all={bool(rep.train_before_test.all())}")

    o = r["ols_se"]
    print(f"\nOLS (n={o['n']}, in-sample R2={o['r2_in_sample']:.4f}, |statsmodels - sklearn| coef max = {o['max_abs_coef_diff_sm_vs_sklearn']:.2e})")
    a = o["andrews"]
    print(f"  HAC lags: Newey-West rule floor(4(n/100)^(2/9)) = {o['lags']['nw_rule']}; "
          f"Andrews AR(1) Bartlett S_T = 1.1447(alpha1*T)^(1/3) = {a['S_T']:.2f} -> maxlags {a['maxlags']} (alpha1={a['alpha1']:.3f})")
    t = o["table"]
    Ls = list(o["lags"].values())
    hdr = f"  {'term':<14}{'coef':>10}{'se_OLS':>9}{'se_HC3':>9}" + "".join(f"{'rowL'+str(L):>9}{'clkL'+str(L):>9}" for L in Ls)
    print(hdr)
    for term, row in t.iterrows():
        print(f"  {term:<14}{row['coef']:>10.5f}{row['se_ols']:>9.5f}{row['se_hc3']:>9.5f}"
              + "".join(f"{row[f'se_hac_rows_L{L}']:>9.5f}{row[f'se_hac_clock_L{L}']:>9.5f}" for L in Ls))
    print("  SE ratio HAC(clock)/OLS:")
    for term, row in t.iterrows():
        print(f"  {term:<14}" + "".join(f"  L{L}:{row[f'se_hac_clock_L{L}'] / row['se_ols']:.2f}" for L in Ls)
              + f"  | t_OLS={row['coef'] / row['se_ols']:.1f}  t_HAC(L{Ls[1]})={row['coef'] / row[f'se_hac_clock_L{Ls[1]}']:.1f}")

    rd = r["ridge_full_sample"]
    print(f"\nRIDGE (full primary sample n={rd['n']}, inner TS-CV gap={rd['inner_ts_cv']['gap_rows']} rows; "
          f"grid {r['alpha_grid']['min']:.0e}..{r['alpha_grid']['max']:.0e}, {r['alpha_grid']['n']} log-spaced)")
    h, l = rd["hkb"], rd["lw"]
    print(f"  sigma2_hat = RSS/(n-p-1) = {h['sigma2']:.6f}")
    print(f"  HKB: k_corr = {h['k_correlation_form']:.6e} -> alpha = n*k = {h['alpha_sklearn']:.6f}  "
          f"(formula applied directly in Z space: {h['alpha_formula_applied_in_Z_space']:.6f}  <- identical)")
    print(f"  LW : k_corr = {l['k_correlation_form']:.6e} -> alpha = n*k = {l['alpha_sklearn']:.6f}  "
          f"(formula applied directly in Z space: {l['alpha_formula_applied_in_Z_space_WRONG']:.6e}  <- n times too small)")
    print(f"       canonical sum d_j gamma_j^2 = {l['canonical_denominator']:.6f} vs ||Z b||^2 = {l['fitted_ss_denominator']:.6f}")
    for key in ("gcv", "loo"):
        b = rd[key]["boundary"]
        print(f"  {key.upper():<4} best alpha = {rd[key]['best_alpha']:.6g}  pinned={b['pinned_to_boundary']}  "
              f"decades from edges: {b['decades_from_lower']:.2f} / {b['decades_from_upper']:.2f}")
    b = rd["inner_ts_cv"]["boundary"]
    print(f"  TS-CV best alpha = {rd['inner_ts_cv']['best_alpha']:.6g}  pinned={b['pinned_to_boundary']}  "
          f"decades from edges: {b['decades_from_lower']:.2f} / {b['decades_from_upper']:.2f}")
    print("  df(alpha) at chosen: " + ", ".join(f"{k} {v:.4f}" for k, v in rd["df_at_chosen"].items()) + f"  (p = {rd['p']})")
    print("  Closed-form verification (max |coef diff|):")
    for row in rd["verification"].itertuples():
        print(f"    {row.estimator:<6} alpha={row.alpha:<12.6g} SVD vs normal-eq {row.max_abs_svd_vs_normal:.2e}   "
              f"SVD vs sklearn {row.max_abs_svd_vs_sklearn:.2e}   |intercept - ybar| {row.abs_intercept_vs_ybar:.2e}")

    pc = r["pcr_full_sample"]
    print(f"\nPCR (full primary sample n={pc['n']}, inner TS-CV gap={pc['inner_ts_cv']['gap_rows']} rows)")
    print("  inner CV RMSE by k: " + ", ".join(f"k{k}:{v:.4f}" for k, v in zip(pc["inner_ts_cv"]["k_grid"], pc["inner_ts_cv"]["cv_rmse"], strict=True))
          + f"  -> k = {pc['k']}")
    print(f"  max|V'V - I| = {pc['VtV_minus_I_max_abs']:.2e}   max|VV' - I| = {pc['VVt_minus_I_max_abs']:.2e}")
    print(f"  back-transform: max|pipeline pred - (b0 + X b_raw)| = {pc['backtransform_pred_max_abs_diff']:.2e};  "
          f"full-rank PCR vs OLS coef max diff = {pc['full_rank_pcr_vs_ols_coef_max_abs_diff']:.2e}")
    print("  beta_std (PCR, k=%d): " % pc["k"] + ", ".join(f"{k} {v:.4f}" for k, v in pc["beta_std"].items()))
    print(f"  {'PC':<4}{'eigval':>9}{'var%':>8}{'cum var%':>10}{'R2 contrib':>12}{'cum R2':>9}")
    for row in pc["components"].itertuples():
        print(f"  {row.component:<4}{row.eigenvalue:>9.4f}{100 * row.variance_share:>8.2f}{100 * row.cumulative_variance_share:>10.2f}"
              f"{row.r2_contribution:>12.4f}{row.cumulative_r2_in_eigen_order:>9.4f}")

    print("\nOUTER-FOLD TUNING (train-only; alpha in sklearn units)")
    for g, tab in r["outer_fold_tuning"].items():
        print(f"  gap={g} rows")
        print(f"    {'fold':<5}{'n_train':>8}{'HKB':>10}{'LW':>10}{'GCV':>10}{'LOO':>10}{'TS-CV':>10}{'pinned':>8}{'df':>7}{'PCR k':>7}")
        for row in tab.itertuples():
            pinned = row.ts_cv_pinned or row.gcv_pinned or row.loo_pinned
            print(f"    {row.fold:<5}{row.n_train:>8}{row.alpha_hkb:>10.3f}{row.alpha_lw:>10.3f}{row.alpha_gcv:>10.3g}"
                  f"{row.alpha_loo:>10.3g}{row.alpha_ts_cv:>10.3g}{str(pinned):>8}{row.df_ts_cv:>7.3f}{row.pcr_k:>7}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Model checks (no test-fold metrics).")
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args(argv)
    report = run_models()
    _print_summary(report)
    if not args.no_write:
        print(f"\nwrote: {write_models(report).relative_to(config.REPO_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
