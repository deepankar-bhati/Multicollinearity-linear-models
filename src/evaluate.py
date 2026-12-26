"""Phase 4: chronological evaluation, leakage baseline, variance audit, bootstrap.

Outer evaluation
----------------
Every model is fitted by ``fit_models_on_train`` which receives ONLY training
rows: scaler, ridge alpha (HKB, LW, GCV, LOO, inner TS-CV) and PCR k are all
estimated there. Test rows are touched only by ``predict``. Metrics: RMSE, MAE
(mg/m^3 for CO) and R^2 with the TEST mean. Every row carries n_train / n_test.

Variance audit
--------------
Three definitions, never quoted alone and always next to out-of-sample error:
1. Analytical trace of Cov(b_ridge) = s^2 (Z'Z + aI)^-1 Z'Z (Z'Z + aI)^-1 versus
   s^2 (Z'Z)^-1. Valid only for i.i.d. homoscedastic errors, which fails here
   (DW 0.50, BP/White p ~ 0). It is reported as algebra, not inference.
2. Max diagonal entry and the Marquardt VIF analog n * diag(Cov / s^2).
3. Empirical bootstrap variance (calendar-day blocks; sensitivity: 2-day
   blocks, within-stretch stationary blocks).

Bootstrap contract
------------------
* Resampled on the full primary sample (n = 7,344).
* The full-sample StandardScaler is FROZEN: every replicate is expressed on the
  same Z coordinates, so coefficient variances are comparable across replicates.
  Only the intercept/centring is re-estimated (via weighted means).
* alpha and k are held FIXED at their full-sample values. This isolates
  estimation variance of the coefficients given the penalty. The HKB and LW
  alphas are also re-estimated per replicate (closed form, cheap) as a
  comparison. Re-running inner TS-CV per replicate is not done: resampled days
  have no chronological order to cross-validate on, and it would cost ~1000x.
* Each replicate is a vector of row weights (how many times each row is drawn);
  coefficients come from weighted sufficient statistics. That is exactly the
  same as refitting on the explicitly replicated rows (tested).

Regime stress-test extension
----------------------------
Secondary designs with p = 11, 15 and 48 (squares, interactions, diurnal terms) on
the primary rows and folds. Both scalers and the polynomial expansion are refitted
inside every outer and inner training block (``RegimeTransform``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, TimeSeriesSplit
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from src import config, data_prep, diagnostics, models

MODEL_ORDER: tuple[str, ...] = ("OLS", "Ridge-HKB", "Ridge-LW", "Ridge-GCV", "Ridge-LOO", "Ridge-TSCV", "PCR-TSCV")
RIDGE_MODELS: tuple[str, ...] = ("Ridge-HKB", "Ridge-LW", "Ridge-GCV", "Ridge-LOO", "Ridge-TSCV")

# --------------------------------------------------------------------------- #
# Fitting on training rows only
# --------------------------------------------------------------------------- #


@dataclass
class FittedModel:
    """A linear model expressed on the TRAINING scaler's coordinates."""

    name: str
    mean: np.ndarray
    scale: np.ndarray
    intercept_std: float
    coef_std: np.ndarray
    alpha: float | None = None
    k: int | None = None
    df: float | None = None
    pca_components: np.ndarray | None = None
    tuning: dict[str, Any] = field(default_factory=dict)

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        Z = (np.asarray(X, dtype=float) - self.mean) / self.scale
        return self.intercept_std + Z @ self.coef_std


def fit_models_on_train(
    Xtr: pd.DataFrame, ytr: pd.Series, inner_gap: int, alphas: np.ndarray = config.ALPHA_GRID
) -> dict[str, FittedModel]:
    """Fit all models using training rows only (scaler, alpha and k included)."""
    Z, mu, sd = models.standardize(Xtr)
    yv = ytr.to_numpy(dtype=float)
    ybar = float(yv.mean())
    yc = yv - ybar
    out: dict[str, FittedModel] = {}

    b_ols, *_ = np.linalg.lstsq(Z, yc, rcond=None)
    out["OLS"] = FittedModel("OLS", mu, sd, ybar, b_ols, alpha=0.0, df=float(Z.shape[1]))

    gcv = models.gcv_curve(Z, yc, alphas)
    inner = models.inner_ts_cv_ridge(Xtr, ytr, alphas, gap=inner_gap)
    chosen = {
        "Ridge-HKB": models.hkb_alpha(Z, yc)["alpha_sklearn"],
        "Ridge-LW": models.lw_alpha(Z, yc)["alpha_sklearn"],
        "Ridge-GCV": float(alphas[int(np.argmin(gcv))]),
        "Ridge-LOO": models.loo_alpha_sklearn(Z, yv, alphas),
        "Ridge-TSCV": inner["best_alpha"],
    }
    pinned = {
        "Ridge-GCV": models.boundary_check(alphas, chosen["Ridge-GCV"])["pinned_to_boundary"],
        "Ridge-LOO": models.boundary_check(alphas, chosen["Ridge-LOO"])["pinned_to_boundary"],
        "Ridge-TSCV": inner["boundary"]["pinned_to_boundary"],
    }
    for name, a in chosen.items():
        w = models.ridge_coef_svd(Z, yc, a)
        out[name] = FittedModel(name, mu, sd, ybar, w, alpha=float(a),
                                df=float(models.effective_df(Z, np.array([a]))[0]),
                                tuning={"pinned_to_boundary": pinned.get(name, False)})

    pcr_cv = models.inner_ts_cv_pcr(Xtr, ytr, gap=inner_gap)
    k = pcr_cv["best_k"]
    pipe = models.pcr_pipeline(k).fit(Xtr, ytr)
    bt = models.pcr_backtransform(pipe)
    sc = pipe.named_steps["scaler"]
    out["PCR-TSCV"] = FittedModel("PCR-TSCV", sc.mean_.copy(), sc.scale_.copy(), bt["intercept_std"], bt["beta_std"],
                                  k=int(k), df=float(k), pca_components=pipe.named_steps["pca"].components_.copy(),
                                  tuning={"cv_rmse": pcr_cv["cv_rmse"]})
    return out


def regression_metrics(y: np.ndarray, yhat: np.ndarray) -> dict[str, float]:
    resid = y - yhat
    ss_res = float(resid @ resid)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {"rmse": float(np.sqrt(ss_res / len(y))), "mae": float(np.mean(np.abs(resid))), "r2": 1.0 - ss_res / ss_tot}


def evaluate_split(
    X: pd.DataFrame, y: pd.Series, train_idx: np.ndarray, test_idx: np.ndarray, inner_gap: int
) -> tuple[list[dict[str, Any]], dict[str, FittedModel]]:
    """Fit on train rows, score on test rows. Returns metric rows and fitted models."""
    Xtr, ytr = X.iloc[train_idx], y.iloc[train_idx]
    fitted = fit_models_on_train(Xtr, ytr, inner_gap)
    Xte, yte = X.iloc[test_idx], y.iloc[test_idx].to_numpy(dtype=float)
    rows = []
    for name in MODEL_ORDER:
        m = fitted[name]
        rows.append({"model": name, "n_train": int(len(train_idx)), "n_test": int(len(test_idx)),
                     **regression_metrics(yte, m.predict(Xte)), "alpha": m.alpha, "k": m.k, "df": m.df,
                     "pinned": bool(m.tuning.get("pinned_to_boundary", False))})
    return rows, fitted


def outer_cv(X: pd.DataFrame, y: pd.Series, splitter: Any, inner_gap: int) -> dict[str, Any]:
    """Run every model on every outer fold of ``splitter``."""
    fold_rows, coef_rows = [], []
    for k, (tr, te) in enumerate(splitter.split(X)):
        rows, fitted = evaluate_split(X, y, tr, te, inner_gap)
        for r in rows:
            fold_rows.append({"fold": k, **r})
        for name, m in fitted.items():
            for feat, c in zip(X.columns, m.coef_std, strict=True):
                coef_rows.append({"fold": k, "model": name, "feature": feat, "coef_std": float(c)})
    per_fold = pd.DataFrame(fold_rows)
    return {"per_fold": per_fold, "summary": summarize(per_fold), "coefs": pd.DataFrame(coef_rows)}


def summarize(per_fold: pd.DataFrame) -> pd.DataFrame:
    """Mean and SD (ddof = 1) across folds, with fold count and n."""
    g = per_fold.groupby("model", sort=False)
    out = pd.DataFrame({
        "n_folds": g.size(),
        "n_train_min": g["n_train"].min(),
        "n_train_max": g["n_train"].max(),
        "n_test_total": g["n_test"].sum(),
        **{f"{m}_mean": g[m].mean() for m in ("rmse", "mae", "r2")},
        **{f"{m}_std": g[m].std(ddof=1) for m in ("rmse", "mae", "r2")},
        "alpha_median": g["alpha"].median(),
        "k_values": g["k"].agg(lambda s: ",".join(str(int(v)) for v in s.dropna())),
    })
    order = [m for m in MODEL_ORDER if m in out.index] + [m for m in out.index if m not in MODEL_ORDER]
    return out.reindex(order).reset_index()


def paired_comparison(per_fold: pd.DataFrame, a: str, b: str, metric: str = "r2") -> dict[str, Any]:
    """Is the fold-wise difference a - b larger than fold-to-fold dispersion?

    Paired t over K folds (K - 1 df; low power for K = 5). Also reports each
    model's own fold-to-fold SD so |mean difference| can be compared with it.
    """
    pa = per_fold[per_fold.model == a].set_index("fold")[metric]
    pb = per_fold[per_fold.model == b].set_index("fold")[metric]
    d = (pa - pb).to_numpy()
    K = len(d)
    sd = float(d.std(ddof=1))
    se = sd / np.sqrt(K)
    t = float(d.mean() / se) if se > 0 else float("inf") if d.mean() != 0 else 0.0
    p = float(2 * stats.t.sf(abs(t), df=K - 1)) if np.isfinite(t) else 0.0
    return {
        "a": a, "b": b, "metric": metric, "n_folds": K,
        "mean_diff": float(d.mean()), "sd_diff": sd, "se_diff": float(se), "t": t, "p_two_sided": p,
        "fold_sd_a": float(pa.std(ddof=1)), "fold_sd_b": float(pb.std(ddof=1)),
        "abs_mean_diff_exceeds_fold_sd": bool(abs(d.mean()) > max(pa.std(ddof=1), pb.std(ddof=1))),
        "diffs": d.tolist(),
    }


def leaky_kfold() -> KFold:
    """Random shuffled K-fold: LEAKY BASELINE ONLY (neighbouring hours land in train and test)."""
    return KFold(n_splits=config.LEAKY_KFOLD_SPLITS, shuffle=True, random_state=config.SEED)


# --------------------------------------------------------------------------- #
# Analytical variance (algebra under i.i.d. errors)
# --------------------------------------------------------------------------- #


def analytical_variance(Z: np.ndarray, sigma2: float, alphas: Sequence[float]) -> pd.DataFrame:
    """Ridge vs OLS coefficient covariance under i.i.d. homoscedastic errors.

    Cov_a = s^2 (Z'Z + aI)^-1 Z'Z (Z'Z + aI)^-1. In the eigenbasis of Z'Z
    (eigenvalues e_j = d_j^2): trace = s^2 sum e_j / (e_j + a)^2; OLS: s^2 sum 1/e_j.
    Marquardt VIF analog = n * diag(Cov_a) / s^2 (equals VIF at a = 0).
    """
    n, p = Z.shape
    G = Z.T @ Z
    e = np.linalg.eigvalsh(G)
    cov0 = sigma2 * np.linalg.inv(G)
    rows = []
    for a in alphas:
        A = np.linalg.inv(G + a * np.eye(p))
        cov = sigma2 * A @ G @ A
        tr = float(sigma2 * np.sum(e / (e + a) ** 2))
        rows.append({
            "alpha": float(a), "df": float(np.sum(e / (e + a))),
            "trace": tr, "trace_ols": float(np.trace(cov0)),
            "trace_reduction_pct": 100.0 * (1.0 - tr / float(np.trace(cov0))),
            "max_diag": float(np.max(np.diag(cov))), "max_diag_ols": float(np.max(np.diag(cov0))),
            "max_diag_reduction_pct": 100.0 * (1.0 - np.max(np.diag(cov)) / np.max(np.diag(cov0))),
            "log_det_ratio": float(np.linalg.slogdet(cov)[1] - np.linalg.slogdet(cov0)[1]),
            "vif_analog_mean": float(np.mean(n * np.diag(cov) / sigma2)),
            "vif_analog_max": float(np.max(n * np.diag(cov) / sigma2)),
        })
    return pd.DataFrame(rows)


def alpha_for_trace_reduction(Z: np.ndarray, target: float) -> float:
    """alpha at which the analytical trace reduction equals ``target`` (fraction)."""
    e = np.linalg.eigvalsh(Z.T @ Z)
    ols = np.sum(1.0 / e)

    def f(a: float) -> float:
        return 1.0 - np.sum(e / (e + a) ** 2) / ols - target

    return float(brentq(f, 1e-10, 1e12))


# --------------------------------------------------------------------------- #
# Bootstrap resampling schemes (row weights)
# --------------------------------------------------------------------------- #


def stretch_ids(index: pd.DatetimeIndex) -> np.ndarray:
    """Contiguous-stretch id per row: a new stretch starts when the step is not exactly 1 h.

    Compared as Timedeltas, never as raw integers: pandas 3 stores this index at
    microsecond resolution, so ``asi8`` steps are 3.6e9, not the 3.6e12 of
    ``Timedelta(hours=1).value`` (nanoseconds).
    """
    step = np.asarray((index[1:] - index[:-1]) != pd.Timedelta(hours=1))
    return np.concatenate([[0], np.cumsum(step)])


def calendar_block_weights(index: pd.DatetimeIndex, B: int, rng: np.random.Generator, days_per_block: int = 1) -> tuple[np.ndarray, dict[str, Any]]:
    """Resample whole calendar blocks (1 or 2 days) with replacement, keeping every row of a drawn block.

    The number of blocks drawn equals the number of blocks in the sample, so
    n* (rows per replicate) varies with the size of the drawn days.
    """
    day = (index.normalize() - index.normalize()[0]).days.to_numpy()
    block = day // days_per_block
    uniq, block_of_row = np.unique(block, return_inverse=True)
    nb = len(uniq)
    rows_per_block = np.bincount(block_of_row, minlength=nb)
    draws = rng.integers(0, nb, size=(B, nb))
    counts = np.stack([np.bincount(d, minlength=nb) for d in draws])  # (B, nb)
    W = counts[:, block_of_row].astype(float)  # (B, n)
    nstar = W.sum(axis=1)
    return W, {
        "scheme": f"calendar_{days_per_block}day",
        "n_blocks": int(nb),
        "rows_per_block_min": int(rows_per_block.min()),
        "rows_per_block_mean": float(rows_per_block.mean()),
        "rows_per_block_max": int(rows_per_block.max()),
        "n_blocks_lt_12_rows": int((rows_per_block < 12).sum()),
        "nstar_min": int(nstar.min()), "nstar_mean": float(nstar.mean()),
        "nstar_std": float(nstar.std(ddof=1)), "nstar_max": int(nstar.max()),
        "B": int(B),
    }


def stationary_within_stretch_indices(
    sid: np.ndarray, mean_block: float, n_out: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, int]:
    """One replicate of a stationary bootstrap whose blocks never cross a gap.

    Block start: uniform row. Nominal length ~ Geometric(1 / mean_block). The
    block stops early at the end of its stretch (no wrap, no splice). Repeat
    until n_out rows; the last block is trimmed to fit. Returns (row indices,
    realised block lengths, number of blocks truncated by a stretch end).
    """
    n = len(sid)
    stretch_end = np.empty(n, dtype=np.int64)  # last row index of each row's stretch
    ends = np.flatnonzero(np.diff(sid) != 0)
    last = np.concatenate([ends, [n - 1]])
    starts = np.concatenate([[0], ends + 1])
    for s, e in zip(starts, last, strict=True):
        stretch_end[s : e + 1] = e
    out, lengths = [], []
    total, truncated = 0, 0
    while total < n_out:
        s = int(rng.integers(0, n))
        nominal = int(rng.geometric(1.0 / mean_block))
        L = min(nominal, stretch_end[s] - s + 1, n_out - total)
        if L < nominal and stretch_end[s] - s + 1 < nominal:
            truncated += 1
        out.append(np.arange(s, s + L))
        lengths.append(L)
        total += L
    return np.concatenate(out), np.asarray(lengths), truncated


def stationary_block_weights(index: pd.DatetimeIndex, mean_block: float, B: int, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, Any]]:
    sid = stretch_ids(index)
    n = len(index)
    W = np.zeros((B, n))
    all_lengths, n_trunc, n_blocks = [], 0, 0
    for b in range(B):
        idx, lengths, tr = stationary_within_stretch_indices(sid, mean_block, n, rng)
        W[b] = np.bincount(idx, minlength=n)
        all_lengths.append(lengths)
        n_trunc += tr
        n_blocks += len(lengths)
    L = np.concatenate(all_lengths)
    return W, {
        "scheme": f"stationary_within_stretch_nominal_{int(mean_block)}h",
        "nominal_mean_block_hours": float(mean_block),
        "realized_mean_block_hours": float(L.mean()),
        "realized_median_block_hours": float(np.median(L)),
        "share_blocks_truncated_by_stretch_end": float(n_trunc / n_blocks),
        "nstar_min": int(W.sum(1).min()), "nstar_max": int(W.sum(1).max()),
        "B": int(B),
    }


# --------------------------------------------------------------------------- #
# Bootstrap coefficient distributions (frozen scaler, weighted statistics)
# --------------------------------------------------------------------------- #


def weighted_moments(Z: np.ndarray, y: np.ndarray, W: np.ndarray) -> dict[str, np.ndarray]:
    """Per replicate: n*, centred Z'WZ, Z'Wy and y'Wy (centring at the weighted means)."""
    B, p = W.shape[0], Z.shape[1]
    nstar = W.sum(axis=1)
    zbar = (W @ Z) / nstar[:, None]
    ybar = (W @ y) / nstar
    Szz = np.empty((B, p, p))
    Szy = np.empty((B, p))
    Syy = np.empty(B)
    for b in range(B):
        w = W[b]
        Szz[b] = Z.T @ (Z * w[:, None]) - nstar[b] * np.outer(zbar[b], zbar[b])
        Szy[b] = Z.T @ (w * y) - nstar[b] * zbar[b] * ybar[b]
        Syy[b] = float(w @ (y * y)) - nstar[b] * ybar[b] ** 2
    return {"nstar": nstar, "Szz": Szz, "Szy": Szy, "Syy": Syy}


def coefs_from_moments(mom: dict[str, np.ndarray], alpha: float | None = None, k: int | None = None) -> np.ndarray:
    """Coefficients per replicate: OLS (alpha=None, k=None), ridge (alpha) or PCR (k)."""
    Szz, Szy = mom["Szz"], mom["Szy"]
    B, p, _ = Szz.shape
    out = np.empty((B, p))
    for b in range(B):
        if k is not None:
            evals, V = np.linalg.eigh(Szz[b])
            Vk = V[:, np.argsort(evals)[::-1][:k]]
            out[b] = Vk @ np.linalg.solve(Vk.T @ Szz[b] @ Vk, Vk.T @ Szy[b])
        else:
            out[b] = np.linalg.solve(Szz[b] + (alpha or 0.0) * np.eye(p), Szy[b])
    return out


def reestimated_alpha_coefs(mom: dict[str, np.ndarray], which: str) -> tuple[np.ndarray, np.ndarray]:
    """HKB / LW alpha recomputed inside each replicate, then ridge coefficients."""
    Szz, Szy, Syy, nstar = mom["Szz"], mom["Szy"], mom["Syy"], mom["nstar"]
    B, p, _ = Szz.shape
    coefs, alphas = np.empty((B, p)), np.empty(B)
    for b in range(B):
        beta = np.linalg.solve(Szz[b], Szy[b])
        s2 = (Syy[b] - Szy[b] @ beta) / (nstar[b] - p - 1)
        a = p * s2 / (beta @ beta) if which == "HKB" else nstar[b] * p * s2 / (beta @ Szz[b] @ beta)
        alphas[b] = a
        coefs[b] = np.linalg.solve(Szz[b] + a * np.eye(p), Szy[b])
    return coefs, alphas


def coef_distribution_summary(C: np.ndarray, full: np.ndarray, features: Sequence[str], ref_trace: float | None) -> dict[str, Any]:
    var = C.var(axis=0, ddof=1)
    tr = float(var.sum())
    lo, hi = np.percentile(C, [2.5, 97.5], axis=0)
    flips = np.mean(np.sign(C) != np.sign(full)[None, :], axis=0)
    return {
        "trace_var": tr,
        "trace_reduction_vs_ols_pct": None if ref_trace is None else 100.0 * (1.0 - tr / ref_trace),
        "max_var": float(var.max()),
        "per_feature": pd.DataFrame({"feature": list(features), "full_sample_coef": full, "boot_mean": C.mean(axis=0),
                                     "boot_sd": np.sqrt(var), "ci95_lo": lo, "ci95_hi": hi, "sign_flip_rate": flips}),
    }


def bootstrap_models(
    Z: np.ndarray, y: np.ndarray, W: np.ndarray, full_fits: dict[str, FittedModel], features: Sequence[str]
) -> dict[str, Any]:
    """Coefficient distributions for every model under one resampling scheme."""
    mom = weighted_moments(Z, y, W)
    dists: dict[str, np.ndarray] = {"OLS": coefs_from_moments(mom)}
    for name in RIDGE_MODELS:
        dists[name] = coefs_from_moments(mom, alpha=full_fits[name].alpha)
    dists["PCR-TSCV"] = coefs_from_moments(mom, k=full_fits["PCR-TSCV"].k)
    re_alphas = {}
    for which in ("HKB", "LW"):
        c, a = reestimated_alpha_coefs(mom, which)
        dists[f"Ridge-{which} (alpha re-estimated)"] = c
        re_alphas[which] = {"mean": float(a.mean()), "sd": float(a.std(ddof=1)),
                            "p2_5": float(np.percentile(a, 2.5)), "p97_5": float(np.percentile(a, 97.5))}
    ols_trace = float(dists["OLS"].var(axis=0, ddof=1).sum())
    summaries = {}
    for name, C in dists.items():
        base = name.split(" (")[0]
        summaries[name] = coef_distribution_summary(C, full_fits[base].coef_std, features, ols_trace)
    return {"summaries": summaries, "reestimated_alpha_distribution": re_alphas, "moments": mom}


def bootstrap_alpha_curve(mom: dict[str, np.ndarray], alphas: np.ndarray) -> pd.DataFrame:
    """Empirical trace(Var) reduction vs OLS along an alpha grid (same replicates)."""
    ols = coefs_from_moments(mom).var(axis=0, ddof=1).sum()
    rows = []
    for a in alphas:
        tr = coefs_from_moments(mom, alpha=float(a)).var(axis=0, ddof=1).sum()
        rows.append({"alpha": float(a), "boot_trace": float(tr), "boot_trace_reduction_pct": 100.0 * (1 - tr / ols)})
    return pd.DataFrame(rows)


def outer_cv_rmse_along_alpha(X: pd.DataFrame, y: pd.Series, alphas: np.ndarray, gap: int) -> pd.DataFrame:
    """Out-of-sample RMSE / R^2 at FIXED alphas on the outer folds.

    For the trade-off figure ONLY: alpha is not chosen from these numbers.
    """
    res = []
    for tr, te in models.outer_splitter(gap).split(X):
        Z, mu, sd = models.standardize(X.iloc[tr])
        ytr = y.iloc[tr].to_numpy(dtype=float)
        P = models.ridge_path(Z, ytr - ytr.mean(), alphas)
        Zte = (X.iloc[te].to_numpy(dtype=float) - mu) / sd
        yte = y.iloc[te].to_numpy(dtype=float)
        pred = ytr.mean() + Zte @ P.T
        mse = np.mean((yte[:, None] - pred) ** 2, axis=0)
        r2 = 1 - mse * len(yte) / np.sum((yte - yte.mean()) ** 2)
        res.append((np.sqrt(mse), r2))
    rmse = np.mean([r[0] for r in res], axis=0)
    r2 = np.mean([r[1] for r in res], axis=0)
    return pd.DataFrame({"alpha": alphas, "outer_cv_rmse_mean": rmse, "outer_cv_r2_mean": r2})


# --------------------------------------------------------------------------- #
# Sign stability across outer folds
# --------------------------------------------------------------------------- #


def fold_sign_flips(coefs: pd.DataFrame, full_fits: dict[str, FittedModel], features: Sequence[str]) -> pd.DataFrame:
    rows = []
    for name in MODEL_ORDER:
        full = dict(zip(features, full_fits[name].coef_std, strict=True))
        sub = coefs[coefs.model == name]
        for feat in features:
            c = sub[sub.feature == feat]["coef_std"].to_numpy()
            rows.append({"model": name, "feature": feat, "full_sample_coef": full[feat],
                         "n_folds": int(len(c)), "fold_sign_flip_rate": float(np.mean(np.sign(c) != np.sign(full[feat])))})
    return pd.DataFrame(rows)



# --------------------------------------------------------------------------- #
# Supplementary analyses (interpretation of the secondary results)
# --------------------------------------------------------------------------- #


def c6h6_basis_comparison(df: pd.DataFrame, gap: int = config.DEFAULT_GAP_ROWS) -> dict[str, Any]:
    """Is C6H6(GT) new signal, or a nonlinear basis function of PT08.S2?

    Same 7,344 primary rows and identical outer folds for: primary, + C6H6(GT),
    + S2^2, + log(S2). Also the in-sample R^2 of C6H6 on (S2, S2^2) on those rows.
    """
    X, y = data_prep.design_dataset(df, "primary")
    c6 = data_prep.design_dataset(df, "redundancy_c6h6")[0]["C6H6(GT)"]
    s2 = X["PT08.S2(NMHC)"]
    if not c6.index.equals(X.index):
        raise ValueError("C6H6 design rows differ from primary rows")
    variants = {
        "primary": X,
        "+C6H6(GT)": X.assign(**{"C6H6(GT)": c6}),
        "+S2^2": X.assign(S2_squared=s2**2),
        "+log(S2)": X.assign(log_S2=np.log(s2)),
    }
    rows = []
    for name, Xv in variants.items():
        s = outer_cv(Xv, y, models.outer_splitter(gap), inner_gap=gap)["summary"].set_index("model")
        for m in ("OLS", "Ridge-TSCV", "PCR-TSCV"):
            rows.append({"design": name, "model": m, "n": int(len(y)), "p": int(Xv.shape[1]),
                         "r2_mean": float(s.loc[m, "r2_mean"]), "r2_std": float(s.loc[m, "r2_std"]),
                         "rmse_mean": float(s.loc[m, "rmse_mean"]), "rmse_std": float(s.loc[m, "rmse_std"])})
    B = np.column_stack([s2, s2**2])
    return {
        "gap_rows": int(gap),
        "n": int(len(y)),
        "table": pd.DataFrame(rows),
        "c6h6_on_s2_and_s2sq_r2_in_sample": float(1 - np.sum((c6 - LinearRegression().fit(B, c6).predict(B)) ** 2)
                                                 / np.sum((c6 - c6.mean()) ** 2)),
    }


def nox_fold_stats(df: pd.DataFrame, gap: int = config.DEFAULT_GAP_ROWS) -> dict[str, Any]:
    """Per outer fold of the NOx(GT)-target design: periods, target level/spread, OLS fit."""
    X, y = data_prep.design_dataset(df, "secondary_nox_target")
    rows = []
    for k, (tr, te) in enumerate(models.outer_splitter(gap).split(X)):
        pred = LinearRegression().fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te])
        yte = y.iloc[te].to_numpy(dtype=float)
        rows.append({
            "fold": k, "n_train": int(len(tr)), "n_test": int(len(te)),
            "train_start": X.index[tr[0]], "train_end": X.index[tr[-1]],
            "test_start": X.index[te[0]], "test_end": X.index[te[-1]],
            "train_mean": float(y.iloc[tr].mean()), "train_sd": float(y.iloc[tr].std(ddof=1)),
            "test_mean": float(yte.mean()), "test_sd": float(yte.std(ddof=1)),
            "ols_pred_mean": float(pred.mean()), **{f"ols_{m}": v for m, v in regression_metrics(yte, pred).items()},
        })
    full = LinearRegression().fit(X, y)
    return {"gap_rows": int(gap), "n": int(len(y)), "units": "ppb",
            "ols_in_sample_r2": float(full.score(X, y)), "folds": pd.DataFrame(rows)}


def pcr_fold_breakdown(X: pd.DataFrame, y: pd.Series, gap: int = config.DEFAULT_GAP_ROWS) -> list[dict[str, Any]]:
    """For every outer fold where inner CV chose k < p: what dropping components cost.

    Reports inner-CV RMSE by k, test metrics for k = chosen..p, the training-fold
    PC table (variance share, R^2 contribution) and corr^2 between each
    training-PC score and the TEST target (Jolliffe's warning, out of sample).
    """
    p = X.shape[1]
    out = []
    for k, (tr, te) in enumerate(models.outer_splitter(gap).split(X)):
        Xtr, ytr = X.iloc[tr], y.iloc[tr]
        cv = models.inner_ts_cv_pcr(Xtr, ytr, gap=gap)
        if cv["best_k"] == p:
            continue
        yte = y.iloc[te].to_numpy(dtype=float)
        test = []
        for kk in range(cv["best_k"], p + 1):
            pred = models.pcr_pipeline(kk).fit(Xtr, ytr).predict(X.iloc[te])
            test.append({"k": kk, **regression_metrics(yte, pred)})
        full = models.pcr_pipeline(p).fit(Xtr, ytr)
        T = full.named_steps["pca"].transform(full.named_steps["scaler"].transform(X.iloc[te]))
        comp = models.pc_target_contribution(Xtr, ytr)
        comp["test_corr2_with_target"] = [float(np.corrcoef(T[:, j], yte)[0, 1] ** 2) for j in range(p)]
        out.append({"fold": k, "n_train": int(len(tr)), "n_test": int(len(te)), "chosen_k": int(cv["best_k"]),
                    "inner_cv_rmse_by_k": dict(zip([str(v) for v in cv["k_grid"]], cv["cv_rmse"].tolist(), strict=True)),
                    "test_metrics_by_k": pd.DataFrame(test), "training_pc_table": comp})
    return out


# --------------------------------------------------------------------------- #
# Regime stress-test extension: nonlinear / higher-dimensional designs
# --------------------------------------------------------------------------- #


def _short(name: str) -> str:
    return name.replace("PT08.", "").split("(")[0]


class RegimeTransform:
    """Raw 8 columns -> regime design matrix. ``fit`` must only ever see training rows.

    1. StandardScaler on the 8 raw columns.
    2. Add squares of standardised columns, or their full degree-2 expansion
       (``PolynomialFeatures``), plus sin/cos of the hour of day. The harmonics are a
       fixed function of the timestamp and learn nothing from the data.
    3. A second StandardScaler on every column, so one ridge alpha penalises all alike.

    With no added terms, step 3 is the identity and the design is the primary one.
    """

    def __init__(self, squares: Sequence[str] = (), poly2: bool = False, harmonics: int = 0) -> None:
        self.squares, self.poly2, self.harmonics = tuple(squares), bool(poly2), int(harmonics)

    @classmethod
    def from_regime(cls, name: str) -> RegimeTransform:
        spec = config.EXTENSION_REGIMES[name]
        return cls(spec["squares"], spec["poly2"], spec["harmonics"])  # type: ignore[arg-type]

    def _expand(self, X: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
        Z1 = self.scaler1_.transform(X.to_numpy(dtype=float))
        names = [_short(c) for c in X.columns]
        if self.poly2:
            blocks = [self.poly_.transform(Z1)]
            names = [n.replace(" ", "*") for n in self.poly_.get_feature_names_out(names)]
        else:
            blocks = [Z1]
            for c in self.squares:
                blocks.append(Z1[:, [X.columns.get_loc(c)]] ** 2)
                names.append(f"{_short(c)}^2")
        hour = X.index.hour.to_numpy(dtype=float)
        for h in range(1, self.harmonics + 1):
            w = 2 * np.pi * h * hour / 24.0
            blocks.append(np.column_stack([np.sin(w), np.cos(w)]))
            names += [f"sin{24 // h}h", f"cos{24 // h}h"]
        return np.hstack(blocks), names

    def fit(self, X: pd.DataFrame) -> RegimeTransform:
        A = X.to_numpy(dtype=float)
        self.scaler1_ = StandardScaler().fit(A)
        if self.poly2:
            self.poly_ = PolynomialFeatures(degree=2, include_bias=False).fit(self.scaler1_.transform(A))
        E, self.names_ = self._expand(X)
        self.scaler2_ = StandardScaler().fit(E)
        return self

    def unscaled(self, X: pd.DataFrame) -> pd.DataFrame:
        """Raw 8 columns plus the added terms before step 3 (for Belsley unit-length indices)."""
        E, names = self._expand(X)
        E[:, : X.shape[1]] = X.to_numpy(dtype=float)
        return pd.DataFrame(E, index=X.index, columns=names)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.scaler2_.transform(self._expand(X)[0])


def inner_ts_cv_regime(
    X: pd.DataFrame, y: pd.Series, make: Any, alphas: np.ndarray = config.ALPHA_GRID,
    gap: int = config.DEFAULT_GAP_ROWS, n_splits: int = config.INNER_N_SPLITS,
) -> dict[str, Any]:
    """Inner expanding-window CV for ridge alpha and PCR k on TRAINING data only.

    ``make()`` returns an unfitted RegimeTransform; it is refitted on every inner-train
    block. One SVD per block gives the whole alpha path and every k at once.
    """
    b = y.to_numpy(dtype=float)
    mse_a, mse_k = [], []
    for tr, va in TimeSeriesSplit(n_splits=n_splits, gap=gap).split(X):
        t = make().fit(X.iloc[tr])
        if len(tr) <= len(t.names_):
            raise ValueError(f"inner training block has {len(tr)} rows for {len(t.names_)} columns")
        ybar = b[tr].mean()
        U, d, Vt = np.linalg.svd(t.transform(X.iloc[tr]), full_matrices=False)
        uty = U.T @ (b[tr] - ybar)
        scores = t.transform(X.iloc[va]) @ Vt.T
        ridge = ybar + scores @ (d[:, None] / (d[:, None] ** 2 + alphas[None, :]) * uty[:, None])
        pcr = ybar + np.cumsum(scores * (uty / d), axis=1)
        mse_a.append(np.mean((b[va][:, None] - ridge) ** 2, axis=0))
        mse_k.append(np.mean((b[va][:, None] - pcr) ** 2, axis=0))
    rmse_a, rmse_k = np.sqrt(np.mean(mse_a, axis=0)), np.sqrt(np.mean(mse_k, axis=0))
    best = float(alphas[int(np.argmin(rmse_a))])
    return {"best_alpha": best, "best_k": int(np.argmin(rmse_k)) + 1, "cv_rmse_alpha": rmse_a, "cv_rmse_k": rmse_k,
            "pinned_to_boundary": models.boundary_check(alphas, best)["pinned_to_boundary"]}


@dataclass
class FittedRegime:
    """OLS, ridge and PCR on one regime, all fitted on the same training rows."""

    transform: RegimeTransform
    intercept: float
    coefs: dict[str, np.ndarray]
    alpha: float
    k: int
    pinned: bool

    def predict(self, X: pd.DataFrame, model: str) -> np.ndarray:
        return self.intercept + self.transform.transform(X) @ self.coefs[model]


def fit_regime_on_train(Xtr: pd.DataFrame, ytr: pd.Series, make: Any, inner_gap: int) -> FittedRegime:
    """Fit both scalers, the expansion, alpha, k and all coefficients on training rows only."""
    t = make().fit(Xtr)
    Z = t.transform(Xtr)
    yv = ytr.to_numpy(dtype=float)
    yc = yv - yv.mean()
    cv = inner_ts_cv_regime(Xtr, ytr, make, gap=inner_gap)
    U, d, Vt = np.linalg.svd(Z, full_matrices=False)
    k = cv["best_k"]
    coefs = {"OLS": Vt.T @ (U.T @ yc / d), "Ridge-TSCV": models.ridge_coef_svd(Z, yc, cv["best_alpha"]),
             "PCR-TSCV": Vt[:k].T @ (U[:, :k].T @ yc / d[:k])}
    return FittedRegime(t, float(yv.mean()), coefs, cv["best_alpha"], k, cv["pinned_to_boundary"])


def regime_outer_cv(X: pd.DataFrame, y: pd.Series, make: Any, gap: int = config.DEFAULT_GAP_ROWS) -> tuple[pd.DataFrame, list[FittedRegime]]:
    """Per-fold metrics of OLS, Ridge-TSCV and PCR-TSCV on the primary outer folds."""
    rows, fits = [], []
    for f, (tr, te) in enumerate(models.outer_splitter(gap).split(X)):
        fit = fit_regime_on_train(X.iloc[tr], y.iloc[tr], make, gap)
        yte = y.iloc[te].to_numpy(dtype=float)
        for m in config.EXTENSION_MODELS:
            rows.append({"fold": f, "model": m, "n_train": int(len(tr)), "n_test": int(len(te)),
                         **regression_metrics(yte, fit.predict(X.iloc[te], m)),
                         "alpha": {"OLS": 0.0, "Ridge-TSCV": fit.alpha}.get(m), "k": fit.k if m == "PCR-TSCV" else None,
                         "pinned": bool(fit.pinned and m == "Ridge-TSCV")})
        fits.append(fit)
    return pd.DataFrame(rows), fits


def _regime_summary(per_fold: pd.DataFrame) -> pd.DataFrame:
    s = summarize(per_fold)
    g = per_fold.groupby("model", sort=False)
    for m in ("r2", "rmse", "mae"):
        s[f"{m}_median"] = g[m].median().reindex(s["model"]).to_numpy()
    s["alpha_values"] = [",".join(f"{a:.4g}" for a in per_fold[per_fold.model == m]["alpha"]) if m == "Ridge-TSCV" else "" for m in s["model"]]
    return s


def quadratic_ablation(X: pd.DataFrame, y: pd.Series, gap: int = config.DEFAULT_GAP_ROWS) -> pd.DataFrame:
    """OLS with one squared predictor at a time + sin/cos(24h), on the primary outer folds.

    The "none" row (harmonic only) is the reference: it separates the effect of each
    square from the effect of the diurnal term. Descriptive; no regime is chosen from it.
    """
    yv = y.to_numpy(dtype=float)
    rows = []
    for f in (None, *X.columns):
        r2, rmse, mae = [], [], []
        for tr, te in models.outer_splitter(gap).split(X):
            t = RegimeTransform(squares=() if f is None else (f,), harmonics=1).fit(X.iloc[tr])
            ybar = yv[tr].mean()
            w, *_ = np.linalg.lstsq(t.transform(X.iloc[tr]), yv[tr] - ybar, rcond=None)
            s = regression_metrics(yv[te], ybar + t.transform(X.iloc[te]) @ w)
            r2.append(s["r2"])
            rmse.append(s["rmse"])
            mae.append(s["mae"])
        rows.append({"squared_feature": "none" if f is None else f, "p": len(t.names_), "r2_mean": float(np.mean(r2)),
                     "r2_std": float(np.std(r2, ddof=1)), "r2_median": float(np.median(r2)), "r2_folds": r2,
                     "rmse_mean": float(np.mean(rmse)), "mae_mean": float(np.mean(mae))})
    out = pd.DataFrame(rows)
    out["delta_r2_vs_harmonic_only"] = out["r2_mean"] - out.loc[0, "r2_mean"]
    out["n_folds_improved"] = [int(np.sum(np.array(r) > np.array(out.loc[0, "r2_folds"]))) for r in out["r2_folds"]]
    return out


def fold0_extrapolation(X: pd.DataFrame, y: pd.Series, per_fold: pd.DataFrame, fit0: FittedRegime, gap: int = config.DEFAULT_GAP_ROWS) -> dict[str, Any]:
    """Where does the p = 48 ridge advantage come from? Fold 0 against the other folds.

    |Z| is in TRAINING standard deviations, so large values are extrapolation. Rows are
    also split at ``EXTREME_Z`` to show how much of the OLS excess error they carry.
    """
    tr, te = next(iter(models.outer_splitter(gap).split(X)))
    Xte, yte = X.iloc[te], y.iloc[te].to_numpy(dtype=float)
    A = np.abs(fit0.transform.transform(Xte))
    top = np.argsort(A.max(axis=0))[::-1][:5]
    extreme = A.max(axis=1) > config.EXTREME_Z
    excess = (yte - fit0.predict(Xte, "OLS")) ** 2 - (yte - fit0.predict(Xte, "Ridge-TSCV")) ** 2
    r2 = per_fold.pivot(index="fold", columns="model", values="r2")
    delta = (r2["Ridge-TSCV"] - r2["OLS"]).to_numpy()
    return {
        "fold": 0, "n_train": int(len(tr)), "n_test": int(len(te)),
        "train_start": X.index[tr[0]], "train_end": X.index[tr[-1]], "test_start": Xte.index[0], "test_end": Xte.index[-1],
        "alpha": fit0.alpha,
        "beta_norm_ols": float(np.linalg.norm(fit0.coefs["OLS"])), "beta_norm_ridge": float(np.linalg.norm(fit0.coefs["Ridge-TSCV"])),
        "extreme_z_threshold": config.EXTREME_Z,
        "n_test_rows_extreme": int(extreme.sum()),
        "share_test_rows_extreme": float(extreme.mean()),
        "share_ols_excess_sse_from_extreme_rows": float(excess[extreme].sum() / excess.sum()),
        "top5_max_abs_z": pd.DataFrame({"feature": [fit0.transform.names_[j] for j in top], "max_abs_z": A.max(axis=0)[top],
                                        "n_rows_extreme": [int((A[:, j] > config.EXTREME_Z).sum()) for j in top]}),
        "ridge_minus_ols_r2_by_fold": delta,
        "delta_fold0": float(delta[0]), "delta_folds1to4_mean": float(delta[1:].mean()), "delta_mean": float(delta.mean()),
        "share_of_total_gain_from_fold0": float(delta[0] / delta.sum()),
    }


def regime_extension(X: pd.DataFrame, y: pd.Series, primary_per_fold: pd.DataFrame, B: int = config.BOOTSTRAP_B) -> dict[str, Any]:
    """All regimes on the primary rows and folds. The p = 8 fold metrics are the primary ones, reused.

    Variance reductions are evaluated in every regime, p = 8 included, at that regime's
    MEDIAN outer-fold alpha. (The primary variance table uses full-sample alphas.) The
    bootstrap follows the primary contract: full-sample transform frozen, alpha fixed,
    calendar-day blocks, the same draws for every regime. It is descriptive full-sample
    uncertainty, not variance across training windows.
    """
    yv = y.to_numpy(dtype=float)
    W, info = calendar_block_weights(X.index, B, config.get_rng(), 1)
    regimes: dict[str, Any] = {}
    fold0 = None
    for name, spec in config.EXTENSION_REGIMES.items():
        def make(name: str = name) -> RegimeTransform:
            return RegimeTransform.from_regime(name)

        if name == config.EXTENSION_BASELINE:
            per_fold = primary_per_fold[primary_per_fold.model.isin(config.EXTENSION_MODELS)].drop(columns="df").reset_index(drop=True)
        else:
            per_fold, fits = regime_outer_cv(X, y, make)
            if spec["poly2"]:
                fold0 = fold0_extrapolation(X, y, per_fold, fits[0])
        t = make().fit(X)
        Z = pd.DataFrame(t.transform(X), index=X.index, columns=t.names_)
        if Z.shape[1] != spec["p"]:
            raise ValueError(f"{name}: expected p = {spec['p']}, built {Z.shape[1]}")
        alpha = float(per_fold[per_fold.model == "Ridge-TSCV"]["alpha"].median())
        _, s2 = models.ols_sigma2(Z.to_numpy(), yv - yv.mean())
        an = analytical_variance(Z.to_numpy(), s2, [alpha]).iloc[0]
        mom = weighted_moments(Z.to_numpy(), yv, W)
        tr_ols = float(coefs_from_moments(mom).var(axis=0, ddof=1).sum())
        tr_ridge = float(coefs_from_moments(mom, alpha=alpha).var(axis=0, ddof=1).sum())
        vif = diagnostics.vif_table(Z)["vif"]
        regimes[name] = {
            "label": spec["label"], "p": int(Z.shape[1]), "n": int(len(y)), "features": t.names_,
            "summary": _regime_summary(per_fold), "per_fold": per_fold,
            "ridge_minus_ols": paired_comparison(per_fold, "Ridge-TSCV", "OLS"),
            "ridge_minus_ols_median_r2": float(per_fold[per_fold.model == "Ridge-TSCV"]["r2"].median()
                                               - per_fold[per_fold.model == "OLS"]["r2"].median()),
            "max_vif": float(vif.max()), "max_vif_feature": str(vif.idxmax()),
            "max_ci_unit_length_with_intercept": diagnostics.bkw_variants(t.unscaled(X))["unit_length_with_intercept"]["max_condition_index"],
            "max_ci_zscore": diagnostics.bkw(Z.to_numpy(), t.names_)["max_condition_index"],
            "min_eigenvalue_ZtZ": float(np.linalg.eigvalsh(Z.to_numpy().T @ Z.to_numpy()).min()),
            "variance": {"alpha_median_outer": alpha, "df": float(an["df"]),
                         "analytical_trace_reduction_pct": float(an["trace_reduction_pct"]),
                         "bootstrap_trace_ols": tr_ols, "bootstrap_trace_ridge": tr_ridge,
                         "bootstrap_trace_reduction_pct": 100.0 * (1.0 - tr_ridge / tr_ols)},
        }
    base = regimes[config.EXTENSION_BASELINE]["per_fold"]
    for name, r in regimes.items():
        both = pd.concat([r["per_fold"][r["per_fold"].model == "OLS"].assign(model="regime"),
                          base[base.model == "OLS"].assign(model="baseline")])
        r["ols_minus_baseline_ols"] = paired_comparison(both, "regime", "baseline")
    return {
        "gap_rows": config.DEFAULT_GAP_ROWS, "n": int(len(y)), "bootstrap_info": info,
        "bootstrap_contract": "full-sample descriptive uncertainty: frozen full-sample transform, alpha fixed at the median "
                              "outer-fold value, same calendar-day draws in every regime (primary contract)",
        "regimes": regimes, "quadratic_ablation": quadratic_ablation(X, y), "p48_fold0": fold0,
    }


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #


def run_evaluation() -> dict[str, Any]:
    df = data_prep.load_clean()
    X, y = data_prep.design_dataset(df, "primary")
    features = list(X.columns)
    out: dict[str, Any] = {"design": "primary", "n": int(len(y))}

    # Outer CV: gap ablation + leaky K-fold.
    cv: dict[str, Any] = {}
    for g in config.GAP_ABLATION_ROWS:
        cv[f"timeseries_gap_{g}"] = outer_cv(X, y, models.outer_splitter(g), inner_gap=g)
        cv[f"timeseries_gap_{g}"]["fold_report"] = models.fold_report(X.index, models.outer_splitter(g))
    cv["random_kfold_LEAKY"] = outer_cv(X, y, leaky_kfold(), inner_gap=0)
    out["outer_cv"] = cv

    primary = cv[f"timeseries_gap_{config.DEFAULT_GAP_ROWS}"]["per_fold"]
    leaky = cv["random_kfold_LEAKY"]["per_fold"]
    out["paired_comparisons_gap24"] = [paired_comparison(primary, a, "PCR-TSCV") for a in RIDGE_MODELS] + [
        paired_comparison(primary, "Ridge-TSCV", "OLS"), paired_comparison(primary, "PCR-TSCV", "OLS")]
    out["leakage_inflation"] = {
        m: {"r2_timeseries_gap24": float(primary[primary.model == m]["r2"].mean()),
            "r2_random_kfold": float(leaky[leaky.model == m]["r2"].mean())}
        for m in MODEL_ORDER
    }

    # Secondary designs (gap 24).
    designs = {}
    for name in config.DESIGNS:
        if name == "primary":
            continue
        Xd, yd = data_prep.design_dataset(df, name)
        r = outer_cv(Xd, yd, models.outer_splitter(config.DEFAULT_GAP_ROWS), inner_gap=config.DEFAULT_GAP_ROWS)
        designs[name] = {"label": config.DESIGNS[name]["label"], "n": int(len(yd)), "target": config.DESIGNS[name]["target"], **r}
    out["designs"] = designs

    # Full-sample fits (the coefficients bootstrap variances are centred on).
    full = fit_models_on_train(X, y, inner_gap=config.DEFAULT_GAP_ROWS)
    out["full_sample_models"] = {n: {"alpha": m.alpha, "k": m.k, "df": m.df,
                                     "coef_std": dict(zip(features, m.coef_std, strict=True))} for n, m in full.items()}
    out["fold_sign_flips_gap24"] = fold_sign_flips(cv[f"timeseries_gap_{config.DEFAULT_GAP_ROWS}"]["coefs"], full, features)
    marg = X.corrwith(y)
    out["marginal_vs_ols_sign"] = pd.DataFrame({"feature": features, "marginal_r_with_target": marg.to_numpy(),
                                                "ols_coef_std": full["OLS"].coef_std,
                                                "sign_reversed": np.sign(marg.to_numpy()) != np.sign(full["OLS"].coef_std)})

    # Analytical variance (i.i.d. algebra).
    Z, _, _ = models.standardize(X)
    yv = y.to_numpy(dtype=float)
    _, s2 = models.ols_sigma2(Z, yv - yv.mean())
    a_bench = alpha_for_trace_reduction(Z, config.VARIANCE_REDUCTION_BENCHMARK)
    chosen = {n: full[n].alpha for n in RIDGE_MODELS}
    tab = analytical_variance(Z, s2, [chosen[n] for n in RIDGE_MODELS] + [a_bench])
    tab.insert(0, "label", [*RIDGE_MODELS, "alpha for 25% trace reduction"])
    eig = np.linalg.eigvalsh(Z.T @ Z)
    out["analytical_variance"] = {
        "valid_for_inference": False,
        "why_not": "assumes i.i.d. homoscedastic errors; residuals have DW 0.50 and BP/White p ~ 0",
        "sigma2": float(s2), "n": int(len(y)),
        "eigenvalues_ZtZ": np.sort(eig)[::-1],
        "min_eigenvalue_ZtZ": float(eig.min()),
        "min_singular_value_Z": float(np.sqrt(eig.min())),
        "alpha_for_25pct": a_bench,
        "table": tab,
        "curve": analytical_variance(Z, s2, config.TRADEOFF_ALPHA_GRID),
    }

    # Bootstrap schemes.
    rng = config.get_rng()
    schemes: dict[str, tuple[np.ndarray, dict[str, Any]]] = {
        "calendar_day": calendar_block_weights(X.index, config.BOOTSTRAP_B, rng, 1),
        "calendar_2day": calendar_block_weights(X.index, config.BOOTSTRAP_B, rng, 2),
    }
    for L in config.STATIONARY_MEAN_BLOCKS:
        schemes[f"stationary_{L}h"] = stationary_block_weights(X.index, L, config.BOOTSTRAP_B, rng)
    boot = {}
    for name, (W, info) in schemes.items():
        res = bootstrap_models(Z, yv, W, full, features)
        boot[name] = {"info": info, "summaries": res["summaries"],
                      "reestimated_alpha_distribution": res["reestimated_alpha_distribution"]}
        if name == "calendar_day":
            boot[name]["alpha_curve"] = bootstrap_alpha_curve(res["moments"], np.r_[config.TRADEOFF_ALPHA_GRID, list(chosen.values()), a_bench])
    out["bootstrap"] = boot
    out["tradeoff_outer_cv"] = outer_cv_rmse_along_alpha(
        X, y, np.r_[config.TRADEOFF_ALPHA_GRID, list(chosen.values()), a_bench], config.DEFAULT_GAP_ROWS)
    out["tradeoff_markers"] = {**chosen, "25% (analytical)": a_bench}
    out["supplementary"] = {
        "c6h6_basis_comparison": c6h6_basis_comparison(df),
        "nox_fold_stats": nox_fold_stats(df),
        "pcr_fold_breakdown": pcr_fold_breakdown(X, y),
    }
    out["regime_extension"] = regime_extension(X, y, primary)
    return out
