"""Collinearity and time-series diagnostics.

Collinearity (per design in ``config.DESIGNS``, each on its own declared sample):
    * Pearson and Spearman correlation matrices.
    * VIF via ``statsmodels.variance_inflation_factor`` on ``add_constant(X)``,
      cross-checked against the identity VIF_j = [R^{-1}]_jj, with tolerance and R_j^2.
    * Belsley-Kuh-Welsch condition indices and variance-decomposition proportions
      on four scalings of the design, to separate genuine linear dependence from
      artefacts of units (raw) and of the intercept/centering choice.
    * Eigenvalue spectrum, determinant and condition number of the correlation matrix.

Time series (primary design; target and in-sample OLS residuals):
    * ADF (H0: unit root) and KPSS (H0: level stationarity).
    * Gap-aware ACF / PACF (to 72 h), Durbin-Watson and Ljung-Box.

Gap handling. Complete-case series have gaps (196 contiguous segments in the
primary sample, longest 95 h). Autocorrelation quantities are computed on the
full hourly grid with NaN in the gaps, so a "lag k" pair is always exactly k
hours apart. ADF/KPSS cannot handle gaps, so they run on the gap-ignoring
(concatenated) series; the number of joins is reported alongside.

Run ``python -m src.diagnostics`` to print a summary and write
``results/diagnostics.json``.
"""

from __future__ import annotations

import argparse
import json
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_breuschpagan, het_white
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tools import add_constant
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import acf, adfuller, kpss, levinson_durbin

from src import config, data_prep

# --------------------------------------------------------------------------- #
# Correlation
# --------------------------------------------------------------------------- #


def correlation_matrices(X: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Pearson (linear) and Spearman (rank / monotone) correlation matrices."""
    return {"pearson": X.corr(method="pearson"), "spearman": X.corr(method="spearman")}


def top_pairs(corr: pd.DataFrame, k: int | None = None) -> pd.DataFrame:
    """Upper-triangle pairs sorted by |r| descending."""
    cols = list(corr.columns)
    rows = [
        {"var_a": cols[i], "var_b": cols[j], "r": float(corr.iat[i, j])}
        for i in range(len(cols))
        for j in range(i + 1, len(cols))
    ]
    out = pd.DataFrame(rows)
    out = out.reindex(out["r"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    return out if k is None else out.head(k)


# --------------------------------------------------------------------------- #
# VIF
# --------------------------------------------------------------------------- #


def _sm_vif(exog: np.ndarray, idx: int, standardize: bool) -> float:
    """statsmodels VIF with its ill-conditioning UserWarning silenced (we report
    conditioning ourselves via BKW)."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The design matrix is poorly conditioned", category=UserWarning)
        return float(variance_inflation_factor(exog, idx, standardize=standardize))


def vif_table(X: pd.DataFrame) -> pd.DataFrame:
    """VIF_j = 1 / (1 - R_j^2), R_j^2 from regressing x_j on the other columns AND an intercept.

    Computed with ``add_constant`` and ``standardize=False``, i.e. the textbook
    auxiliary regression on raw columns. The constant's row is dropped. The
    identity VIF_j = [R^{-1}]_jj (R = correlation matrix of X) is computed as an
    independent check.
    """
    exog = add_constant(X.to_numpy(dtype=float), prepend=True, has_constant="raise")
    vif = np.array([_sm_vif(exog, j + 1, standardize=False) for j in range(X.shape[1])])
    from_corr = np.diag(np.linalg.inv(np.corrcoef(X.to_numpy(dtype=float), rowvar=False)))
    return pd.DataFrame(
        {
            "vif": vif,
            "tolerance": 1.0 / vif,
            "r2_j": 1.0 - 1.0 / vif,
            "vif_from_inverse_correlation": from_corr,
        },
        index=pd.Index(X.columns, name="feature"),
    )


def vif_intercept_variants(X: pd.DataFrame) -> pd.DataFrame:
    """Why the intercept matters, shown numerically.

    * ``with_constant_raw``    : add_constant, standardize=False   (correct, textbook)
    * ``no_constant_raw``      : no constant,  standardize=False   (the classic bug:
      the auxiliary regression is forced through the origin and statsmodels then
      reports the *uncentered* R^2, so columns with large means look collinear)
    * ``no_constant_standardized``: statsmodels >= 0.15 default (standardize=True)
      centres every column first, which plays the role of the intercept, so the
      omission is harmless under the default.
    """
    raw = X.to_numpy(dtype=float)
    with_c = add_constant(raw, prepend=True, has_constant="raise")
    p = X.shape[1]
    return pd.DataFrame(
        {
            "with_constant_raw": [_sm_vif(with_c, j + 1, standardize=False) for j in range(p)],
            "no_constant_raw": [_sm_vif(raw, j, standardize=False) for j in range(p)],
            "no_constant_standardized": [_sm_vif(raw, j, standardize=True) for j in range(p)],
        },
        index=pd.Index(X.columns, name="feature"),
    )


# --------------------------------------------------------------------------- #
# Belsley-Kuh-Welsch condition indices and variance-decomposition proportions
# --------------------------------------------------------------------------- #


def bkw(Z: np.ndarray, names: Sequence[str]) -> dict[str, Any]:
    """Condition indices and VDPs of a design matrix Z (n x q), as supplied.

    SVD: Z = U diag(mu) V^T. Condition index eta_k = mu_max / mu_k.
    Var(b_j) is proportional to sum_k v_jk^2 / mu_k^2. The VDP pi_kj is component
    k's share of that sum, so each variable's proportions sum to 1 over k.
    Belsley: a dependency is "strong" when eta_k > 30 AND at least two variables
    have pi_kj > 0.5 on that component.

    Competing dependencies: when several components have similar, large
    condition indices, a variable's variance is split across them, so its VDP on
    each one can fall below 0.5 even though it takes part in a real dependency.
    Each component with eta_k > 30 therefore also lists every variable with
    pi_kj >= ``config.BKW_VDP_SECONDARY`` (reported, never silently dropped).
    """
    _, mu, vt = np.linalg.svd(Z, full_matrices=False)
    v = vt.T  # columns = right singular vectors, ordered by descending mu
    phi = (v**2) / (mu**2)[np.newaxis, :]  # phi[j, k]
    vdp = (phi / phi.sum(axis=1, keepdims=True)).T  # vdp[k, j]
    eta = mu.max() / mu
    order = np.argsort(eta)  # ascending condition index
    vdp_df = pd.DataFrame(vdp[order], columns=list(names))
    vdp_df.insert(0, "condition_index", eta[order])
    vdp_df.insert(0, "singular_value", mu[order])

    dependencies = []
    for _, row in vdp_df.iterrows():
        if row["condition_index"] > config.BKW_CI_STRONG:
            involved = [n for n in names if row[n] > config.BKW_VDP_THRESHOLD]
            secondary = sorted(
                ((n, float(row[n])) for n in names if row[n] >= config.BKW_VDP_SECONDARY),
                key=lambda t: -t[1],
            )
            dependencies.append(
                {
                    "condition_index": float(row["condition_index"]),
                    "variables_vdp_gt_threshold": involved,
                    "strong_dependency": len(involved) >= 2,
                    "variables_vdp_ge_secondary": [{"variable": n, "vdp": v} for n, v in secondary],
                    "competing_dependency_candidate": len(involved) < 2 and len(secondary) >= 2,
                }
            )
    return {
        "condition_indices": eta[order],
        "max_condition_index": float(eta.max()),
        "n_ci_gt_moderate": int((eta > config.BKW_CI_MODERATE).sum()),
        "n_ci_gt_strong": int((eta > config.BKW_CI_STRONG).sum()),
        "vdp": vdp_df,
        "dependencies": dependencies,
    }


def bkw_variants(X: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """BKW on four scalings, from most to least sensitive to units.

    raw_with_intercept               [1, X] as measured: CI mixes units with dependence.
    unit_length_with_intercept       [1, X] columns scaled to unit length, NOT centred
                                     (Belsley's recommendation: keeps collinearity
                                     with the intercept visible).
    centered_unit_length_no_intercept  centred + unit length: CI = sqrt(lambda_max /
                                     lambda_k) of the correlation matrix; blind to
                                     dependence involving the intercept.
    centered_unit_length_with_intercept  as above plus a unit-length constant, which
                                     is orthogonal to centred columns and so only
                                     adds a singular value of exactly 1.
    """
    raw = X.to_numpy(dtype=float)
    n = raw.shape[0]
    names = list(X.columns)
    with_c = np.column_stack([np.ones(n), raw])
    centered = raw - raw.mean(axis=0)
    centered_unit = centered / np.linalg.norm(centered, axis=0)
    return {
        "raw_with_intercept": bkw(with_c, ["const", *names]),
        "unit_length_with_intercept": bkw(with_c / np.linalg.norm(with_c, axis=0), ["const", *names]),
        "centered_unit_length_no_intercept": bkw(centered_unit, names),
        "centered_unit_length_with_intercept": bkw(
            np.column_stack([np.ones(n) / np.sqrt(n), centered_unit]), ["const", *names]
        ),
    }


def eigen_spectrum(X: pd.DataFrame) -> dict[str, Any]:
    """Eigenvalues of the correlation matrix R = X_s^T X_s / (n-1) for standardized X_s."""
    R = np.corrcoef(X.to_numpy(dtype=float), rowvar=False)
    lam = np.sort(np.linalg.eigvalsh(R))[::-1]
    return {
        "eigenvalues_desc": lam,
        "sum_eigenvalues": float(lam.sum()),  # = p (trace of R)
        "determinant": float(np.linalg.det(R)),
        "condition_number_lambda_ratio": float(lam[0] / lam[-1]),
        "sqrt_condition_number": float(np.sqrt(lam[0] / lam[-1])),
        "raw_design_condition_number_with_intercept": float(
            np.linalg.cond(np.column_stack([np.ones(len(X)), X.to_numpy(dtype=float)]))
        ),
    }


def design_collinearity(df: pd.DataFrame, name: str) -> dict[str, Any]:
    """All collinearity diagnostics for one design on its declared sample."""
    spec = config.DESIGNS[name]
    X, y = data_prep.design_dataset(df, name)
    corr = correlation_matrices(X)
    vif = vif_table(X)
    variants = bkw_variants(X)
    # Predictor-TARGET correlation is signal (what calibration exploits), not
    # multicollinearity, which is predictor-PREDICTOR dependence. Kept separate.
    target_corr = pd.DataFrame(
        {"pearson": X.corrwith(y, method="pearson"), "spearman": X.corrwith(y, method="spearman")}
    ).rename_axis("feature")
    return {
        "label": spec["label"],
        "target": spec["target"],
        "features": list(X.columns),
        "sample": spec["sample"],
        "n": int(len(X)),
        "p": int(X.shape[1]),
        "predictor_target_correlation": target_corr,
        "max_abs_predictor_target_pearson": float(target_corr["pearson"].abs().max()),
        "max_abs_predictor_target_feature": str(target_corr["pearson"].abs().idxmax()),
        "pearson": corr["pearson"],
        "spearman": corr["spearman"],
        "top_pairs_pearson": top_pairs(corr["pearson"], 5),
        "top_pairs_spearman": top_pairs(corr["spearman"], 5),
        "max_abs_pearson": float(top_pairs(corr["pearson"], 1)["r"].abs().iloc[0]),
        "n_pairs_abs_pearson_gt_0_9": int((top_pairs(corr["pearson"])["r"].abs() > 0.9).sum()),
        "vif": vif,
        "max_vif": float(vif["vif"].max()),
        "max_vif_feature": str(vif["vif"].idxmax()),
        "max_abs_vif_identity_error": float((vif["vif"] - vif["vif_from_inverse_correlation"]).abs().max()),
        "vif_intercept_variants": vif_intercept_variants(X),
        "bkw": variants,
        "max_condition_index_by_variant": {k: v["max_condition_index"] for k, v in variants.items()},
        "eigen": eigen_spectrum(X),
    }


# --------------------------------------------------------------------------- #
# Time-series diagnostics (gap-aware)
# --------------------------------------------------------------------------- #


def to_hourly_grid(s: pd.Series) -> pd.Series:
    """Reindex onto a contiguous hourly grid from first to last timestamp (NaN in gaps)."""
    grid = pd.date_range(s.index.min(), s.index.max(), freq=config.EXPECTED_FREQ, name=s.index.name)
    return s.reindex(grid)


def gap_aware_acf(s_grid: pd.Series, nlags: int = config.ACF_MAX_LAG) -> np.ndarray:
    """ACF on a regular grid with NaN gaps (statsmodels ``missing="conservative"``).

    rho_k = [sum over pairs exactly k apart, both observed, of (x_t - m)(x_{t+k} - m) / n]
            / [sum over observed of (x_t - m)^2 / n],  m = mean of observed values,
    n = number of observed values. Reduces to the usual (biased) ACF without gaps.
    """
    return acf(s_grid.to_numpy(dtype=float), nlags=nlags, missing="conservative", fft=False)


def pair_pearson_acf(s_grid: pd.Series, nlags: int = config.ACF_MAX_LAG) -> pd.DataFrame:
    """Per-lag Pearson correlation over the n_k pairs exactly k hours apart.

    Unlike the sum-ratio ACF (``gap_aware_acf``), each lag is normalised by its
    own pairs (own means and variances), so gaps do not shrink it. The sum-ratio
    version divides by all n observations while only n_k < n pairs contribute,
    which attenuates rho_k by roughly n_k / n. That makes it smaller at long lags
    (n_24 = 6,574 of n = 7,344 in the primary sample). The sum-ratio estimator is
    kept because it gives a positive semi-definite sequence (needed for
    Durbin-Levinson PACF and Ljung-Box). The pair version is the better
    *descriptive* estimate of dependence at each lag.
    """
    x = s_grid.to_numpy(dtype=float)
    rows = [{"lag": 0, "n_pairs": int(np.sum(~np.isnan(x))), "r": 1.0}]
    for k in range(1, nlags + 1):
        a, b = x[:-k], x[k:]
        m = ~np.isnan(a) & ~np.isnan(b)
        r = float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 2 else np.nan
        rows.append({"lag": k, "n_pairs": int(m.sum()), "r": r})
    return pd.DataFrame(rows)


def diurnal_structure(rho: np.ndarray, n: int) -> dict[str, Any]:
    """Describe the ACF beyond its first band crossing.

    With a strong daily cycle, the first lag where |rho| enters the white-noise
    band is a zero-crossing of the diurnal oscillation, NOT the lag where
    dependence dies: the ACF swings negative and returns positive near
    multiples of 24 h.
    """
    band = 1.96 / np.sqrt(n)
    inside = np.flatnonzero(np.abs(rho[1:]) < band)
    first = int(inside[0] + 1) if len(inside) else None
    sign_change = np.flatnonzero(np.sign(rho[1:-1]) != np.sign(rho[2:]))
    first_zero = int(sign_change[0] + 2) if len(sign_change) else None
    after = rho[first + 1 :] if first is not None else np.array([])
    return {
        "first_lag_inside_band": first,
        "first_sign_change_lag": first_zero,
        "n_lags_after_first_crossing_outside_band": int(np.sum(np.abs(after) >= band)),
        "max_abs_rho_after_first_crossing": float(np.max(np.abs(after))) if len(after) else None,
        "rho_at_multiples_of_24": {str(k): float(rho[k]) for k in (24, 48, 72) if k < len(rho)},
        "min_rho_lags_1_to_max": float(rho[1:].min()),
        "lag_of_min_rho": int(np.argmin(rho[1:]) + 1),
    }


def fragmentation_summary(segments: pd.DataFrame, thresholds: Sequence[int] = (12, 24, 48, 58, 72)) -> dict[str, Any]:
    """How much of the sample lives in contiguous stretches of at least L hours.

    A block, HAC window or split gap of L hours can only be applied "in clock
    time within a stretch" to the rows of stretches with length >= L.
    """
    L = segments["length"].to_numpy()
    total = int(L.sum())
    return {
        "n_segments": int(len(L)),
        "median_hours": float(np.median(L)),
        "max_hours": int(L.max()),
        "by_min_length": {
            str(t): {"n_segments": int((L >= t).sum()), "share_of_rows": float(L[L >= t].sum() / total)}
            for t in thresholds
        },
    }


def pacf_from_acf(rho: np.ndarray) -> np.ndarray:
    """PACF via the Durbin-Levinson recursion on an autocorrelation sequence."""
    nlags = len(rho) - 1
    _, _, pacf, _, _ = levinson_durbin(rho, nlags=nlags, isacov=True)
    return np.asarray(pacf)


def gap_aware_durbin_watson(s_grid: pd.Series, demean: bool = False) -> dict[str, float | int]:
    """DW using only consecutive-hour pairs.

    DW = [(n - 1) / n_pairs] * sum_{pairs} (e_t - e_{t-1})^2 / sum_t e_t^2.
    The (n - 1)/n_pairs factor rescales the numerator to the n - 1 differences a
    gap-free series of n points would have, so with no gaps this is exactly the
    classical statistic. DW ~ 2(1 - rho_1) holds only for a mean-zero series
    (residuals from a model with an intercept); pass ``demean=True`` for a raw
    series such as the target, otherwise its mean^2 inflates the denominator.
    """
    e = s_grid.to_numpy(dtype=float)
    if demean:
        e = e - np.nanmean(e)
    d = np.diff(e)
    pairs = ~np.isnan(d)
    obs = ~np.isnan(e)
    n, n_pairs = int(obs.sum()), int(pairs.sum())
    dw = (n - 1) / n_pairs * float(np.sum(d[pairs] ** 2)) / float(np.sum(e[obs] ** 2))
    return {"dw": dw, "n_obs": n, "n_consecutive_pairs": n_pairs, "demeaned": bool(demean)}


def ljung_box_from_acf(rho: np.ndarray, n: int, lags: Sequence[int] = config.LJUNG_BOX_LAGS) -> pd.DataFrame:
    """Q(h) = n (n + 2) sum_{k=1}^{h} rho_k^2 / (n - k),  Q ~ chi^2_h under H0 (no autocorrelation)."""
    rows = []
    for h in lags:
        k = np.arange(1, h + 1)
        q = n * (n + 2) * float(np.sum(rho[1 : h + 1] ** 2 / (n - k)))
        rows.append({"lag": int(h), "lb_stat": q, "lb_pvalue": float(stats.chi2.sf(q, df=h))})
    return pd.DataFrame(rows)


def _adf(x: np.ndarray) -> dict[str, Any]:
    res = adfuller(x, regression="c", autolag="AIC", result_object=True)
    stat, p, lag, nobs, crit = res.statistic, res.pvalue, res.lags, res.nobs, res.critical_values
    return {
        "null": "unit root (non-stationary)",
        "regression": "c",
        "autolag": "AIC",
        "statistic": float(stat),
        "pvalue": float(p),
        "lags_used": int(lag),
        "nobs": int(nobs),
        "critical_values": {k: float(v) for k, v in crit.items()},
        "reject_null_5pct": bool(p < config.TS_TEST_ALPHA),
    }


def _kpss(x: np.ndarray) -> dict[str, Any]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", InterpolationWarning)
        res = kpss(x, regression="c", nlags="auto", result_object=True)
    stat, p, lag, crit = res.statistic, res.pvalue, res.lags, res.critical_values
    bounded = any(issubclass(w.category, InterpolationWarning) for w in caught)
    p_note = None
    if bounded:
        p_note = "p-value outside KPSS table: true p < 0.01" if p <= 0.01 else "p-value outside KPSS table: true p > 0.10"
    return {
        "null": "level stationarity",
        "regression": "c",
        "nlags": "auto (Hobijn et al. 1998)",
        "statistic": float(stat),
        "pvalue": float(p),
        "pvalue_note": p_note,
        "lags_used": int(lag),
        "critical_values": {k: float(v) for k, v in crit.items()},
        "reject_null_5pct": bool(p < config.TS_TEST_ALPHA),
    }


def stationarity_conclusion(adf_reject: bool, kpss_reject: bool) -> str:
    """Joint reading of ADF (H0 unit root) and KPSS (H0 stationarity)."""
    if adf_reject and not kpss_reject:
        return "stationary (ADF rejects unit root; KPSS does not reject stationarity)"
    if not adf_reject and kpss_reject:
        return "non-stationary / unit root (ADF does not reject; KPSS rejects)"
    if adf_reject and kpss_reject:
        return ("conflicting: no unit root, but not level-stationary either; consistent with "
                "long memory, seasonality or level shifts")
    return "inconclusive (neither test rejects; low power)"


def acf_decay_summary(rho: np.ndarray, n: int) -> dict[str, Any]:
    """First lags at which the ACF drops below fixed levels and the white-noise band."""
    band = 1.96 / np.sqrt(n)

    def first_below(level: float) -> int | None:
        hits = np.flatnonzero(np.abs(rho[1:]) < level)
        return int(hits[0] + 1) if len(hits) else None

    return {
        "white_noise_band_95": float(band),
        "first_lag_abs_below_0_5": first_below(0.5),
        "first_lag_abs_below_0_2": first_below(0.2),
        "first_lag_abs_below_band": first_below(band),
        "rho_1": float(rho[1]),
        "rho_24": float(rho[24]) if len(rho) > 24 else None,
        "rho_48": float(rho[48]) if len(rho) > 48 else None,
    }


def series_diagnostics(s: pd.Series, nlags: int = config.ACF_MAX_LAG) -> dict[str, Any]:
    """Full time-series diagnostic block for a complete-case series with a timestamp index."""
    if s.isna().any():
        raise ValueError("Pass the complete-case series; gaps are reintroduced internally")
    grid = to_hourly_grid(s)
    n = int(s.notna().sum())
    segments = data_prep.missing_runs(grid.notna())
    rho = gap_aware_acf(grid, nlags)
    pair_acf = pair_pearson_acf(grid, nlags)
    pacf = pacf_from_acf(rho)
    x = s.to_numpy(dtype=float)
    adf_r, kpss_r = _adf(x), _kpss(x)
    lb_naive = acorr_ljungbox(x, lags=list(config.LJUNG_BOX_LAGS), return_df=True)
    return {
        "n": n,
        "grid_hours": int(len(grid)),
        "n_contiguous_segments": int(len(segments)),
        "n_joins_in_concatenated_series": int(len(segments) - 1),
        "longest_segment_hours": int(segments["length"].max()),
        "adf_concatenated": adf_r,
        "kpss_concatenated": kpss_r,
        "stationarity_conclusion": stationarity_conclusion(adf_r["reject_null_5pct"], kpss_r["reject_null_5pct"]),
        # Demeaned so DW ~ 2(1 - rho_1) is interpretable for the target too
        # (a no-op up to rounding for OLS residuals, which have mean zero).
        "durbin_watson_gap_aware": gap_aware_durbin_watson(grid, demean=True),
        "durbin_watson_concatenated": float(durbin_watson(x - x.mean())),
        "durbin_watson_implied_by_rho1": float(2.0 * (1.0 - rho[1])),
        "ljung_box_gap_aware": ljung_box_from_acf(rho, n),
        "ljung_box_concatenated": lb_naive.reset_index(names="lag"),
        "acf_gap_aware": rho,
        "acf_pair_pearson": pair_acf,
        "pacf_gap_aware": pacf,
        "acf_decay": acf_decay_summary(rho, n),
        "diurnal_structure_sum_ratio": diurnal_structure(rho, n),
        "diurnal_structure_pair_pearson": diurnal_structure(pair_acf["r"].to_numpy(), n),
        "fragmentation": fragmentation_summary(segments),
    }


def heteroscedasticity(fit: Any) -> dict[str, Any]:
    """Breusch-Pagan and White tests plus monthly residual spread.

    Both tests have H0: homoscedastic errors. BP regresses e^2 on the regressors
    (linear variance function); White adds squares and cross-products. The
    monthly ratio uses only complete calendar months (the first and last months
    of the series are partial), and each month carries its n.
    """
    e = fit.resid
    exog = fit.model.exog
    bp_lm, bp_p, bp_f, bp_fp = het_breuschpagan(e, exog)
    w_lm, w_p, w_f, w_fp = het_white(e, exog)
    months = e.index.to_period("M")
    g = e.groupby(months)
    monthly = pd.DataFrame({"n": g.size(), "resid_std": g.std(ddof=1)})
    monthly.index = monthly.index.astype(str)
    full = monthly.iloc[1:-1]
    return {
        "breusch_pagan": {"lm": float(bp_lm), "lm_pvalue": float(bp_p), "f": float(bp_f), "f_pvalue": float(bp_fp)},
        "white": {"lm": float(w_lm), "lm_pvalue": float(w_p), "f": float(w_f), "f_pvalue": float(w_fp)},
        "monthly_residual_std": monthly.rename_axis("month"),
        "full_months_max": {"month": str(full["resid_std"].idxmax()), "resid_std": float(full["resid_std"].max())},
        "full_months_min": {"month": str(full["resid_std"].idxmin()), "resid_std": float(full["resid_std"].min())},
        "full_months_max_min_ratio": float(full["resid_std"].max() / full["resid_std"].min()),
        "excluded_partial_months": [monthly.index[0], monthly.index[-1]],
    }


def ols_diagnostic_fit(X: pd.DataFrame, y: pd.Series) -> sm.regression.linear_model.RegressionResultsWrapper:
    """In-sample OLS on the full design sample. Diagnostic only, NOT an evaluation."""
    return sm.OLS(y, add_constant(X, prepend=True, has_constant="raise")).fit()


def time_series_diagnostics(df: pd.DataFrame, name: str = "primary") -> dict[str, Any]:
    X, y = data_prep.design_dataset(df, name)
    fit = ols_diagnostic_fit(X, y)
    resid = fit.resid.rename("ols_residual")
    return {
        "design": name,
        "n": int(len(y)),
        "ols_in_sample": {
            "note": "diagnostic full-sample fit; i.i.d. SEs shown elsewhere are invalid under autocorrelation",
            "r2": float(fit.rsquared),
            "residual_std": float(np.sqrt(fit.scale)),
            "df_resid": float(fit.df_resid),
        },
        "target": series_diagnostics(y),
        "ols_residuals": series_diagnostics(resid),
        "ols_residual_heteroscedasticity": heteroscedasticity(fit),
    }


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #


def compute_diagnostics(df: pd.DataFrame) -> dict[str, Any]:
    """Raw (DataFrame-valued) diagnostics, used by the plots and serialised by run_diagnostics."""
    return {
        "designs": {name: design_collinearity(df, name) for name in config.DESIGNS},
        "time_series": {"primary": time_series_diagnostics(df, "primary")},
    }


def run_diagnostics(raw: dict[str, Any] | None = None) -> dict[str, Any]:
    if raw is None:
        raw = compute_diagnostics(data_prep.load_clean())
    return data_prep._jsonable(
        {
            **raw,
            "conventions": {
                "bkw_ci_moderate": config.BKW_CI_MODERATE,
                "bkw_ci_strong": config.BKW_CI_STRONG,
                "bkw_vdp_threshold": config.BKW_VDP_THRESHOLD,
                "vif_rule_of_thumb": config.VIF_RULE_OF_THUMB,
                "acf_max_lag": config.ACF_MAX_LAG,
                "ljung_box_lags": list(config.LJUNG_BOX_LAGS),
                "alpha": config.TS_TEST_ALPHA,
            },
        }
    )


def _jsonify_arrays(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return [None if (isinstance(v, float) and np.isnan(v)) else float(v) for v in obj.tolist()]
    if isinstance(obj, dict):
        return {k: _jsonify_arrays(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_jsonify_arrays(v) for v in obj]
    return obj


def write_diagnostics(report: dict[str, Any], path: Path = config.DIAGNOSTICS_JSON) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonify_arrays(report), indent=2, ensure_ascii=True) + "\n", encoding="ascii", newline="\n")
    return path


def _print_summary(r: dict[str, Any]) -> None:
    print("=" * 100)
    print("COLLINEARITY (each design on its own declared sample; n shown on every row)")
    print("=" * 100)
    hdr = f"{'design':<24}{'n':>6}{'p':>3}  {'max|r|':>7}  {'#|r|>.9':>7}  {'max VIF':>9}  {'(feature)':<16}{'CI raw':>10}{'CI unit':>9}{'CI ctr':>8}"
    print(hdr)
    for name, d in r["designs"].items():
        ci = d["max_condition_index_by_variant"]
        print(f"{name:<24}{d['n']:>6}{d['p']:>3}  {d['max_abs_pearson']:>7.4f}  {d['n_pairs_abs_pearson_gt_0_9']:>7}  "
              f"{d['max_vif']:>9.2f}  {d['max_vif_feature']:<16}{ci['raw_with_intercept']:>10.1f}"
              f"{ci['unit_length_with_intercept']:>9.1f}{ci['centered_unit_length_no_intercept']:>8.2f}")
    for name in ("primary", "redundancy_c6h6", "all_non_nmhc_features"):
        d = r["designs"][name]
        print(f"\n[{name}] n={d['n']}  {d['label']}")
        print(f"  {'feature':<15}{'VIF':>10}{'tol':>9}{'R2_j':>9}{'diag(R^-1)':>12}{'no-const raw':>14}{'no-const std':>14}")
        variants = {row["feature"]: row for row in d["vif_intercept_variants"]}
        for row in d["vif"]:
            v = variants[row["feature"]]
            print(f"  {row['feature']:<15}{row['vif']:>10.3f}{row['tolerance']:>9.4f}{row['r2_j']:>9.4f}"
                  f"{row['vif_from_inverse_correlation']:>12.3f}{v['no_constant_raw']:>14.2f}{v['no_constant_standardized']:>14.3f}")
        print("  top |Pearson| pairs: " + "; ".join(f"{p['var_a']}~{p['var_b']} {p['r']:.4f}" for p in d["top_pairs_pearson"][:3]))
        print("  top |Spearman| pairs: " + "; ".join(f"{p['var_a']}~{p['var_b']} {p['r']:.4f}" for p in d["top_pairs_spearman"][:3]))
        for variant, b in d["bkw"].items():
            cis = ", ".join(f"{c:.1f}" for c in b["condition_indices"])
            deps = [f"CI {x['condition_index']:.1f}: {x['variables_vdp_gt_threshold']}" for x in b["dependencies"] if x["strong_dependency"]]
            print(f"  BKW {variant:<38} CIs=[{cis}]")
            if deps:
                print(f"      strong dependencies (VDP>{config.BKW_VDP_THRESHOLD}): {deps}")
            if variant == "unit_length_with_intercept":
                for x in b["dependencies"]:
                    sec = ", ".join(f"{v['variable']} {v['vdp']:.3f}" for v in x["variables_vdp_ge_secondary"])
                    tag = "STRONG" if x["strong_dependency"] else ("competing-candidate" if x["competing_dependency_candidate"] else "-")
                    print(f"      CI {x['condition_index']:.1f} [{tag}] VDP>={config.BKW_VDP_SECONDARY}: {sec}")
        tc = ", ".join(f"{row['feature']} {row['pearson']:.4f}" for row in d["predictor_target_correlation"])
        print(f"  predictor-TARGET Pearson (signal, not collinearity): {tc}")
        e = d["eigen"]
        print(f"  eig(R) = [{', '.join(f'{x:.5f}' for x in e['eigenvalues_desc'])}]  det(R)={e['determinant']:.3e}  "
              f"kappa={e['condition_number_lambda_ratio']:.2f}  sqrt(kappa)={e['sqrt_condition_number']:.3f}  "
              f"cond([1,X_raw])={e['raw_design_condition_number_with_intercept']:.1f}")

    print("\n" + "=" * 100)
    ts = r["time_series"]["primary"]
    print(f"TIME SERIES (primary design, n={ts['n']}; in-sample OLS R2={ts['ols_in_sample']['r2']:.4f})")
    print("=" * 100)
    for which in ("target", "ols_residuals"):
        s = ts[which]
        a, k = s["adf_concatenated"], s["kpss_concatenated"]
        print(f"[{which}] n={s['n']} grid={s['grid_hours']}h segments={s['n_contiguous_segments']} (joins={s['n_joins_in_concatenated_series']}, longest={s['longest_segment_hours']}h)")
        print(f"  ADF  stat={a['statistic']:.4f} p={a['pvalue']:.4g} lags={a['lags_used']} 5%crit={a['critical_values']['5%']:.4f} reject={a['reject_null_5pct']}")
        print(f"  KPSS stat={k['statistic']:.4f} p={k['pvalue']:.4g} lags={k['lags_used']} 5%crit={k['critical_values']['5%']:.4f} reject={k['reject_null_5pct']} {k['pvalue_note'] or ''}")
        print(f"  => {s['stationarity_conclusion']}")
        dw = s["durbin_watson_gap_aware"]
        print(f"  Durbin-Watson (demeaned) gap-aware={dw['dw']:.4f} (pairs={dw['n_consecutive_pairs']})  "
              f"concatenated={s['durbin_watson_concatenated']:.4f}  2(1-rho1)={s['durbin_watson_implied_by_rho1']:.4f}")
        lb = "  ".join(f"Q({x['lag']})={x['lb_stat']:.1f} p={x['lb_pvalue']:.3g}" for x in s["ljung_box_gap_aware"])
        print(f"  Ljung-Box gap-aware: {lb}")
        lbn = "  ".join(f"Q({x['lag']})={x['lb_stat']:.1f}" for x in s["ljung_box_concatenated"])
        print(f"  Ljung-Box concatenated: {lbn}")
        dc = s["acf_decay"]
        acf_ = s["acf_gap_aware"]; pacf_ = s["pacf_gap_aware"]
        print(f"  ACF lags 1,2,3,6,12,24,48,72: {', '.join(f'{acf_[i]:.3f}' for i in (1,2,3,6,12,24,48,72))}")
        print(f"  PACF lags 1,2,3,6,12,24,48,72: {', '.join(f'{pacf_[i]:.3f}' for i in (1,2,3,6,12,24,48,72))}")
        print(f"  ACF first lag |rho|<0.5: {dc['first_lag_abs_below_0_5']}  <0.2: {dc['first_lag_abs_below_0_2']}  "
              f"<95% band ({dc['white_noise_band_95']:.4f}): {dc['first_lag_abs_below_band']}")
        pp = {row["lag"]: row for row in s["acf_pair_pearson"]}
        print("  pair-Pearson ACF (n_k): " + ", ".join(f"{k}:{pp[k]['r']:.4f}({pp[k]['n_pairs']})" for k in (1, 24, 48, 57, 58, 59, 60, 72)))
        print("  sum-ratio    ACF      : " + ", ".join(f"{k}:{acf_[k]:.4f}" for k in (1, 24, 48, 57, 58, 59, 60, 72)))
        for label in ("sum_ratio", "pair_pearson"):
            ds = s[f"diurnal_structure_{label}"]
            print(f"  diurnal ({label}): first in-band lag={ds['first_lag_inside_band']}, first sign change={ds['first_sign_change_lag']}, "
                  f"lags beyond it still outside band={ds['n_lags_after_first_crossing_outside_band']}, "
                  f"max|rho| beyond={ds['max_abs_rho_after_first_crossing']:.4f}, rho@24/48/72="
                  + "/".join(f"{v:.4f}" for v in ds["rho_at_multiples_of_24"].values()))
    fr = ts["ols_residuals"]["fragmentation"]
    print(f"\nFRAGMENTATION: {fr['n_segments']} stretches, median {fr['median_hours']:.0f}h, max {fr['max_hours']}h")
    for L, v in fr["by_min_length"].items():
        print(f"  stretches >= {L:>2}h: {v['n_segments']:>3}  ({v['share_of_rows']:.4f} of rows)")
    h = ts["ols_residual_heteroscedasticity"]
    print(f"\nHETEROSCEDASTICITY (OLS residuals, n={ts['n']}):")
    print(f"  Breusch-Pagan LM={h['breusch_pagan']['lm']:.2f} p={h['breusch_pagan']['lm_pvalue']:.3g};  "
          f"White LM={h['white']['lm']:.2f} p={h['white']['lm_pvalue']:.3g}")
    print("  monthly resid std (n): " + ", ".join(f"{m['month']} {m['resid_std']:.3f}({m['n']})" for m in h["monthly_residual_std"]))
    print(f"  full months: max {h['full_months_max']['month']} {h['full_months_max']['resid_std']:.3f} / "
          f"min {h['full_months_min']['month']} {h['full_months_min']['resid_std']:.3f} = {h['full_months_max_min_ratio']:.3f}x "
          f"(partial months excluded: {h['excluded_partial_months']})")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Collinearity and time-series diagnostics.")
    parser.add_argument("--no-write", action="store_true", help="print only; do not write results/diagnostics.json")
    args = parser.parse_args(argv)
    report = run_diagnostics()
    _print_summary(report)
    if not args.no_write:
        print(f"\nwrote: {write_diagnostics(report).relative_to(config.REPO_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
