"""Deterministic publication figures (docs/images/, PNG at config.FIG_DPI).

Palette: the validated reference categorical slots, used in fixed order and
never cycled (Okabe-Ito-style CVD separation on adjacent pairs). Sequential
magnitude uses one blue ramp; correlation uses a blue/red diverging map with a
neutral grey midpoint. Grids and axes are solid hairlines. Text is always ink,
never series colour. Each chart with >= 2 series has a legend.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.cluster.hierarchy import leaves_list, linkage  # noqa: E402
from scipy.spatial.distance import squareform  # noqa: E402

from src import config, data_prep, diagnostics  # noqa: E402

SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS, MID = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#efefef"
BLUE_RAMP = ["#f4f9ff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQ = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)
DIV = LinearSegmentedColormap.from_list("div_red_blue", ["#ec4647", MID, "#257de0"])
MODEL_COLORS = {m: SLOTS[i] for i, m in enumerate(
    ("OLS", "Ridge-HKB", "Ridge-LW", "Ridge-GCV", "Ridge-LOO", "Ridge-TSCV", "PCR-TSCV"))}

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "text.color": INK,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "lines.linewidth": 1.6,
})


def _style(ax: plt.Axes, grid: str = "y") -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _short(name: str) -> str:
    return name.replace("(GT)", "").replace("PT08.", "")


def _save(fig: plt.Figure, name: str, caption: str) -> Path:
    fig.text(0.01, 0.005, caption, fontsize=7.5, color=INK2, ha="left", va="bottom", wrap=True)
    path = config.IMAGES_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=config.FIG_DPI, metadata={"Software": None})
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# 01 Missingness timeline
# --------------------------------------------------------------------------- #


def fig01_missingness(df: pd.DataFrame) -> Path:
    cols = list(config.MEASUREMENT_COLUMNS)
    fig, ax = plt.subplots(figsize=(12, 5.2))
    fig.subplots_adjust(left=0.11, right=0.98, top=0.88, bottom=0.17)
    t0 = mdates.date2num(df.index[0])
    t1 = mdates.date2num(df.index[-1] + pd.Timedelta(hours=1))
    block_cols = [*config.METAL_OXIDE_SENSORS, *config.METEOROLOGY, "C6H6(GT)"]
    _, block = data_prep.shared_missing_mask(df, block_cols)
    for _, r in data_prep.missing_runs(block).iterrows():
        a = mdates.date2num(r["start"])
        ax.axvspan(a, a + r["length"] / 24, color=SLOTS[1], alpha=0.18, linewidth=0)
    for i, c in enumerate(cols[::-1]):
        ax.broken_barh([(t0, t1 - t0)], (i - 0.35, 0.7), color=MID)
        runs = data_prep.missing_runs(df[c].isna())
        spans = [(mdates.date2num(s), max(L / 24, 0.06)) for s, L in zip(runs["start"], runs["length"], strict=True)]
        ax.broken_barh(spans, (i - 0.35, 0.7), color=SLOTS[0])
    ax.set_yticks(range(len(cols)), [_short(c) for c in cols[::-1]])
    nm_last = df["NMHC(GT)"].dropna().index.max()
    nm_row = cols[::-1].index("NMHC(GT)")
    ax.axvline(mdates.date2num(nm_last), color=INK, linewidth=0.9)
    ax.text(mdates.date2num(nm_last) + 8, nm_row, f"NMHC(GT) never observed after {nm_last:%Y-%m-%d %H:%M}",
            color="white", fontsize=8, va="center", fontweight="bold")
    runs = data_prep.missing_runs(block).sort_values("length", ascending=False)
    longest = runs.iloc[0]
    ax.annotate(f"longest sensor outage: {longest['length']} h ({longest['start']:%d %b %Y})",
                (mdates.date2num(longest["start"]) + longest["length"] / 48, -0.45), xytext=(-150, -14),
                textcoords="offset points", fontsize=8, color=INK, va="top",
                arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.7})
    ax.set_ylim(-1.6, len(cols) - 0.4)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    _style(ax, grid="")
    ax.set_title("Missing values (-200 sentinel) over the 13-month hourly record")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=SLOTS[0], label="missing hour"), Patch(color=MID, label="observed hour"),
                       Patch(color=SLOTS[1], alpha=0.3, label=f"shared sensor-block outage ({int(block.sum())} h in {len(runs)} runs)")],
              loc="upper right", bbox_to_anchor=(1.0, 1.12), ncol=3)
    return _save(fig, "01_missingness_timeline.png",
                 f"Hourly grid n = {len(df):,} ({df.index[0]:%Y-%m-%d %H:%M} to {df.index[-1]:%Y-%m-%d %H:%M}). "
                 "NMHC(GT) is 90.2% missing and excluded; the shared outage spans the 5 sensors, T, RH, AH and C6H6(GT).")


# --------------------------------------------------------------------------- #
# 02 Correlation heatmap (Pearson lower, Spearman upper)
# --------------------------------------------------------------------------- #


def fig02_correlation(df: pd.DataFrame) -> Path:
    cols = list(config.MATCHED_SAMPLE_COLUMNS)
    M = data_prep.complete_cases(df, cols)
    P, S = M.corr("pearson"), M.corr("spearman")
    dist = squareform(1 - np.abs(P.to_numpy()), checks=False)
    order = [cols[i] for i in leaves_list(linkage(dist, method="average"))]
    P, S = P.loc[order, order], S.loc[order, order]
    n = len(order)
    A = np.full((n, n), np.nan)
    il, iu = np.tril_indices(n, -1), np.triu_indices(n, 1)
    A[il] = P.to_numpy()[il]
    A[iu] = S.to_numpy()[iu]
    fig, ax = plt.subplots(figsize=(9.2, 8.2))
    fig.subplots_adjust(left=0.16, right=0.93, top=0.90, bottom=0.17)
    im = ax.imshow(A, cmap=DIV, vmin=-1, vmax=1)
    for i in range(n):
        ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, color="white"))
        for j in range(n):
            if i == j:
                continue
            v = A[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if abs(v) > 0.7 else INK)
    labels = [_short(c) + (" (target)" if c == config.PRIMARY_TARGET else "") for c in order]
    ax.set_xticks(range(n), labels, rotation=45, ha="right")
    ax.set_yticks(range(n), labels)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label("correlation", color=INK2)
    ax.set_title("Lower triangle: Pearson r   |   upper triangle: Spearman rho")
    return _save(fig, "02_correlation_heatmap.png",
                 f"Matched complete-case sample, n = {len(M):,} (all 12 non-NMHC columns). Order: average-linkage clustering on 1 - |r|. "
                 "C6H6 vs S2: Spearman 1.00 (sensor-derived). Predictor-target r is signal, not collinearity.")


# --------------------------------------------------------------------------- #
# 03 VIF, condition indices, VDPs
# --------------------------------------------------------------------------- #


def fig03_vif_ci(diag: dict[str, Any]) -> Path:
    prim = diag["designs"]["primary"]
    red = diag["designs"]["redundancy_c6h6"]
    fig = plt.figure(figsize=(14, 5.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 0.8, 1.35], wspace=0.42)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.86, bottom=0.2)

    ax = fig.add_subplot(gs[0])
    feats = list(red["vif"].index)
    y = np.arange(len(feats))[::-1]
    v_p = prim["vif"]["vif"].reindex(feats)
    v_r = red["vif"]["vif"]
    ax.barh(y + 0.19, v_p.fillna(0), height=0.36, color=SLOTS[0], label=f"primary (n = {prim['n']:,})")
    ax.barh(y - 0.19, v_r, height=0.36, color=SLOTS[1], label=f"+ C6H6 sensor-derived (n = {red['n']:,})")
    ax.axvline(config.VIF_RULE_OF_THUMB, color=INK2, linewidth=0.8)
    ax.text(config.VIF_RULE_OF_THUMB + 0.8, len(feats) - 0.45, "VIF = 10", fontsize=7.5, color=INK2)
    for yy, v in zip(y - 0.19, v_r, strict=True):
        if v > 30:
            ax.text(v + 1, yy, f"{v:.1f}", va="center", fontsize=7.5)
    ax.set_yticks(y, [_short(f) for f in feats])
    ax.set_xlabel("VIF (with intercept)")
    ax.set_title("Variance inflation factors")
    ax.legend(loc="center right")
    _style(ax, grid="x")

    ax = fig.add_subplot(gs[1])
    variants = [("raw_with_intercept", "raw\n+ intercept"), ("unit_length_with_intercept", "unit-length\n+ intercept"),
                ("centered_unit_length_no_intercept", "centred\nunit-length")]
    for i, (k, lab) in enumerate(variants):
        ci = np.asarray(prim["bkw"][k]["condition_indices"])
        ax.scatter(np.full(len(ci), i), ci, s=38, color=SLOTS[0], edgecolor="white", linewidth=1.2, zorder=3)
        ax.text(i + 0.12, ci.max() * 1.08, f"{ci.max():,.1f}", fontsize=7.5, va="bottom")
    ax.set_yscale("log")
    for level, name in ((config.BKW_CI_MODERATE, "moderate"), (config.BKW_CI_STRONG, "strong")):
        ax.axhline(level, color=INK2, linewidth=0.8)
        ax.text(0.5, level * 1.08, f"{level:.0f} ({name})", fontsize=7.5, color=INK2, ha="center")
    ax.set_xticks(range(3), [v[1] for v in variants])
    ax.set_xlim(-0.4, 2.6)
    ax.set_ylabel("condition index (log scale)")
    ax.set_title(f"BKW condition indices (primary, n = {prim['n']:,})")
    _style(ax)

    ax = fig.add_subplot(gs[2])
    vdp = prim["bkw"]["unit_length_with_intercept"]["vdp"].iloc[::-1]
    names = [c for c in vdp.columns if c not in ("singular_value", "condition_index")]
    V = vdp[names].to_numpy()
    im = ax.imshow(V, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    for i in range(V.shape[0]):
        for j in range(V.shape[1]):
            if V[i, j] >= config.BKW_VDP_SECONDARY:
                ax.text(j, i, f"{V[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if V[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(names)), [_short(n) for n in names], rotation=45, ha="right")
    ax.set_yticks(range(V.shape[0]), [f"CI {c:.1f}" for c in vdp["condition_index"]])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label("variance-decomposition proportion", color=INK2)
    ax.set_title("VDPs, unit-length + intercept (values >= 0.30 shown)")
    return _save(fig, "03_vif_and_condition_indices.png",
                 "Strong dependencies (CI > 30, >= 2 VDP > 0.5): CI 43.0 T-RH-AH; CI 64.4 const-S3-S4. CI 46.6 S1-S2 is a competing "
                 "dependency (S2 split 0.477 / 0.440). Raw-scale indices reflect units, not dependence. Lines: Belsley thresholds 10 and 30.")


# --------------------------------------------------------------------------- #
# 04 Residual diagnostics
# --------------------------------------------------------------------------- #


def fig04_residuals(df: pd.DataFrame, diag: dict[str, Any]) -> Path:
    X, y = data_prep.design_dataset(df, "primary")
    fit = diagnostics.ols_diagnostic_fit(X, y)
    e, yhat = fit.resid, fit.fittedvalues
    ts = diag["time_series"]["primary"]["ols_residuals"]
    het = diag["time_series"]["primary"]["ols_residual_heteroscedasticity"]
    n = len(e)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.6))
    fig.subplots_adjust(left=0.06, right=0.98, top=0.92, bottom=0.12, hspace=0.45, wspace=0.28)

    ax = axes[0, 0]
    ax.scatter(e.index, e, s=1.2, color=SLOTS[0], alpha=0.35, linewidth=0)
    ax.axhline(0, color=AXIS, linewidth=0.8)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    ax.set_ylabel("residual (mg/m$^3$)")
    ax.set_title("OLS residuals over time")
    _style(ax)

    ax = axes[0, 1]
    lags = np.arange(0, config.ACF_MAX_LAG + 1)
    pp = pd.DataFrame(ts["acf_pair_pearson"])["r"].to_numpy()
    sr = np.asarray(ts["acf_gap_aware"])
    band = 1.96 / np.sqrt(n)
    ax.axhspan(-band, band, color=MID, linewidth=0)
    ax.plot(lags[1:], pp[1:], color=SLOTS[0], label="pair-Pearson (own n_k)")
    ax.plot(lags[1:], sr[1:], color=SLOTS[1], label="sum-ratio (attenuated)")
    ax.axhline(0, color=AXIS, linewidth=0.8)
    for L in (24, 48, 72):
        ax.annotate(f"{pp[L]:.2f}", (L, pp[L]), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7.5)
    ax.annotate("lag 58: zero-crossing of the\ndaily cycle, not decorrelation", (58, pp[58]), xytext=(54, 0.31), textcoords="data",
                fontsize=7.5, ha="center", arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.7})
    ax.set_xticks([0, 12, 24, 36, 48, 60, 72])
    ax.set_xlabel("lag (hours)")
    ax.set_title("Residual ACF (gap-aware)")
    ax.legend(loc="upper right")
    _style(ax)

    ax = axes[0, 2]
    pacf = np.asarray(ts["pacf_gap_aware"])
    ax.axhspan(-band, band, color=MID, linewidth=0)
    ax.vlines(lags[1:], 0, pacf[1:], color=SLOTS[0], linewidth=1.4)
    ax.axhline(0, color=AXIS, linewidth=0.8)
    ax.set_xticks([0, 12, 24, 36, 48, 60, 72])
    ax.set_xlabel("lag (hours)")
    ax.set_title("Residual PACF (Durbin-Levinson on sum-ratio ACF)")
    _style(ax)

    ax = axes[1, 0]
    ax.scatter(yhat, e, s=1.5, color=SLOTS[0], alpha=0.3, linewidth=0)
    ax.axhline(0, color=AXIS, linewidth=0.8)
    ax.set_xlabel("fitted CO (mg/m$^3$)")
    ax.set_ylabel("residual (mg/m$^3$)")
    ax.set_title("Residual vs fitted")
    _style(ax)

    ax = axes[1, 1]
    (osm, osr), (slope, icpt, _) = stats.probplot(e.to_numpy(), dist="norm")
    ax.scatter(osm, osr, s=2, color=SLOTS[0], alpha=0.4, linewidth=0)
    ax.plot(osm, slope * osm + icpt, color=INK2, linewidth=0.9)
    ax.set_xlabel("theoretical normal quantile")
    ax.set_ylabel("ordered residual")
    ax.set_title("Normal Q-Q")
    _style(ax)

    ax = axes[1, 2]
    m = pd.DataFrame(het["monthly_residual_std"]).reset_index()
    x = np.arange(len(m))
    partial = m["month"].isin(het["excluded_partial_months"])
    ax.bar(x[~partial], m["resid_std"][~partial], color=SLOTS[0], width=0.72, label="complete month")
    ax.bar(x[partial], m["resid_std"][partial], color=BLUE_RAMP[2], width=0.72, label="partial month")
    ax.set_xticks(x, [pd.Period(s).strftime("%b\n%y") for s in m["month"]], fontsize=7)
    ax.set_ylabel("residual SD (mg/m$^3$)")
    ax.set_title(f"Monthly residual SD (max/min complete = {het['full_months_max_min_ratio']:.2f}x)")
    ax.legend(loc="upper left")
    _style(ax)

    dw = ts["durbin_watson_gap_aware"]["dw"]
    bp = het["breusch_pagan"]
    return _save(fig, "04_residual_diagnostics.png",
                 f"In-sample OLS on the primary design, n = {n:,}. Durbin-Watson (gap-aware) = {dw:.3f}; Ljung-Box p ~ 0 at lags 1-48; "
                 f"Breusch-Pagan LM = {bp['lm']:.1f}. Shaded band: 95% white-noise limits. Residuals are autocorrelated AND heteroscedastic.")


# --------------------------------------------------------------------------- #
# 05 Ridge trace and CV
# --------------------------------------------------------------------------- #


def _is_benchmark(name: str) -> bool:
    """Marker for the fixed variance-reduction reference level (not a data-driven alpha)."""
    return name.startswith("25%")


def _alpha_markers(ax: plt.Axes, markers: dict[str, float], ymax_frac: float = 0.97) -> None:
    for name, a in markers.items():
        ax.axvline(a, color=SLOTS[7] if _is_benchmark(name) else INK2, linewidth=0.7, zorder=1)


def fig05_ridge(mod: dict[str, Any], ev: dict[str, Any]) -> Path:
    rd = mod["ridge_full_sample"]
    alphas = config.ALPHA_GRID
    keep = (alphas >= 1e-2) & (alphas <= 1e6)
    path = np.asarray(rd["path"])[keep]
    a = alphas[keep]
    markers = ev["tradeoff_markers"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.0), gridspec_kw={"width_ratios": [1.5, 1, 1]})
    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.21, wspace=0.3)

    ax = axes[0]
    for j, f in enumerate(rd["features"]):
        ax.plot(a, path[:, j], color=SLOTS[j], label=_short(f))
    _alpha_markers(ax, markers)
    ax.axhline(0, color=AXIS, linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("alpha (sklearn units, log scale)")
    ax.set_ylabel("standardised coefficient")
    ax.set_title("Ridge trace (n = %s)" % f"{rd['n']:,}")
    ax.legend(ncol=2, loc="upper right")
    a_bench = next(v for k, v in markers.items() if _is_benchmark(k))
    ymin = path.min() - 0.22
    ax.set_ylim(ymin, path.max() + 0.08)
    lo = min(v for k, v in markers.items() if not _is_benchmark(k))
    hi = max(v for k, v in markers.items() if not _is_benchmark(k))
    ax.text(0.012, ymin + 0.04, f"data-driven\nalphas {lo:.2f}-{hi:.2f}", fontsize=7.5, color=INK, va="bottom")
    ax.text(a_bench * 1.25, ymin + 0.04, f"alpha = {a_bench:.1f}:\n25% trace reduction", fontsize=7.5, color=INK, va="bottom")
    _style(ax)

    ax = axes[1]
    inner = rd["inner_ts_cv"]
    ax.plot(alphas, inner["cv_rmse"], color=SLOTS[0], label="inner TS-CV RMSE (gap 24)")
    ax.scatter([inner["best_alpha"]], [np.min(inner["cv_rmse"])], s=40, color=SLOTS[0], edgecolor="white", linewidth=1.2, zorder=3)
    ax.annotate(f"min at alpha = {inner['best_alpha']:.2f}", (inner["best_alpha"], np.min(inner["cv_rmse"])), xytext=(-6, 12),
                textcoords="offset points", fontsize=7.5, ha="right")
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 1e7)
    ax.set_xlabel("alpha (log scale)")
    ax.set_ylabel("RMSE (mg/m$^3$)")
    ax.set_title("Inner time-series CV over the full grid")
    _style(ax)

    ax = axes[2]
    ax.plot(alphas, rd["effective_df"], color=SLOTS[0])
    _alpha_markers(ax, markers)
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 1e7)
    ax.set_xlabel("alpha (log scale)")
    ax.set_ylabel("effective degrees of freedom")
    ax.set_title("df(alpha) = sum d_j^2 / (d_j^2 + alpha)")
    _style(ax)
    txt = ", ".join(f"{k.replace('Ridge-', '')} {v:.2f}" for k, v in markers.items() if not _is_benchmark(k))
    return _save(fig, "05_ridge_trace_and_cv.png",
                 f"Grey verticals: data-driven alphas ({txt}); red vertical: alpha = {a_bench:.1f} for a 25% analytical trace reduction. "
                 "Grid 1e-4 to 1e7 (221 points); no optimum touches a boundary.")


# --------------------------------------------------------------------------- #
# 06 PCR scree and CV
# --------------------------------------------------------------------------- #


def fig06_pcr(mod: dict[str, Any]) -> Path:
    pc = mod["pcr_full_sample"]
    comp = pc["components"]
    k = comp["component"].to_numpy()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.2, wspace=0.3)

    ax = axes[0]
    ax.bar(k, 100 * comp["variance_share"], color=SLOTS[0], width=0.7, label="share of predictor variance")
    ax.plot(k, 100 * comp["cumulative_variance_share"], color=SLOTS[1], marker="o", markersize=5, label="cumulative")
    ax.set_xticks(k, [f"PC{i}" for i in k])
    ax.set_ylabel("% of standardised predictor variance")
    ax.set_title("Scree")
    ax.legend(loc="center right")
    _style(ax)

    ax = axes[1]
    ax.bar(k, comp["r2_contribution"], color=SLOTS[0], width=0.7)
    j = 6
    ax.annotate(f"PC7: {100 * comp['variance_share'].iloc[j]:.2f}% of variance,\nR$^2$ {comp['r2_contribution'].iloc[j]:.4f}",
                (k[j], comp["r2_contribution"].iloc[j]), xytext=(-60, 40), textcoords="offset points", fontsize=7.5,
                arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.7})
    ax.set_xticks(k, [f"PC{i}" for i in k])
    ax.set_ylabel("R$^2$ contributed (corr$^2$ with CO)")
    ax.set_title("Jolliffe check: target relevance per PC")
    _style(ax)

    ax = axes[2]
    inner = pc["inner_ts_cv"]
    ax.plot(inner["k_grid"], inner["cv_rmse"], color=SLOTS[0], marker="o", markersize=5)
    best = int(np.argmin(inner["cv_rmse"]))
    ax.annotate(f"chosen k = {inner['best_k']}", (inner["k_grid"][best], inner["cv_rmse"][best]), xytext=(-70, 10),
                textcoords="offset points", fontsize=7.5)
    ax.set_xticks(inner["k_grid"])
    ax.set_xlabel("number of components k")
    ax.set_ylabel("inner TS-CV RMSE (mg/m$^3$)")
    ax.set_title("Inner time-series CV over k (gap 24)")
    _style(ax)
    return _save(fig, "06_pcr_scree_and_cv.png",
                 f"Primary design, n = {pc['n']:,}. Inner CV is non-monotone in k and selects k = {pc['k']} (= OLS) on the full sample; "
                 "a low-variance PC (PC7) carries more R^2 than PC5 and PC6 together.")


# --------------------------------------------------------------------------- #
# 07 Model comparison
# --------------------------------------------------------------------------- #


def fig07_models(ev: dict[str, Any]) -> Path:
    schemes = [("timeseries_gap_0", "TS gap 0"), ("timeseries_gap_24", "TS gap 24 (primary)"),
               ("timeseries_gap_72", "TS gap 72"), ("random_kfold_LEAKY", "random 5-fold (LEAKY)")]
    models_ = list(MODEL_COLORS)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), gridspec_kw={"width_ratios": [1.2, 1.2, 1]})
    fig.subplots_adjust(left=0.05, right=0.98, top=0.83, bottom=0.25, wspace=0.28)
    x = np.arange(len(models_))
    for ax, metric, lab in ((axes[0], "r2", "R$^2$ (test)"), (axes[1], "rmse", "RMSE (mg/m$^3$)")):
        for i, (key, name) in enumerate(schemes):
            s = ev["outer_cv"][key]["summary"].set_index("model").reindex(models_)
            off = (i - 1.5) * 0.17
            ax.errorbar(x + off, s[f"{metric}_mean"], yerr=s[f"{metric}_std"], fmt="o", markersize=5, color=SLOTS[i],
                        ecolor=SLOTS[i], elinewidth=1, capsize=0, label=name)
        ax.set_xticks(x, [m.replace("Ridge-", "Ridge\n").replace("PCR-", "PCR\n") for m in models_])
        ax.set_ylabel(lab + "  mean +/- SD over 5 folds")
        _style(ax)
    axes[0].set_title("Test R$^2$ by model and split scheme")
    axes[1].set_title("Test RMSE by model and split scheme")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper left", bbox_to_anchor=(0.05, 0.995), ncol=4)

    ax = axes[2]
    pf = ev["outer_cv"]["timeseries_gap_24"]["per_fold"]
    for name in ("OLS", "Ridge-TSCV", "PCR-TSCV"):
        d = pf[pf.model == name]
        ax.plot(d["fold"], d["r2"], color=MODEL_COLORS[name], marker="o", markersize=5, label=name)
    ax.set_xticks(range(5), [f"fold {i}\nn_test {int(n)}" for i, n in enumerate(pf[pf.model == 'OLS']['n_test'])], fontsize=7.5)
    ax.set_ylabel("test R$^2$")
    ax.set_title("Fold-by-fold R$^2$ (gap 24)")
    ax.legend(loc="lower right")
    _style(ax)
    n = ev["n"]
    return _save(fig, "07_model_comparison_cv.png",
                 f"Primary design, n = {n:,}; 5 expanding-window folds of 1,224 test rows. Random 5-fold shuffles neighbouring hours into "
                 "train and test and is shown only to quantify leakage. Fold-to-fold spread dwarfs between-model differences.")


# --------------------------------------------------------------------------- #
# 08 Variance vs bias trade-off
# --------------------------------------------------------------------------- #


def fig08_tradeoff(ev: dict[str, Any]) -> Path:
    an = ev["analytical_variance"]["curve"]
    bc = ev["bootstrap"]["calendar_day"]["alpha_curve"].sort_values("alpha")
    oc = ev["tradeoff_outer_cv"].sort_values("alpha")
    markers = ev["tradeoff_markers"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.2, wspace=0.25)

    ax = axes[0]
    ax.plot(an["alpha"], an["trace_reduction_pct"], color=SLOTS[0], label="analytical (i.i.d. algebra)")
    grid_mask = bc["alpha"].isin(config.TRADEOFF_ALPHA_GRID)
    ax.plot(bc["alpha"][grid_mask], bc["boot_trace_reduction_pct"][grid_mask], color=SLOTS[1], label="calendar-day bootstrap (B = 1000)")
    ax.axhline(100 * config.VARIANCE_REDUCTION_BENCHMARK, color=SLOTS[7], linewidth=0.8)
    ax.text(1.2e-2, 100 * config.VARIANCE_REDUCTION_BENCHMARK + 1.5, "25% reference", fontsize=7.5)
    names = sorted(markers, key=lambda k: markers[k])
    e = np.asarray(ev["analytical_variance"]["eigenvalues_ZtZ"], dtype=float)
    for i, nm in enumerate(names):
        a = markers[nm]
        r = 100 * (1 - np.sum(e / (e + a) ** 2) / np.sum(1 / e))
        bench = _is_benchmark(nm)
        ax.scatter([a], [r], s=38, color=SLOTS[7] if bench else SLOTS[0], edgecolor="white", linewidth=1.2, zorder=4)
        dy = -18 if bench else (14, 25, 36, 47, 66)[i % 5]  # the last step clears the 25% line
        lab = f"alpha = {a:.1f} gives {r:.0f}%" if bench else f"{nm.replace('Ridge-', '')} ({r:.2f}%)"
        ax.annotate(lab, (a, r), xytext=(8 if bench else -30, dy),
                    textcoords="offset points", fontsize=7.2,
                    arrowprops=None if bench else {"arrowstyle": "-", "color": AXIS, "lw": 0.6})
    ax.set_xscale("log")
    ax.set_xlabel("alpha (sklearn units, log scale)")
    ax.set_ylabel("reduction in trace of coefficient variance vs OLS (%)")
    ax.set_title("How much variance does ridge remove?")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.93))
    _style(ax)

    ax = axes[1]
    m = bc.merge(oc, on="alpha")
    mg = m[m["alpha"].isin(config.TRADEOFF_ALPHA_GRID)]
    ax.plot(mg["boot_trace_reduction_pct"], mg["outer_cv_rmse_mean"], color=SLOTS[0], marker="o", markersize=3)
    lines = [f"{'alpha source':<14}{'alpha':>8}{'boot var red.':>15}{'RMSE':>8}{'R2':>8}"]
    for nm in names:
        row = m.loc[(m["alpha"] - markers[nm]).abs().idxmin()]
        bench = _is_benchmark(nm)
        ax.scatter([row["boot_trace_reduction_pct"]], [row["outer_cv_rmse_mean"]], s=40,
                   color=SLOTS[7] if bench else SLOTS[1], edgecolor="white", linewidth=1.2, zorder=4)
        label = "25% analytic" if bench else nm.replace("Ridge-", "")
        lines.append(f"{label:<14}{markers[nm]:>8.2f}{row['boot_trace_reduction_pct']:>14.2f}%"
                     f"{row['outer_cv_rmse_mean']:>8.4f}{row['outer_cv_r2_mean']:>8.4f}")
        if bench:
            ax.annotate(f"alpha = {markers[nm]:.1f}", (row["boot_trace_reduction_pct"], row["outer_cv_rmse_mean"]),
                        xytext=(0, 14), textcoords="offset points", fontsize=7.5, ha="center")
    ols = m.loc[m["alpha"].idxmin()]
    lines.append(f"{'~OLS (a=0.01)':<14}{ols['alpha']:>8.2f}{ols['boot_trace_reduction_pct']:>14.2f}%"
                 f"{ols['outer_cv_rmse_mean']:>8.4f}{ols['outer_cv_r2_mean']:>8.4f}")
    ax.text(0.03, 0.95, "\n".join(lines), transform=ax.transAxes, va="top", ha="left", fontsize=7.4, family="monospace",
            bbox={"boxstyle": "round,pad=0.5", "facecolor": "white", "edgecolor": GRID})
    ax.set_xlabel("bootstrap trace-variance reduction vs OLS (%)")
    ax.set_ylabel("outer-CV RMSE, gap 24 (mg/m$^3$, mean of 5 folds)")
    ax.set_title("Variance removed vs out-of-sample error (fixed alpha path)")
    _style(ax)
    return _save(fig, "08_variance_bias_tradeoff.png",
                 f"Primary design, n = {ev['n']:,}. Analytical curve assumes i.i.d. errors (invalid for inference here). The alpha path on the right "
                 "is evaluated at fixed alphas for illustration only; no alpha is selected from test folds.")


# --------------------------------------------------------------------------- #
# 09 Regime stress-test extension
# --------------------------------------------------------------------------- #


def fig09_regimes(ev: dict[str, Any]) -> Path:
    ext = ev["regime_extension"]
    regs = list(ext["regimes"].values())
    n_folds = config.OUTER_N_SPLITS
    # The first three slots separate under every CVD type for all pairs (blue vs violet, the OLS and
    # PCR hues of Figure 07, do not); marker shape repeats the identity.
    colors = dict(zip(config.EXTENSION_MODELS, SLOTS[:3], strict=True))
    markers = dict(zip(config.EXTENSION_MODELS, ("o", "s", "^"), strict=True))
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.0), gridspec_kw={"width_ratios": [2.1, 1]})
    fig.subplots_adjust(left=0.05, right=0.985, top=0.86, bottom=0.2, wspace=0.16)

    ax = axes[0]
    step = n_folds + 1  # one empty slot between regimes
    for i, r in enumerate(regs):
        x = i * step + np.arange(n_folds)
        for m in config.EXTENSION_MODELS:
            d = r["per_fold"][r["per_fold"].model == m].sort_values("fold")
            ax.plot(x, d["r2"], color=colors[m], marker=markers[m], markersize=6.5, markeredgecolor="white",
                    markeredgewidth=0.8, label=m if i == 0 else None)
        if i:
            ax.axvline(i * step - 1, color=GRID, linewidth=0.8)
        ax.text(x.mean(), 1.0, f"p = {r['p']}", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=9, fontweight="bold")
    last = regs[-1]["per_fold"].pivot(index="fold", columns="model", values="r2")
    x0 = (len(regs) - 1) * step
    ax.annotate(f"p = {regs[-1]['p']}, fold 0: OLS collapses\nto R$^2$ {last.loc[0, 'OLS']:.4f} (Ridge {last.loc[0, 'Ridge-TSCV']:.4f},\nPCR {last.loc[0, 'PCR-TSCV']:.4f})",
                (x0, last.loc[0, "OLS"]), xytext=(-18, 6), textcoords="offset points", fontsize=8.5, ha="right", va="center",
                arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.7})
    ax.set_xticks([i * step + f for i in range(len(regs)) for f in range(n_folds)], [str(f) for _ in regs for f in range(n_folds)])
    for i, r in enumerate(regs):
        ax.text(i * step + (n_folds - 1) / 2, -0.085, r["label"], transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8, color=INK2)
    ax.set_xlabel("outer fold (0 = earliest) within each regime", labelpad=20)
    ax.set_ylabel("test R$^2$")
    ax.set_title("Fold-by-fold out-of-sample R$^2$", pad=20)
    ax.legend(loc="lower left", ncol=1)
    _style(ax)

    ax = axes[1]
    x = np.arange(len(regs))
    for off, key, color, lab in ((-0.2, "analytical_trace_reduction_pct", AXIS, "analytical (i.i.d. algebra)"),
                                 (0.2, "bootstrap_trace_reduction_pct", SLOTS[6], f"calendar-day bootstrap (B = {ext['bootstrap_info']['B']})")):
        v = [r["variance"][key] for r in regs]
        ax.bar(x + off, v, width=0.37, color=color, label=lab)
        for xx, vv in zip(x + off, v, strict=True):
            ax.text(xx, vv + 1.2, f"{vv:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, [f"p = {r['p']}\nalpha {r['variance']['alpha_median_outer']:.4g}" for r in regs])
    ax.set_ylim(0, 120)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("reduction in coefficient-variance trace, Ridge vs OLS (%)")
    ax.set_title("Variance removed at the median outer alpha", pad=20)
    ax.legend(loc="upper left")
    _style(ax)
    return _save(fig, "09_regime_comparison_extension.png",
                 f"Same n = {ext['n']:,} rows and gap-{ext['gap_rows']} expanding folds in every regime; p = 8 is the untouched primary design. Secondary, exploratory "
                 "analysis. Left: a point is one test fold;\nwhere PCR keeps every component it equals OLS and covers its marker. Right: full-sample descriptive uncertainty with a frozen transform and fixed alpha.")


# --------------------------------------------------------------------------- #


def make_all(df: pd.DataFrame, diag: dict[str, Any], mod: dict[str, Any], ev: dict[str, Any]) -> list[Path]:
    return [
        fig01_missingness(df),
        fig02_correlation(df),
        fig03_vif_ci(diag),
        fig04_residuals(df, diag),
        fig05_ridge(mod, ev),
        fig06_pcr(mod),
        fig07_models(ev),
        fig08_tradeoff(ev),
        fig09_regimes(ev),
    ]
