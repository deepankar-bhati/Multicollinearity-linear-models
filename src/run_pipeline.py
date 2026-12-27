"""Single entry point: audit -> diagnostics -> models -> evaluation -> metrics -> figures.

    python -m src.run_pipeline

Writes results/{data_audit,diagnostics,models,metrics}.json, results/summary.md
and docs/images/01..09 PNGs, and prints every results table.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from collections.abc import Sequence
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import scipy
import sklearn
import statsmodels

from src import config, data_prep, diagnostics, evaluate, models, plots

R2, ERR = config.DECIMALS["r2"], config.DECIMALS["rmse"]


# --------------------------------------------------------------------------- #
# metrics.json
# --------------------------------------------------------------------------- #


def _boot_table(boot: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for scheme, b in boot.items():
        for model, s in b["summaries"].items():
            rows.append({"scheme": scheme, "model": model, "trace_var": s["trace_var"],
                         "trace_reduction_vs_ols_pct": s["trace_reduction_vs_ols_pct"], "max_var": s["max_var"]})
    return pd.DataFrame(rows)


def _sign_flip_table(boot: dict[str, Any], scheme: str = "calendar_day") -> pd.DataFrame:
    frames = []
    for model, s in boot[scheme]["summaries"].items():
        f = s["per_feature"].copy()
        f.insert(0, "model", model)
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def build_metrics(ev: dict[str, Any], mod: dict[str, Any]) -> dict[str, Any]:
    gap = config.DEFAULT_GAP_ROWS
    primary = ev["outer_cv"][f"timeseries_gap_{gap}"]
    a_bench = ev["analytical_variance"]["alpha_for_25pct"]
    oc = ev["tradeoff_outer_cv"]
    at_bench = oc.loc[(oc["alpha"] - a_bench).abs().idxmin()]
    ols_row = primary["summary"].set_index("model").loc["OLS"]
    return {
        "meta": {
            "seed": config.SEED,
            "python": sys.version.split()[0], "platform": platform.platform(),
            "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
                         "statsmodels": statsmodels.__version__, "scikit-learn": sklearn.__version__,
                         "matplotlib": matplotlib.__version__},
            "design": "primary", "n": ev["n"], "outer_splits": config.OUTER_N_SPLITS, "inner_splits": config.INNER_N_SPLITS,
            "default_gap_rows": gap, "gap_ablation_rows": list(config.GAP_ABLATION_ROWS),
            "gap_counts": "ROWS (sklearn TimeSeriesSplit); realised clock separation in outer_cv.*.fold_report",
            "alpha_units": "sklearn Ridge alpha on standardised X (ddof=0); alpha = n * k (correlation form)",
            "decimals": config.DECIMALS,
            "fig_dpi": config.FIG_DPI,
            "alpha_grid": {"min": float(config.ALPHA_GRID[0]), "max": float(config.ALPHA_GRID[-1]), "n": int(len(config.ALPHA_GRID))},
            "acf_max_lag": config.ACF_MAX_LAG,
            "stationary_nominal_blocks_h": list(config.STATIONARY_MEAN_BLOCKS),
            "variance_reduction_benchmark": config.VARIANCE_REDUCTION_BENCHMARK,
            "bootstrap_contract": {
                "sample": "full primary sample (n = 7,344)",
                "scaler": "FROZEN at the full-sample StandardScaler; every replicate on identical Z coordinates",
                "alpha_k": "FIXED at full-sample values (isolates estimation variance); HKB/LW also re-estimated per replicate for comparison",
                "B": config.BOOTSTRAP_B,
                "primary_scheme": "calendar_day",
                "not_done": "re-running inner TS-CV per replicate (resampled days have no chronological order; ~1000x cost)",
            },
        },
        "headline": {
            "primary_gap24_summary": primary["summary"],
            "paired_comparisons_gap24": ev["paired_comparisons_gap24"],
            "leakage_inflation_r2": ev["leakage_inflation"],
            "analytical_variance_table": ev["analytical_variance"]["table"],
            "alpha_for_25pct_trace_reduction": a_bench,
            "outer_cv_at_alpha_25pct": {"rmse_mean": float(at_bench["outer_cv_rmse_mean"]), "r2_mean": float(at_bench["outer_cv_r2_mean"]),
                                         "ols_rmse_mean": float(ols_row["rmse_mean"]), "ols_r2_mean": float(ols_row["r2_mean"])},
            "min_eigenvalue_ZtZ": ev["analytical_variance"]["min_eigenvalue_ZtZ"],
            "min_singular_value_Z": ev["analytical_variance"]["min_singular_value_Z"],
            "bootstrap_trace_reduction": _boot_table(ev["bootstrap"]),
            "bootstrap_scheme_info": {k: v["info"] for k, v in ev["bootstrap"].items()},
            "reestimated_alpha_distribution": {k: v["reestimated_alpha_distribution"] for k, v in ev["bootstrap"].items()},
        },
        "outer_cv": ev["outer_cv"],
        "designs": ev["designs"],
        "full_sample_models": ev["full_sample_models"],
        "sign_flips": {
            "bootstrap_calendar_day": _sign_flip_table(ev["bootstrap"], "calendar_day"),
            "bootstrap_all_schemes": {k: _sign_flip_table(ev["bootstrap"], k) for k in ev["bootstrap"]},
            "outer_folds_gap24": ev["fold_sign_flips_gap24"],
            "marginal_vs_ols_sign": ev["marginal_vs_ols_sign"],
        },
        "analytical_variance": ev["analytical_variance"],
        "tradeoff_outer_cv": ev["tradeoff_outer_cv"],
        "bootstrap_alpha_curve_calendar_day": ev["bootstrap"]["calendar_day"]["alpha_curve"],
        "model_refs": {"ols_se_lags": mod["ols_se"]["lags"], "andrews": mod["ols_se"]["andrews"]},
        "supplementary": ev["supplementary"],
        "regime_extension": ev["regime_extension"],
    }


# --------------------------------------------------------------------------- #
# Printing
# --------------------------------------------------------------------------- #


def _fmt_summary(s: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({
        "model": s["model"],
        "folds": s["n_folds"],
        "n_train": s["n_train_min"].astype(str) + "-" + s["n_train_max"].astype(str),
        "n_test": s["n_test_total"],
        "R2": [f"{m:.{R2}f} ± {d:.{R2}f}" for m, d in zip(s["r2_mean"], s["r2_std"], strict=True)],
        "RMSE": [f"{m:.{ERR}f} ± {d:.{ERR}f}" for m, d in zip(s["rmse_mean"], s["rmse_std"], strict=True)],
        "MAE": [f"{m:.{ERR}f} ± {d:.{ERR}f}" for m, d in zip(s["mae_mean"], s["mae_std"], strict=True)],
        "alpha_med": [("-" if pd.isna(a) or a == 0 else f"{a:.4g}") for a in s["alpha_median"]],
        "k": s["k_values"].replace("", "-"),
    })
    return out


def _md(df: pd.DataFrame) -> str:
    def cell(v: Any) -> str:
        return str(v).replace("|", r"\|")  # a bare pipe would start a new column

    cols = list(df.columns)
    lines = ["| " + " | ".join(cell(c) for c in cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(cell(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def _report_extension(ext: dict[str, Any], section: Any) -> None:
    """Tables of the regime stress-test extension."""
    regs = ext["regimes"]

    def pm(m: float, s: float) -> str:
        return f"{m:.4f} ± {s:.4f}"

    rows = []
    for r in regs.values():
        for _, s in r["summary"].iterrows():
            rows.append({"p": r["p"], "regime": r["label"], "model": s["model"], "R2": pm(s["r2_mean"], s["r2_std"]),
                         "median R2": f"{s['r2_median']:.{R2}f}", "RMSE": pm(s["rmse_mean"], s["rmse_std"]), "MAE": pm(s["mae_mean"], s["mae_std"]),
                         "alpha per fold": s["alpha_values"] or "-", "k per fold": s["k_values"] or "-"})
    section("Regime stress-test extension: out-of-sample performance (gap=24, identical rows and folds)", pd.DataFrame(rows),
            f"n = {ext['n']:,}. SECONDARY and exploratory: regimes were specified after the primary results were known and are scored "
            "on the same outer folds. Both scalers, the polynomial expansion, alpha and k are refitted inside every training block.")
    folds = pd.DataFrame([{"p": r["p"], "model": m, **{f"fold {int(f)}": f"{v:.{R2}f}" for f, v in
                           r["per_fold"][r["per_fold"].model == m].set_index("fold")["r2"].items()}}
                          for r in regs.values() for m in config.EXTENSION_MODELS])
    section("Regime extension: fold-by-fold R2", folds)
    section("Regime extension: collinearity and ridge variance reduction (full sample)", pd.DataFrame([{
        "p": r["p"], "max VIF": f"{r['max_vif']:.2f} ({r['max_vif_feature']})", "max CI unit-length + intercept": f"{r['max_ci_unit_length_with_intercept']:.1f}",
        "max CI z-score": f"{r['max_ci_zscore']:.2f}", "median outer alpha": f"{r['variance']['alpha_median_outer']:.4g}",
        "df": f"{r['variance']['df']:.2f}", "analytical trace red. %": f"{r['variance']['analytical_trace_reduction_pct']:.2f}",
        "bootstrap trace red. %": f"{r['variance']['bootstrap_trace_reduction_pct']:.2f}",
        "Ridge - OLS mean R2": f"{r['ridge_minus_ols']['mean_diff']:+.{R2}f}", "Ridge - OLS median R2": f"{r['ridge_minus_ols_median_r2']:+.{R2}f}",
        "OLS - baseline OLS mean R2": f"{r['ols_minus_baseline_ols']['mean_diff']:+.{R2}f}"} for r in regs.values()]),
            f"Every regime (p = 8 included) is evaluated at its median OUTER-fold alpha; the primary variance table uses full-sample alphas. "
            f"Bootstrap: B = {ext['bootstrap_info']['B']} calendar-day resamples, frozen transform, fixed alpha: descriptive full-sample uncertainty.")
    q = ext["quadratic_ablation"]
    section("Regime extension: one squared predictor at a time + sin/cos(24h), OLS (gap=24)", pd.DataFrame({
        "squared feature": q["squared_feature"], "p": q["p"], "R2": [pm(m, s) for m, s in zip(q["r2_mean"], q["r2_std"], strict=True)],
        "median R2": q["r2_median"].map(lambda v: f"{v:.{R2}f}"), "RMSE": q["rmse_mean"].map(lambda v: f"{v:.{ERR}f}"),
        "delta vs harmonic only": q["delta_r2_vs_harmonic_only"].map(lambda v: f"{v:+.{R2}f}"), "folds improved": q["n_folds_improved"],
        "fold 0 R2": q["r2_folds"].map(lambda v: f"{v[0]:.{R2}f}")}),
            "Descriptive only: no regime was selected from this table.")
    z = ext["p48_fold0"]
    t = z["top5_max_abs_z"].copy()
    t["max_abs_z"] = t["max_abs_z"].map(lambda v: f"{v:.2f}")
    section("Regime extension: p = 48 fold 0 extrapolation", t,
            f"Train {z['train_start']:%Y-%m-%d} to {z['train_end']:%Y-%m-%d} (n = {z['n_train']:,}), test {z['test_start']:%Y-%m-%d} to "
            f"{z['test_end']:%Y-%m-%d} (n = {z['n_test']:,}). ||b_OLS|| = {z['beta_norm_ols']:.4f}, ||b_Ridge|| = {z['beta_norm_ridge']:.4f} "
            f"(alpha = {z['alpha']:.4g}). {z['n_test_rows_extreme']} test rows ({100 * z['share_test_rows_extreme']:.1f}%) have some |Z| > "
            f"{z['extreme_z_threshold']:.0f} and carry {100 * z['share_ols_excess_sse_from_extreme_rows']:.1f}% of the OLS excess squared error over ridge.\n"
            f"Ridge - OLS R2: fold 0 {z['delta_fold0']:+.{R2}f}, mean of folds 1-4 {z['delta_folds1to4_mean']:+.{R2}f}; "
            f"fold 0 share of the total gain = {100 * z['share_of_total_gain_from_fold0']:.1f}%.")


def report(ev: dict[str, Any], metrics: dict[str, Any]) -> str:
    """Print every results table and return the same content as markdown."""
    md: list[str] = ["# Results summary (generated by `python -m src.run_pipeline`)", ""]

    def section(title: str, table: pd.DataFrame | None = None, note: str | None = None) -> None:
        print("\n" + "=" * 110 + f"\n{title}\n" + "=" * 110)
        md.append(f"## {title}\n")
        if note:
            print(note)
            md.append(note + "\n")
        if table is not None:
            print(table.to_string(index=False))
            md.append(_md(table) + "\n")

    for key, title in (("timeseries_gap_24", "Outer CV - TimeSeriesSplit gap=24 rows (PRIMARY)"),
                       ("timeseries_gap_0", "Outer CV - TimeSeriesSplit gap=0 rows (ablation)"),
                       ("timeseries_gap_72", "Outer CV - TimeSeriesSplit gap=72 rows (ablation)"),
                       ("random_kfold_LEAKY", "Outer CV - random shuffled 5-fold (LEAKY BASELINE, not a valid estimate)")):
        cv = ev["outer_cv"][key]
        note = f"design = primary, n = {ev['n']:,}; mean ± SD across folds (ddof = 1)"
        if "fold_report" in cv:
            fr = cv["fold_report"]
            note += "; clock separation train->test per fold (h): " + ", ".join(f"{v:.0f}" for v in fr["clock_gap_hours"])
        section(title, _fmt_summary(cv["summary"]), note)

    pf = ev["outer_cv"]["timeseries_gap_24"]["per_fold"].copy()
    pf_print = pf[["fold", "model", "n_train", "n_test", "r2", "rmse", "mae", "alpha", "k", "df"]].copy()
    for c in ("r2",):
        pf_print[c] = pf_print[c].map(lambda v: f"{v:.{R2}f}")
    for c in ("rmse", "mae"):
        pf_print[c] = pf_print[c].map(lambda v: f"{v:.{ERR}f}")
    pf_print["alpha"] = pf_print["alpha"].map(lambda v: "-" if v is None or pd.isna(v) or v == 0 else f"{v:.4g}")
    pf_print["k"] = pf_print["k"].map(lambda v: "-" if v is None or pd.isna(v) else str(int(v)))
    pf_print["df"] = pf_print["df"].map(lambda v: f"{v:.3f}")
    section("Fold-by-fold, gap=24 (primary)", pf_print)

    pc = pd.DataFrame([{k: v for k, v in d.items() if k != "diffs"} for d in ev["paired_comparisons_gap24"]])
    pc_print = pd.DataFrame({
        "A": pc["a"], "B": pc["b"], "folds": pc["n_folds"],
        "mean dR2 (A-B)": pc["mean_diff"].map(lambda v: f"{v:+.{R2}f}"),
        "SD of diff": pc["sd_diff"].map(lambda v: f"{v:.{R2}f}"),
        "paired t": pc["t"].map(lambda v: f"{v:.2f}"), "p": pc["p_two_sided"].map(lambda v: f"{v:.3f}"),
        "fold SD A": pc["fold_sd_a"].map(lambda v: f"{v:.{R2}f}"), "fold SD B": pc["fold_sd_b"].map(lambda v: f"{v:.{R2}f}"),
        "|mean diff| > fold SD?": pc["abs_mean_diff_exceeds_fold_sd"],
    })
    section("Does the R2 gap exceed fold-to-fold dispersion? (gap=24, paired over 5 folds)", pc_print)

    li = pd.DataFrame([{"model": m, "R2 TS gap24": f"{v['r2_timeseries_gap24']:.{R2}f}", "R2 random K-fold": f"{v['r2_random_kfold']:.{R2}f}",
                        "inflation": f"{v['r2_random_kfold'] - v['r2_timeseries_gap24']:+.{R2}f}"} for m, v in ev["leakage_inflation"].items()])
    section("Leakage inflation: random K-fold vs chronological (mean R2 over 5 folds)", li)

    rows = []
    for name, d in ev["designs"].items():
        s = d["summary"].set_index("model")
        for m in ("OLS", "Ridge-TSCV", "PCR-TSCV"):
            r = s.loc[m]
            rows.append({"design": name, "target": d["target"], "n": d["n"], "model": m,
                         "R2": f"{r['r2_mean']:.{R2}f} ± {r['r2_std']:.{R2}f}",
                         "RMSE": f"{r['rmse_mean']:.{ERR}f} ± {r['rmse_std']:.{ERR}f}",
                         "alpha_med": "-" if pd.isna(r["alpha_median"]) or r["alpha_median"] == 0 else f"{r['alpha_median']:.4g}",
                         "k": r["k_values"] or "-"})
    p = ev["outer_cv"]["timeseries_gap_24"]["summary"].set_index("model")
    for m in ("OLS", "Ridge-TSCV", "PCR-TSCV"):
        r = p.loc[m]
        rows.insert(0, {"design": "primary", "target": config.PRIMARY_TARGET, "n": ev["n"], "model": m,
                        "R2": f"{r['r2_mean']:.{R2}f} ± {r['r2_std']:.{R2}f}", "RMSE": f"{r['rmse_mean']:.{ERR}f} ± {r['rmse_std']:.{ERR}f}",
                        "alpha_med": "-" if r["alpha_median"] == 0 or pd.isna(r["alpha_median"]) else f"{r['alpha_median']:.4g}",
                        "k": r["k_values"] or "-"})
    section("Secondary designs (gap=24; each on its declared sample; compare analyser designs only with primary_matched)",
            pd.DataFrame(rows), "NOx target RMSE is in ppb (not comparable with CO in mg/m3). primary vs redundancy_c6h6 use the same 7,344 rows.")

    av = ev["analytical_variance"]
    t = av["table"]
    av_print = pd.DataFrame({
        "alpha source": t["label"], "alpha": t["alpha"].map(lambda v: f"{v:.4f}"), "df": t["df"].map(lambda v: f"{v:.4f}"),
        "trace red. %": t["trace_reduction_pct"].map(lambda v: f"{v:.3f}"),
        "max-diag red. %": t["max_diag_reduction_pct"].map(lambda v: f"{v:.3f}"),
        "log det ratio": t["log_det_ratio"].map(lambda v: f"{v:.4f}"),
        "VIF-analog mean": t["vif_analog_mean"].map(lambda v: f"{v:.3f}"), "VIF-analog max": t["vif_analog_max"].map(lambda v: f"{v:.3f}"),
    })
    h = metrics["headline"]
    section("Analytical coefficient-variance reduction vs OLS (i.i.d. ALGEBRA - not valid for inference here)", av_print,
            f"n = {av['n']:,}; sigma2_hat = {av['sigma2']:.6f}; smallest eigenvalue of Z'Z = {av['min_eigenvalue_ZtZ']:.1f} "
            f"(smallest singular value of Z = {av['min_singular_value_Z']:.2f}); OLS trace = {t['trace_ols'].iloc[0]:.6e}.\n"
            f"alpha for 25% trace reduction = {av['alpha_for_25pct']:.2f}; outer-CV (gap 24) at that alpha: RMSE "
            f"{h['outer_cv_at_alpha_25pct']['rmse_mean']:.{ERR}f}, R2 {h['outer_cv_at_alpha_25pct']['r2_mean']:.{R2}f} "
            f"(OLS: RMSE {h['outer_cv_at_alpha_25pct']['ols_rmse_mean']:.{ERR}f}, R2 {h['outer_cv_at_alpha_25pct']['ols_r2_mean']:.{R2}f}).")

    info = pd.DataFrame([{"scheme": k, **{kk: (f"{vv:.2f}" if isinstance(vv, float) else vv) for kk, vv in v["info"].items() if kk != "scheme"}}
                         for k, v in ev["bootstrap"].items()]).astype(object).fillna("-")
    section("Bootstrap schemes (B = 1000, seed 42, frozen scaler, fixed alpha/k)", info)

    bt = _boot_table(ev["bootstrap"])
    piv = bt.pivot(index="model", columns="scheme", values="trace_reduction_vs_ols_pct")
    order = [*evaluate.MODEL_ORDER, "Ridge-HKB (alpha re-estimated)", "Ridge-LW (alpha re-estimated)"]
    piv = piv.reindex(order)[list(ev["bootstrap"].keys())].map(lambda v: f"{v:.3f}").reset_index()
    section("Bootstrap trace(Var) reduction vs OLS, % (same replicates for every model)", piv)
    ra = pd.DataFrame([{"scheme": k, "which": w, **{kk: f"{vv:.4f}" for kk, vv in d.items()}}
                       for k, v in ev["bootstrap"].items() for w, d in v["reestimated_alpha_distribution"].items()])
    section("Re-estimated alpha per replicate (HKB / LW)", ra)

    sf = _sign_flip_table(ev["bootstrap"], "calendar_day")
    sfp = sf.pivot(index="feature", columns="model", values="sign_flip_rate").reindex(columns=order)
    sfp = sfp.map(lambda v: f"{v:.3f}").reset_index()
    section("Sign-flip rate across calendar-day bootstrap replicates (vs each model's full-sample sign)", sfp)
    ols_boot = sf[sf.model == "OLS"][["feature", "full_sample_coef", "boot_sd", "ci95_lo", "ci95_hi"]].copy()
    for c in ("full_sample_coef", "boot_sd", "ci95_lo", "ci95_hi"):
        ols_boot[c] = ols_boot[c].map(lambda v: f"{v:+.4f}")
    section("OLS standardised coefficients: calendar-day bootstrap SD and 95% percentile interval", ols_boot)

    ff = ev["fold_sign_flips_gap24"].pivot(index="feature", columns="model", values="fold_sign_flip_rate")
    ff = ff.reindex(columns=list(evaluate.MODEL_ORDER)).map(lambda v: f"{v:.2f}").reset_index()
    section("Sign-flip rate across the 5 outer folds (gap=24)", ff)
    ms = ev["marginal_vs_ols_sign"].copy()
    ms["marginal_r_with_target"] = ms["marginal_r_with_target"].map(lambda v: f"{v:+.4f}")
    ms["ols_coef_std"] = ms["ols_coef_std"].map(lambda v: f"{v:+.4f}")
    section("Marginal correlation with CO vs OLS coefficient sign (collinearity sign reversal)", ms)

    sup = ev["supplementary"]
    cb = sup["c6h6_basis_comparison"]
    cbt = cb["table"].copy()
    cbt["R2"] = [f"{m:.{R2}f} ± {s:.{R2}f}" for m, s in zip(cbt["r2_mean"], cbt["r2_std"], strict=True)]
    cbt["RMSE"] = [f"{m:.{ERR}f} ± {s:.{ERR}f}" for m, s in zip(cbt["rmse_mean"], cbt["rmse_std"], strict=True)]
    section("Supplementary: is C6H6 new signal or a nonlinear basis of S2? (identical gap-24 folds)",
            cbt[["design", "model", "n", "p", "R2", "RMSE"]],
            f"In-sample R2 of C6H6 on (S2, S2^2), n = {cb['n']:,}: {cb['c6h6_on_s2_and_s2sq_r2_in_sample']:.6f}")
    nx = sup["nox_fold_stats"]
    nf = nx["folds"].copy()
    for c in ("train_start", "train_end", "test_start", "test_end"):
        nf[c] = pd.to_datetime(nf[c]).dt.strftime("%Y-%m-%d")
    for c in ("train_mean", "train_sd", "test_mean", "test_sd", "ols_pred_mean", "ols_rmse", "ols_mae"):
        nf[c] = nf[c].map(lambda v: f"{v:.1f}")
    nf["ols_r2"] = nf["ols_r2"].map(lambda v: f"{v:.{R2}f}")
    section("Supplementary: NOx(GT) target by outer fold (gap 24; ppb)", nf,
            f"n = {nx['n']:,}; in-sample OLS R2 = {nx['ols_in_sample_r2']:.{R2}f}")
    for b in sup["pcr_fold_breakdown"]:
        tm = b["test_metrics_by_k"].copy()
        for c in ("r2",):
            tm[c] = tm[c].map(lambda v: f"{v:.{R2}f}")
        for c in ("rmse", "mae"):
            tm[c] = tm[c].map(lambda v: f"{v:.{ERR}f}")
        section(f"Supplementary: PCR fold {b['fold']} (0-based; n_train {b['n_train']:,}) chose k = {b['chosen_k']}: test metrics by k", tm,
                "inner-CV RMSE by k: " + ", ".join(f"k{k} {v:.4f}" for k, v in b["inner_cv_rmse_by_k"].items()))
        pt = b["training_pc_table"][["component", "variance_share", "r2_contribution", "test_corr2_with_target"]].copy()
        pt["variance_share"] = pt["variance_share"].map(lambda v: f"{100 * v:.2f}%")
        for c in ("r2_contribution", "test_corr2_with_target"):
            pt[c] = pt[c].map(lambda v: f"{v:.4f}")
        section(f"Supplementary: PCR fold {b['fold']} training-fold components vs test target", pt)
    _report_extension(ev["regime_extension"], section)
    return "\n".join(md) + "\n"


# --------------------------------------------------------------------------- #


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reproduce every table, JSON and figure.")
    parser.parse_args(argv)
    t0 = time.perf_counter()
    df = data_prep.load_clean()

    print("[1/6] data audit")
    data_prep.write_audit(data_prep.run_audit())
    print("[2/6] diagnostics")
    diag_raw = diagnostics.compute_diagnostics(df)
    diagnostics.write_diagnostics(diagnostics.run_diagnostics(diag_raw))
    print("[3/6] models")
    mod = models.run_models()
    models.write_models(mod)
    print("[4/6] evaluation + bootstrap")
    ev = evaluate.run_evaluation()
    metrics = build_metrics(ev, mod)
    config.METRICS_JSON.write_text(json.dumps(models._to_json(metrics), indent=2, ensure_ascii=True) + "\n",
                                   encoding="ascii", newline="\n")
    print("[5/6] figures")
    paths = plots.make_all(df, diag_raw, mod, ev)
    for p in paths:
        print("   ", p.relative_to(config.REPO_ROOT).as_posix())
    print("[6/6] tables")
    md = report(ev, metrics)
    config.SUMMARY_MD.write_text(md, encoding="utf-8", newline="\n")
    print(f"\nwrote results/metrics.json, results/summary.md; elapsed {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
