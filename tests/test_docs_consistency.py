"""Docs <-> results consistency: every number quoted in README.md must trace to
results/*.json (or a value derived from it), and key table rows must reproduce their
JSON rows exactly. The extension sections of docs/math_and_design.md are checked too.

Reads ONLY results/*.json, README.md and docs/math_and_design.md. It does not import
src/, does not touch the raw data and does not recompute anything. Regenerate the JSON
with ``python -m src.run_pipeline`` before editing the docs.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
JSON_NAMES = ("metrics", "diagnostics", "models", "data_audit")
DOCS = ("README.md",)

pytestmark = pytest.mark.skipif(
    not all((RESULTS / f"{n}.json").is_file() for n in JSON_NAMES),
    reason="results/*.json not generated (run python -m src.run_pipeline)",
)

# Integers that are structure, not results: figure ids, years, list numbering,
# p = 8 predictors, Windows 11, UCI dataset id, the original citation year.
STRUCTURAL = {"0", "1", "2", "3", "4", "5", "6", "7", "8", "01", "02", "03", "04", "05", "06", "07", "08", "09",
              "2004", "2005", "2008", "2026", "11", "360"}


@pytest.fixture(scope="module")
def J() -> dict:
    return {n: json.loads((RESULTS / f"{n}.json").read_text(encoding="ascii")) for n in JSON_NAMES}


def _add(allowed: set[str], v) -> None:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return
    a = abs(float(v))
    for d in range(7):
        allowed.add(f"{a:.{d}f}")


def _walk(o, allowed: set[str]) -> None:
    if isinstance(o, dict):
        for v in o.values():
            _walk(v, allowed)
    elif isinstance(o, list):
        for v in o:
            _walk(v, allowed)
    else:
        _add(allowed, o)


@pytest.fixture(scope="module")
def allowed(J) -> set[str]:
    M, D, MO, A = J["metrics"], J["diagnostics"], J["models"], J["data_audit"]
    out: set[str] = set()
    for obj in J.values():
        _walk(obj, out)
    # Derived quantities (each computed from JSON values only).
    iid = M["analytical_variance"]["table"][0]["trace_ols"]
    for r in M["headline"]["bootstrap_trace_reduction"]:
        if r["model"] == "OLS":
            _add(out, r["trace_var"] / iid)  # bootstrap / i.i.d. variance ratio
    for r in MO["ols_se"]["table"]:
        _add(out, r["coef"] / r["se_ols"])
        _add(out, r["coef"] / r["se_hac_clock_L42"])
        _add(out, r["se_hac_clock_L42"] / r["se_ols"])
    li = M["headline"]["leakage_inflation_r2"]["OLS"]
    _add(out, li["r2_random_kfold"] - li["r2_timeseries_gap24"])
    _add(out, 100 * next(r["frac_missing"] for r in A["missingness_summary"] if r["column"] == "NMHC(GT)"))
    _add(out, 100 * M["meta"]["variance_reduction_benchmark"])
    for b in M["supplementary"]["pcr_fold_breakdown"]:
        for r in b["training_pc_table"]:
            _add(out, 100 * r["variance_share"])
        ks = {r["k"]: r["r2"] for r in b["test_metrics_by_k"]}
        _add(out, ks[max(ks)] - ks[b["chosen_k"]])  # R^2 cost of dropping components
    cb = {(r["design"], r["model"]): r for r in M["supplementary"]["c6h6_basis_comparison"]["table"]}
    _add(out, cb[("+C6H6(GT)", "OLS")]["r2_mean"] - cb[("primary", "OLS")]["r2_mean"])
    _add(out, round(D["designs"]["primary"]["max_condition_index_by_variant"]["raw_with_intercept"], -3))
    f0 = M["regime_extension"]["p48_fold0"]
    for k in ("share_of_total_gain_from_fold0", "share_ols_excess_sse_from_extreme_rows", "share_test_rows_extreme"):
        _add(out, 100 * f0[k])
    out.add("44")  # degree-2 terms of 8 features: structure of the p = 48 design
    for s in M["headline"]["primary_gap24_summary"]:
        if s.get("k_values"):
            out.add(s["k_values"].replace(",", ""))
    return out


def _scrub(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.S)                 # fenced code
    text = re.sub(r"`[^`]*`", " ", text)                                # inline code
    text = re.sub(r"\]\([^)]*\)", "] ", text)                           # link targets
    text = re.sub(r"<https?://[^>]*>|https?://\S+", " ", text)          # urls
    text = re.sub(r"\b\d{4}-\d{2}-\d{2}( \d{2}:\d{2})?\b", " ", text)   # dates
    text = re.sub(r"\b\d{2}:\d{2}\b", " ", text)                        # clock times
    text = re.sub(r"\b\d+\.\d+\.\d+\b", " ", text)                      # versions
    text = re.sub(r"\b\d+(\.\d+)?e-?\d+\b", " ", text)                  # scientific (asserted separately)
    text = re.sub(r"CC BY \d\.\d", " ", text)
    text = re.sub(r"Copyright \(c\) \d{4}", " ", text)
    text = re.sub(r"^#+ \d+\.", "#", text, flags=re.M)                  # numbered headings
    return text


NUM = re.compile(r"(?<![\w.²])[−+\-]?\d[\d,]*(?:\.\d+)?")


@pytest.mark.parametrize("doc", DOCS)
def test_every_number_traces_to_results(doc, allowed):
    text = _scrub((ROOT / doc).read_text(encoding="utf-8"))
    unresolved = []
    for tok in NUM.findall(text):
        norm = tok.replace("−", "").replace("+", "").replace("-", "").replace(",", "")
        if norm in allowed or norm in STRUCTURAL:
            continue
        unresolved.append(tok)
    assert not unresolved, f"{doc}: numbers not traceable to results/*.json: {sorted(set(unresolved))}"


@pytest.fixture(scope="module")
def readme() -> str:
    return (ROOT / "README.md").read_text(encoding="utf-8")


def _pm(m: float, s: float, d: int = 4) -> str:
    return f"{m:.{d}f} ± {s:.{d}f}"


def test_readme_headline_facts(J, readme):
    M, A, MO = J["metrics"], J["data_audit"], J["models"]
    assert A["source"]["sha256"] in readme
    assert f"{M['meta']['n']:,}" in readme
    g = M["meta"]["alpha_grid"]
    assert f"1e{round(math.log10(g['min']))}" in readme and f"1e{round(math.log10(g['max']))}" in readme
    assert "1e-10" in readme
    assert f"{M['headline']['alpha_for_25pct_trace_reduction']:.2f}" in readme
    iid = M["analytical_variance"]["table"][0]["trace_ols"]
    boot = next(r["trace_var"] for r in M["headline"]["bootstrap_trace_reduction"]
                if r["model"] == "OLS" and r["scheme"] == "calendar_day")
    assert f"{boot / iid:.2f}×" in readme
    assert f"L = {MO['ols_se']['lags']['andrews']}" in readme
    assert f"{M['meta']['fig_dpi']} DPI" in readme


def test_math_doc_extension_numbers_trace_to_results(allowed):
    text = (ROOT / "docs" / "math_and_design.md").read_text(encoding="utf-8")
    qa = text[text.index("\n**11. ") : text.index("# Part C: detailed reference")]
    sec7 = text[text.index("## 7. Regime stress-test extension") :]
    qa = re.sub(r"\*\*1[12]\. ", "**", qa)  # question numbers
    toks = [t.replace("−", "").replace("+", "").replace("-", "").replace(",", "") for t in NUM.findall(_scrub(qa + sec7))]
    unresolved = sorted({t for t in toks if t not in allowed and t not in STRUCTURAL})
    assert not unresolved, f"math_and_design.md extension numbers not traceable to results/*.json: {unresolved}"


def test_readme_figures_exist(readme):
    figs = re.findall(r"\]\((docs/images/[^)]+\.png)\)", readme)
    assert len(figs) == 9 and all((ROOT / f).is_file() for f in figs)


def test_readme_model_rows(J, readme):
    for s in J["metrics"]["headline"]["primary_gap24_summary"]:
        row = (f"| {s['model']} | {s['n_train_min']:,}–{s['n_train_max']:,} | {_pm(s['r2_mean'], s['r2_std'])} | "
               f"{_pm(s['rmse_mean'], s['rmse_std'])} | {_pm(s['mae_mean'], s['mae_std'])} |")
        assert row in readme, f"model row mismatch: {s['model']}"


def test_readme_collinearity_rows(J, readme):
    labels = {"primary": "Primary", "primary_matched": "Primary, matched sample",
              "redundancy_c6h6": "+ C6H6 (sensor-derived redundancy)", "plus_analysers": "+ NOx, NO2 analysers",
              "all_non_nmhc_features": "All non-NMHC features", "secondary_nox_target": "NOx(GT) target (same X as primary)"}
    for k, lab in labels.items():
        d = J["diagnostics"]["designs"][k]
        ci = d["max_condition_index_by_variant"]
        row = (f"| {lab} | {d['n']:,} | {d['max_vif']:.2f} | {d['max_abs_pearson']:.4f} | {ci['raw_with_intercept']:,.1f} | "
               f"{ci['unit_length_with_intercept']:.1f} | {ci['centered_unit_length_no_intercept']:.2f} |")
        assert row in readme, f"collinearity row mismatch: {k}"


def test_readme_variance_rows(J, readme):
    M = J["metrics"]
    boot = {r["model"]: r["trace_reduction_vs_ols_pct"] for r in M["headline"]["bootstrap_trace_reduction"]
            if r["scheme"] == "calendar_day"}
    labels = {"Ridge-GCV": "GCV", "Ridge-HKB": "Hoerl–Kennard–Baldwin", "Ridge-LW": "Lawless–Wang",
              "Ridge-LOO": "LOO", "Ridge-TSCV": "Nested TS-CV"}
    for r in M["headline"]["analytical_variance_table"]:
        if r["label"] in labels:
            row = (f"| {labels[r['label']]} | {r['alpha']:.4f} | {r['df']:.4f} | {r['trace_reduction_pct']:.3f}% | "
                   f"{boot[r['label']]:.3f}% |")
            assert row in readme, f"variance row mismatch: {r['label']}"
    b = M["headline"]["analytical_variance_table"][-1]
    curve = M["bootstrap_alpha_curve_calendar_day"]
    boot_b = next(c["boot_trace_reduction_pct"] for c in curve if c["alpha"] == b["alpha"])
    assert (f"| α for a {100 * M['meta']['variance_reduction_benchmark']:.0f}% analytical reduction | {b['alpha']:.4f} | {b['df']:.4f} | "
            f"{b['trace_reduction_pct']:.3f}% | {boot_b:.2f}% |") in readme


def test_readme_design_rows(J, readme):
    M = J["metrics"]
    labels = {"redundancy_c6h6": "+ C6H6 (same rows as primary)", "primary_matched": "Primary, matched sample",
              "plus_analysers": "+ NOx, NO2 (matched)", "all_non_nmhc_features": "All non-NMHC features (matched)",
              "secondary_nox_target": "NOx(GT) target"}
    for k, lab in labels.items():
        s = {r["model"]: r for r in M["designs"][k]["summary"]}
        row = (f"| {lab} | {M['designs'][k]['n']:,} | {_pm(s['OLS']['r2_mean'], s['OLS']['r2_std'])} | "
               f"{_pm(s['Ridge-TSCV']['r2_mean'], s['Ridge-TSCV']['r2_std'])} | "
               f"{_pm(s['PCR-TSCV']['r2_mean'], s['PCR-TSCV']['r2_std'])} |")
        assert row in readme, f"design row mismatch: {k}"


def test_readme_c6h6_basis_rows(J, readme):
    cb = J["metrics"]["supplementary"]["c6h6_basis_comparison"]
    labels = {"primary": "Primary", "+C6H6(GT)": "+ C6H6", "+S2^2": "+ S2²", "+log(S2)": "+ log(S2)"}
    ols = {r["design"]: r for r in cb["table"] if r["model"] == "OLS"}
    for k, lab in labels.items():
        assert f"| {lab} | {ols[k]['r2_mean']:.4f} |" in readme, f"C6H6 basis row mismatch: {k}"
    assert f"{cb['c6h6_on_s2_and_s2sq_r2_in_sample']:.6f}" in readme


def _signed(v: float) -> str:
    return f"{v:+.4f}".replace("-", "−")


def test_readme_extension_performance_rows(J, readme):
    regimes = J["metrics"]["regime_extension"]["regimes"].values()
    assert [r["p"] for r in regimes] == [8, 11, 15, 48]
    for r in regimes:
        for s in r["summary"]:
            row = (f"| {r['p']} | {s['model']} | {_pm(s['r2_mean'], s['r2_std'])} | {s['r2_median']:.4f} | "
                   f"{_pm(s['rmse_mean'], s['rmse_std'])} | {_pm(s['mae_mean'], s['mae_std'])} |")
            assert row in readme, f"extension row mismatch: p = {r['p']}, {s['model']}"


def test_readme_extension_variance_rows(J, readme):
    for r in J["metrics"]["regime_extension"]["regimes"].values():
        v = r["variance"]
        row = (f"| {r['p']} | {r['max_vif']:,.2f} | {r['max_ci_unit_length_with_intercept']:.1f} | {r['max_ci_zscore']:.2f} | "
               f"{v['alpha_median_outer']:.2f} | {v['analytical_trace_reduction_pct']:.2f}% | {v['bootstrap_trace_reduction_pct']:.2f}% | "
               f"{_signed(r['ridge_minus_ols']['mean_diff'])} | {_signed(r['ridge_minus_ols_median_r2'])} |")
        assert row in readme, f"extension variance row mismatch: p = {r['p']}"


def test_readme_extension_claims_hold(J, readme):
    """The prose conclusions, not only the numbers, must follow from the JSON."""
    e = J["metrics"]["regime_extension"]
    r2 = {r["p"]: {s["model"]: s["r2_mean"] for s in r["summary"]} for r in e["regimes"].values()}
    assert max(r2[48].values()) < min([*r2[11].values(), *r2[15].values()])  # smaller designs still win
    z = e["p48_fold0"]
    assert f"{100 * z['share_of_total_gain_from_fold0']:.1f}%" in readme and z["delta_folds1to4_mean"] > 0
    for r in e["regimes"].values():
        d = r["ols_minus_baseline_ols"]["diffs"]
        if r["p"] in (11, 15):
            assert min(d) > 0 and max(d) == d[1] and d[1] > 0.5 * sum(d)  # every fold improves; over half from fold 1


def test_math_doc_ablation_rows(J):
    text = (ROOT / "docs" / "math_and_design.md").read_text(encoding="utf-8")
    for q in J["metrics"]["regime_extension"]["quadratic_ablation"]:
        if q["squared_feature"] == "none":
            row = f"| none (harmonic only) | {_pm(q['r2_mean'], q['r2_std'])} | – | – | {q['r2_folds'][0]:.4f} |"
        else:
            row = (f"| `{q['squared_feature']}`² | {_pm(q['r2_mean'], q['r2_std'])} | {_signed(q['delta_r2_vs_harmonic_only'])} | "
                   f"{q['n_folds_improved']} of 5 | {q['r2_folds'][0]:.4f} |")
        assert row in text, f"ablation row mismatch: {q['squared_feature']}"


@pytest.mark.parametrize("doc", ("README.md", "data/README.md", "docs/math_and_design.md", "results/summary.md"))
def test_markdown_tables_have_even_columns(doc):
    """GitHub shows a table as plain text when the header and the |---| line differ in width."""
    lines = (ROOT / doc).read_text(encoding="utf-8").splitlines()
    widths = [len(re.findall(r"(?<!\\)\|", line)) if line.startswith("|") else 0 for line in lines]
    uneven = [i for i in range(1, len(lines)) if widths[i - 1] and widths[i] and widths[i] != widths[i - 1]]
    assert any(widths) and uneven == [], f"{doc}: column count changes after line(s) {uneven}"
