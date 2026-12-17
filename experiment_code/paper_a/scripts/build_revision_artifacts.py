"""Render manuscript values and tables from the immutable revision evidence."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper_a"
ANALYSIS = ROOT / "results/full_500/stats_dual_score_v2/analysis.json"
BACKING = ROOT / "results/full_500/backing_survival_v1/summary.json"
SENSITIVITY = ROOT / "results/full_500/cache_sensitivity_v1/analysis.json"


def score_ci(row: dict) -> str:
    lo, hi = row["accuracy_qid_bootstrap_ci95"]
    return f"{row['accuracy_expected_seed']:.3f} $[{lo:.3f},{hi:.3f}]$"


def delta_ci(point: float, ci: list[float], scale: float = 1) -> str:
    return f"{point * scale:+.3f} $[{ci[0] * scale:+.3f},{ci[1] * scale:+.3f}]$"


def tabular(headers: str, columns: str, rows: list[str], caption: str, label: str) -> str:
    return "\n".join([
        "% GENERATED from versioned evidence by scripts/build_revision_artifacts.py",
        r"\begin{table*}[t]", r"\centering", r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}", f"\\begin{{tabular}}{{{columns}}}",
        r"\toprule", headers + " " + chr(92) * 2, r"\midrule", *rows,
        r"\bottomrule", r"\end{tabular}", "\\caption{" + caption + "}",
        "\\label{" + label + "}", r"\end{table*}", "",
    ])


def rendered_outputs() -> dict[Path, str]:
    data = json.loads(ANALYSIS.read_text())
    scores = data["scores"]
    primary = scores["co_check"]
    secondary = scores["judge_only"]
    assert data["primary_metric"] == "co_check"
    values: dict[str, str] = {}
    for name, metric in (("Primary", primary), ("Secondary", secondary)):
        for suffix, budget in (("A", 0.75), ("B", 0.5)):
            for prefix, method in (("Sf", "safe_first"), ("Random", "random"), ("Freq", "freq"), ("Bm", "bm25")):
                values[f"{name}{prefix}{suffix}"] = f"{metric['methods'][f'{method}@{budget}']['accuracy_expected_seed']:.3f}"
            paired = metric["safe_first_vs_random"][str(budget)]
            values[f"{name}Delta{suffix}"] = f"{paired['safe_first_minus_random']:.3f}"
            values[f"{name}Delta{suffix}PP"] = f"{100 * paired['safe_first_minus_random']:.1f}"
            for end, x in zip(("Lo", "Hi"), paired["paired_qid_bootstrap_ci95"]):
                values[f"{name}Delta{suffix}{end}"] = f"{x:.3f}"
                values[f"{name}Delta{suffix}{end}PP"] = f"{100 * x:.1f}"
            for tag, method in (("Did", "freq"), ("SfDid", "safe_first")):
                row = metric["excess_did"][f"{method}@{budget}"]
                values[f"{name}{tag}{suffix}"] = f"{row['excess_did']:.3f}"
                for end, x in zip(("Lo", "Hi"), row["stratified_qid_bootstrap_ci95"]):
                    values[f"{name}{tag}{suffix}{end}"] = f"{x:.3f}"
            gap = metric["methods"][f"bm25@{budget}"]["accuracy_expected_seed"] - metric["methods"][f"safe_first@{budget}"]["accuracy_expected_seed"]
            values[f"{name}BmGap{suffix}PP"] = f"{100 * gap:.1f}"
        for tag, key in (("Allstore", "allstore@1.0"), ("Summary", "session_summary@1.0")):
            values[f"{name}{tag}"] = f"{metric['methods'][key]['accuracy_expected_seed']:.3f}"
        summary = metric["session_summary_vs_safe_first_75"]
        values[f"{name}SummaryDelta"] = f"{summary['left_minus_right']:.3f}"
        for end, x in zip(("Lo", "Hi"), summary["paired_qid_bootstrap_ci95"]):
            values[f"{name}SummaryDelta{end}"] = f"{x:.3f}"

    rows = []
    configurations = [
        ("All-store", "allstore", 1.0),
        ("Safe-first", "safe_first", .75), ("Random", "random", .75), ("Frequency", "freq", .75),
        ("Safe-first", "safe_first", .5), ("Random", "random", .5), ("Frequency", "freq", .5),
        ("BM25 (query-aware)", "bm25", .75), ("BM25 (query-aware)", "bm25", .5),
        (r"Session-summary$^{\dagger}$", "session_summary", 1.0),
    ]
    for label, mode, budget in configurations:
        if mode == "bm25" and budget == .75:
            rows.append(r"\midrule")
        key = f"{mode}@{budget}"
        a, b = primary["methods"][key], secondary["methods"][key]
        retain = "--" if mode == "session_summary" else f"{budget * 100:.0f}\\%"
        if mode == "safe_first":
            label = r"\textbf{Safe-first}"
        rows.append(f"{label} & {retain} & {score_ci(a)} & {score_ci(b)} & {a['n_questions']} / {a['n_runs']} " + r"\\")
    rows += [r"\midrule", r"Full context (diagnostic) & all history & -- & 0.902 $[0.872,0.926]$ & 470 / 470 \\"]
    main_table = tabular(
        r"Method & Entries retained & Primary: co-check (95\% CI) & Secondary: judge-only (95\% CI) & Qids / runs",
        "llrrr", rows,
        r"\textbf{Two scoring channels on the frozen LongMemEval matrix.} "
        r"Repeated seeds are averaged within question before question bootstrap. "
        r"Primary co-check follows Eq.~\ref{eq:co-check}; full context has only a judge-only anchor and its published interval. "
        r"Method rows use available runs; paired contrasts require complete seeds. "
        r"BM25 observes the query. $^{\dagger}$Session-summary changes the representation and has construction omissions "
        r"(Section~\ref{sec:summary-boundary}); neither is a same-protocol policy ranking. "
        r"Realized lengths are reported separately in Table~\ref{tab:token-audit}.", "tab:main-results")

    group_rows = []
    for label, metric in (("Co-check", primary), ("Judge-only", secondary)):
        for budget in (.75, .5):
            for group in ("low", "high"):
                g = metric["frequency_vs_random_by_group"][str(budget)][group]
                diff = delta_ci(g["left_minus_right"], g["paired_qid_bootstrap_ci95"])
                group_rows.append(f"{label} & {budget * 100:.0f}\\% & {group} & {g['left_mean']:.3f} & {g['right_mean']:.3f} & {diff} & {g['n_questions_complete_pair']} " + r"\\")
    group_table = tabular(
        r"Score & Retain & Group & Frequency & Random & Paired difference (95\% CI) & Qids",
        "lllrrrr", group_rows,
        r"\textbf{Frequency-minus-random changes within aligned groups.} "
        r"Both means in each row use the same complete question set. "
        r"Group intervals are post-hoc, unadjusted diagnostics. "
        r"At 50\% retention the high group gains more; the low-group interval includes zero. "
        r"At 75\%, the low-group difference is negative even though the high-minus-low contrast is imprecise.", "tab:group-effects")

    outputs = {PAPER / "tables/main_results.tex": main_table, PAPER / "tables/group_effects.tex": group_table}
    if BACKING.exists():
        audit = json.loads(BACKING.read_text())
        for suffix, budget in (("A", .75), ("B", .5)):
            item = audit["structural_by_config"][f"safe_first@{budget}"]["deleted_store_only_basis"]
            values[f"BasisDeleted{suffix}"] = f"{item['n']:,}"
            values[f"BasisNone{suffix}"] = f"{item['none']:,}"
            values[f"BasisNonePct{suffix}"] = f"{100 * item['none'] / item['n']:.3f}"
        token_rows = []
        for key, item in audit["token_accounting"].items():
            mode, budget_string = key.split("@")
            if mode not in {"safe_first", "random", "freq", "allstore", "session_summary"}:
                continue
            d = item["answerable_470"]
            labels = {"safe_first": "Safe-first", "random": "Random", "freq": "Frequency", "allstore": "All-store", "session_summary": "Session-summary"}
            retain = "--" if mode == "session_summary" else f"{100 * float(budget_string):.0f}\\%"
            token_rows.append(f"{labels[mode]} & {retain} & {d['text_only_tokens']['median']:,.1f} & {d['rendered_tokens']['median']:,.1f} & {d['rendered_ratio_to_allstore']['mean']:.3f} " + r"\\")
        outputs[PAPER / "tables/token_audit.tex"] = tabular(
            "Method & Retain & Text-only median & Rendered median & Mean rendered ratio",
            "llrrr", token_rows,
            r"\textbf{Local token accounting on the 470 answerable stores.} "
            r"All counts use \texttt{o200k\_base}. Text-only sums individual memory-text counts; rendered contexts include timestamps, bullets, and separators. "
            r"Ratios use each question's all-store rendered length; QA prompt and response tokens are excluded. "
            r"Distributions pool store--seed contexts (1,410 for three-seed methods, 470 otherwise). "
            r"These are realized lengths of the frozen policy, not exact-token-matched experiments. "
            r"BM25 was not remeasured in this structural audit.", "tab:token-audit")
    if SENSITIVITY.exists():
        subset = json.loads(SENSITIVITY.read_text())["scores"]
        sensitivity_rows = []
        for label, key in (("Co-check", "co_check"), ("Judge-only", "judge_only")):
            for budget in (.75, .5):
                full = scores[key]["safe_first_vs_random"][str(budget)]
                part = subset[key]["safe_first_vs_random"][str(budget)]
                f = delta_ci(full["safe_first_minus_random"], full["paired_qid_bootstrap_ci95"])
                g = delta_ci(part["safe_first_minus_random"], part["paired_qid_bootstrap_ci95"])
                sensitivity_rows.append(f"{label} & SF--random, {100 * budget:.0f}\\% & {f} & {g} & {full['n_questions_complete_pair']} / {part['n_questions_complete_pair']} " + r"\\")
            for budget in (.75, .5):
                full = scores[key]["excess_did"][f"freq@{budget}"]
                part = subset[key]["excess_did"][f"freq@{budget}"]
                f = delta_ci(full["excess_did"], full["stratified_qid_bootstrap_ci95"])
                g = delta_ci(part["excess_did"], part["stratified_qid_bootstrap_ci95"])
                ns = f"{full['n_low']}+{full['n_high']} / {part['n_low']}+{part['n_high']}"
                sensitivity_rows.append(f"{label} & Freq. gap, {100 * budget:.0f}\\% & {f} & {g} & {ns} " + r"\\")
        outputs[PAPER / "tables/cache_sensitivity.tex"] = tabular(
            r"Score & Contrast & Full frozen (95\% CI) & Excluded stores (95\% CI) & Qids: full / subset",
            "llrrr", sensitivity_rows,
            r"\textbf{Post-hoc cache-lineage sensitivity.} The exclusion union includes every store associated with any malformed sidecar "
            r"and is fixed without QA outcomes. All methods, budgets, and seeds use the same exclusions. "
            r"Gap rows give low+high group counts; SF denotes safe-first. Positive subset policy differences do not validate a corrected B2 implementation.",
            "tab:cache-sensitivity")
    outputs[PAPER / "results_values.tex"] = "% GENERATED; primary=co_check, secondary=judge_only.\n" + "\n".join(
        f"\\newcommand{{\\{key}}}{{{value}}}" for key, value in sorted(values.items())) + "\n"
    return outputs


def main() -> None:
    if not BACKING.exists() or not SENSITIVITY.exists():
        raise SystemExit("Missing backing audit or sensitivity; do not generate a partial final manuscript.")
    for path, content in rendered_outputs().items():
        path.write_text(content)
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
