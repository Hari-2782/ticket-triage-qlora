"""Compare A0, A1, and B evaluation JSON files and generate a portfolio-ready Markdown A/B report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.metrics import bootstrap_diff_ci, mcnemar_exact_p


def _pct(val: Any) -> str:
    if val is None:
        return "—"
    return f"{float(val) * 100:.1f}%"


def _num(val: Any, suffix: str = "") -> str:
    if val is None:
        return "—"
    return f"{val}{suffix}"


def render_ab_report(
    results: dict[str, dict[str, Any]],
    out_path: Path,
) -> str:
    arms = [a for a in ("A0", "A1", "B") if a in results]
    if not arms:
        raise ValueError("No arm results found.")

    lines: list[str] = [
        "# A/B Evaluation Report: Prompting vs. QLoRA Fine-Tuning",
        "",
        f"Test set size: **n = {results[arms[0]]['n']}** (frozen, stratified across clean / ambiguous / adversarial / OOD).",
        "",
        "## 1. Aggregate Scorecard",
        "",
        "| Metric | " + " | ".join(arms) + " |",
        "| :--- | " + " | ".join([":---:"] * len(arms)) + " |",
    ]

    metric_rows = [
        ("JSON Valid Rate", "json_valid_rate", _pct),
        ("Strict Raw JSON (no fences)", "strict_raw_json_rate", _pct),
        ("Schema Valid Rate", "schema_valid_rate", _pct),
        ("Exact Match Rate", "exact_match_rate", _pct),
        ("Category Macro F1", "category_macro_f1", _pct),
        ("Severity Macro F1", "severity_macro_f1", _pct),
        ("Product Area Macro F1", "product_area_macro_f1", _pct),
        ("Escalation Macro F1", "escalation_macro_f1", _pct),
        ("Entity Extraction F1", "entity_f1", _pct),
        ("Missing Info F1", "missing_info_f1", _pct),
        ("Avg Prompt Tokens", "avg_prompt_tokens", lambda v: _num(v)),
        ("Avg Completion Tokens", "avg_completion_tokens", lambda v: _num(v)),
        ("Median Latency (ms)", "median_latency_ms", lambda v: _num(v, " ms")),
    ]
    for label, key, fmt in metric_rows:
        vals = [fmt(results[a]["summary"].get(key)) for a in arms]
        lines.append(f"| {label} | " + " | ".join(vals) + " |")

    # Statistical significance: B vs A1 (or B vs A0)
    if "B" in results and "A1" in results:
        a1_flags = results["A1"]["exact_match_flags"]
        b_flags = results["B"]["exact_match_flags"]
        mc = mcnemar_exact_p(a1_flags, b_flags)
        ci = bootstrap_diff_ci([float(x) for x in a1_flags], [float(x) for x in b_flags])
        lines.extend(
            [
                "",
                "## 2. Statistical Significance (B vs. Fair Prompt Baseline A1)",
                "",
                f"- **Exact-match delta (B − A1):** `{ci['mean_diff_b_minus_a']:+.4f}` "
                f"(95% bootstrap CI: `[{ci['ci_95_low']:+.4f}, {ci['ci_95_high']:+.4f}]`)",
                f"- **McNemar's exact test:** `B only = {mc['b_only']}`, `A1 only = {mc['a_only']}`, "
                f"`p = {mc['p_value']}`",
            ]
        )

    # Per-slice breakdown
    all_slices = sorted({s for a in arms for s in results[a]["per_slice"].keys()})
    lines.extend(
        [
            "",
            "## 3. Per-Slice Breakdown (Where Fine-Tuning Won vs. Did Not)",
            "",
            "| Slice | n | " + " | ".join(f"{a} Exact Match" for a in arms) + " | " + " | ".join(f"{a} Severity Acc" for a in arms) + " |",
            "| :--- | :---: | " + " | ".join([":---:"] * (2 * len(arms))) + " |",
        ]
    )
    for slc in all_slices:
        n_slc = results[arms[0]]["per_slice"].get(slc, {}).get("count", 0)
        ems = [_pct(results[a]["per_slice"].get(slc, {}).get("exact_match_rate")) for a in arms]
        sevs = [_pct(results[a]["per_slice"].get(slc, {}).get("severity_acc")) for a in arms]
        lines.append(f"| `{slc}` | {n_slc} | " + " | ".join(ems) + " | " + " | ".join(sevs) + " |")

    lines.extend(
        [
            "",
            "## 4. Takeaway Notes (Fill After Colab Run)",
            "",
            "- **Where fine-tuning (B) outperformed prompting (A1):** _e.g., strict raw JSON, adversarial prompt-injection resistance, token reduction._",
            "- **Where prompting (A1) tied or outperformed fine-tuning (B):** _e.g., `ood` slice with unseen entities/terminology._",
            "- **Next iteration:** _document data fixes or rank/LR changes logged in MLflow._",
            "",
        ]
    )

    report = "\n".join(lines)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Markdown A/B report from eval result JSONs.")
    parser.add_argument("--a0", type=Path, help="Path to A0 eval JSON")
    parser.add_argument("--a1", type=Path, help="Path to A1 eval JSON")
    parser.add_argument("--b", type=Path, help="Path to B eval JSON")
    parser.add_argument("--out", type=Path, default=Path("reports/ab_report.md"))
    args = parser.parse_args()

    loaded: dict[str, dict[str, Any]] = {}
    for arm, path in (("A0", args.a0), ("A1", args.a1), ("B", args.b)):
        if path and path.exists():
            loaded[arm] = json.loads(path.read_text(encoding="utf-8"))
    if not loaded:
        raise SystemExit("No existing eval JSON files supplied.")
    render_ab_report(loaded, args.out)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
