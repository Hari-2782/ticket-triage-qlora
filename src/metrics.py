"""Deterministic A/B evaluation metrics, per-slice breakdown, bootstrap CI, and McNemar's test."""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from typing import Any

from src.schema import extract_json_object, validate_record


def _norm_str_set(items: list[str] | Any) -> set[str]:
    if not isinstance(items, list):
        return set()
    return {str(x).strip().lower() for x in items if str(x).strip()}


def set_f1(pred_items: list[str] | Any, gold_items: list[str] | Any) -> float:
    p = _norm_str_set(pred_items)
    g = _norm_str_set(gold_items)
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    inter = len(p & g)
    if inter == 0:
        return 0.0
    prec = inter / len(p)
    rec = inter / len(g)
    return 2 * prec * rec / (prec + rec)


def macro_f1(y_true: list[Any], y_pred: list[Any]) -> float:
    labels = sorted(set(y_true) | set(y_pred), key=lambda x: str(x))
    if not labels:
        return 0.0
    f1s: list[float] = []
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        denom = 2 * tp + fp + fn
        f1s.append(0.0 if denom == 0 else (2 * tp / denom))
    return sum(f1s) / len(f1s)


def mcnemar_exact_p(a_correct: list[bool], b_correct: list[bool]) -> dict[str, Any]:
    """Exact two-sided McNemar test on paired binary outcomes."""
    b_only = sum(1 for a, b in zip(a_correct, b_correct) if (not a) and b)
    a_only = sum(1 for a, b in zip(a_correct, b_correct) if a and (not b))
    n = a_only + b_only
    if n == 0:
        return {"a_only": 0, "b_only": 0, "n_discordant": 0, "p_value": 1.0}
    k = min(a_only, b_only)
    # Two-sided binomial tail with p=0.5
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) * (0.5 ** n)
    p_val = min(1.0, 2.0 * tail)
    return {"a_only": a_only, "b_only": b_only, "n_discordant": n, "p_value": round(p_val, 6)}


def bootstrap_diff_ci(
    a_scores: list[float],
    b_scores: list[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap 95% confidence interval for mean(B - A)."""
    assert len(a_scores) == len(b_scores) and len(a_scores) > 0
    rng = random.Random(seed)
    n = len(a_scores)
    diffs = [b - a for a, b in zip(a_scores, b_scores)]
    means = []
    for _ in range(n_boot):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot)]
    return {
        "mean_diff_b_minus_a": round(sum(diffs) / n, 4),
        "ci_95_low": round(lo, 4),
        "ci_95_high": round(hi, 4),
    }


def score_predictions(
    gold_rows: list[dict[str, Any]],
    pred_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Score predictions aligned by 'id' against gold test rows."""
    pred_map = {r["id"]: r for r in pred_rows}
    n = len(gold_rows)
    if n == 0:
        raise ValueError("gold_rows cannot be empty")

    json_valid = 0
    strict_raw_json = 0
    schema_valid = 0
    exact_match_flags: list[bool] = []
    entity_f1s: list[float] = []
    missing_f1s: list[float] = []
    latencies_ms: list[float] = []
    in_tokens: list[int] = []
    out_tokens: list[int] = []

    gold_cats, pred_cats = [], []
    gold_sevs, pred_sevs = [], []
    gold_areas, pred_areas = [], []
    gold_escs, pred_escs = [], []

    slice_stats: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    error_samples: list[dict[str, Any]] = []
    parse_issues: Counter[str] = Counter()

    for g in gold_rows:
        rid = g["id"]
        slc = g.get("slice", "clean")
        gt = g["target"]
        p_entry = pred_map.get(rid, {})
        raw_out = p_entry.get("raw_output", "")

        if "latency_ms" in p_entry and p_entry["latency_ms"] is not None:
            latencies_ms.append(float(p_entry["latency_ms"]))
        if "prompt_tokens" in p_entry and p_entry["prompt_tokens"] is not None:
            in_tokens.append(int(p_entry["prompt_tokens"]))
        if "completion_tokens" in p_entry and p_entry["completion_tokens"] is not None:
            out_tokens.append(int(p_entry["completion_tokens"]))

        parsed, issue = extract_json_object(raw_out)
        if issue:
            parse_issues[issue] += 1
        ok_json = parsed is not None
        ok_strict_raw = ok_json and issue is None
        errs = validate_record(parsed) if ok_json else ["json_parse_failed"]
        ok_schema = ok_json and len(errs) == 0

        if ok_json:
            json_valid += 1
        if ok_strict_raw:
            strict_raw_json += 1
        if ok_schema:
            schema_valid += 1

        if ok_schema:
            p_cat = parsed["category"]
            p_sev = parsed["severity"]
            p_area = parsed["product_area"]
            p_esc = parsed["requires_human_escalation"]
            ef1 = set_f1(parsed["affected_entities"], gt["affected_entities"])
            mf1 = set_f1(parsed["missing_info"], gt["missing_info"])
            em = (
                p_cat == gt["category"]
                and p_sev == gt["severity"]
                and p_area == gt["product_area"]
                and p_esc == gt["requires_human_escalation"]
                and _norm_str_set(parsed["affected_entities"]) == _norm_str_set(gt["affected_entities"])
                and _norm_str_set(parsed["missing_info"]) == _norm_str_set(gt["missing_info"])
            )
        else:
            p_cat = "__invalid__"
            p_sev = "__invalid__"
            p_area = "__invalid__"
            p_esc = "__invalid__"
            ef1 = 0.0
            mf1 = 0.0
            em = False

        gold_cats.append(gt["category"])
        pred_cats.append(p_cat)
        gold_sevs.append(gt["severity"])
        pred_sevs.append(p_sev)
        gold_areas.append(gt["product_area"])
        pred_areas.append(p_area)
        gold_escs.append(gt["requires_human_escalation"])
        pred_escs.append(p_esc)

        exact_match_flags.append(em)
        entity_f1s.append(ef1)
        missing_f1s.append(mf1)

        slice_stats[slc]["schema_valid"].append(1.0 if ok_schema else 0.0)
        slice_stats[slc]["exact_match"].append(1.0 if em else 0.0)
        slice_stats[slc]["category_acc"].append(1.0 if p_cat == gt["category"] else 0.0)
        slice_stats[slc]["severity_acc"].append(1.0 if p_sev == gt["severity"] else 0.0)
        slice_stats[slc]["entity_f1"].append(ef1)

        if not em and len(error_samples) < 12:
            error_samples.append(
                {
                    "id": rid,
                    "slice": slc,
                    "schema_errors": errs,
                    "gold": gt,
                    "pred": parsed if ok_json else raw_out[:240],
                }
            )

    def _avg(vals: list[float]) -> float:
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    lat_sorted = sorted(latencies_ms)
    median_lat = round(lat_sorted[len(lat_sorted) // 2], 1) if lat_sorted else None

    per_slice = {
        slc: {
            "count": len(vals["exact_match"]),
            "schema_valid_rate": _avg(vals["schema_valid"]),
            "exact_match_rate": _avg(vals["exact_match"]),
            "category_acc": _avg(vals["category_acc"]),
            "severity_acc": _avg(vals["severity_acc"]),
            "entity_f1": _avg(vals["entity_f1"]),
        }
        for slc, vals in sorted(slice_stats.items())
    }

    return {
        "n": n,
        "summary": {
            "json_valid_rate": round(json_valid / n, 4),
            "strict_raw_json_rate": round(strict_raw_json / n, 4),
            "schema_valid_rate": round(schema_valid / n, 4),
            "exact_match_rate": round(sum(exact_match_flags) / n, 4),
            "category_macro_f1": round(macro_f1(gold_cats, pred_cats), 4),
            "severity_macro_f1": round(macro_f1(gold_sevs, pred_sevs), 4),
            "product_area_macro_f1": round(macro_f1(gold_areas, pred_areas), 4),
            "escalation_macro_f1": round(macro_f1(gold_escs, pred_escs), 4),
            "entity_f1": _avg(entity_f1s),
            "missing_info_f1": _avg(missing_f1s),
            "median_latency_ms": median_lat,
            "avg_prompt_tokens": round(sum(in_tokens) / len(in_tokens), 1) if in_tokens else None,
            "avg_completion_tokens": round(sum(out_tokens) / len(out_tokens), 1) if out_tokens else None,
        },
        "parse_issues": dict(parse_issues),
        "per_slice": per_slice,
        "exact_match_flags": exact_match_flags,
        "error_samples": error_samples,
    }
