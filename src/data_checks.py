"""Dataset integrity checks: schema validation, deduplication, leakage detection, and manifest generation."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from src.schema import validate_record


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return text


def token_set(text: str) -> set[str]:
    return {t for t in normalize_text(text).split() if len(t) > 1}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{idx}: invalid JSONL ({exc})") from exc
    return rows


def check_split_integrity(
    splits: dict[str, list[dict[str, Any]]],
    jaccard_threshold: float = 0.90,
) -> dict[str, Any]:
    """Validate every record schema, within-split duplicates, and cross-split leakage."""
    schema_errors: list[str] = []
    within_dups: dict[str, int] = {}
    cross_leakage: list[dict[str, Any]] = []
    near_dups: list[dict[str, Any]] = []

    seen_by_split: dict[str, dict[str, str]] = {}
    tokens_by_split: dict[str, list[tuple[str, set[str]]]] = {}

    for split_name, rows in splits.items():
        seen_by_split[split_name] = {}
        tokens_by_split[split_name] = []
        dup_count = 0
        for row in rows:
            rid = str(row.get("id", "?"))
            target = row.get("target")
            if not isinstance(target, dict):
                schema_errors.append(f"{split_name}:{rid}:missing_target_dict")
                continue
            errs = validate_record(target)
            if errs:
                schema_errors.append(f"{split_name}:{rid}:{errs}")
            norm = normalize_text(row.get("text", ""))
            if not norm:
                schema_errors.append(f"{split_name}:{rid}:empty_text")
                continue
            if norm in seen_by_split[split_name]:
                dup_count += 1
            else:
                seen_by_split[split_name][norm] = rid
            tokens_by_split[split_name].append((rid, token_set(norm)))
        within_dups[split_name] = dup_count

    split_names = list(splits.keys())
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            overlap = set(seen_by_split[s1].keys()) & set(seen_by_split[s2].keys())
            for norm in sorted(overlap):
                cross_leakage.append(
                    {
                        "pair": f"{s1}<->{s2}",
                        "id_a": seen_by_split[s1][norm],
                        "id_b": seen_by_split[s2][norm],
                    }
                )
            # Sampled/full near-duplicate Jaccard check (fast enough for <=2k rows)
            for id_a, tok_a in tokens_by_split[s1]:
                if not tok_a:
                    continue
                for id_b, tok_b in tokens_by_split[s2]:
                    if not tok_b:
                        continue
                    inter = len(tok_a & tok_b)
                    if inter == 0:
                        continue
                    jacc = inter / len(tok_a | tok_b)
                    if jacc >= jaccard_threshold:
                        near_dups.append(
                            {
                                "pair": f"{s1}<->{s2}",
                                "id_a": id_a,
                                "id_b": id_b,
                                "jaccard": round(jacc, 4),
                            }
                        )

    return {
        "schema_error_count": len(schema_errors),
        "schema_errors_sample": schema_errors[:20],
        "within_split_exact_dups": within_dups,
        "cross_split_exact_leakage_count": len(cross_leakage),
        "cross_split_exact_leakage_sample": cross_leakage[:10],
        "cross_split_near_dup_count": len(near_dups),
        "cross_split_near_dup_sample": near_dups[:10],
        "passed": len(schema_errors) == 0 and len(cross_leakage) == 0 and sum(within_dups.values()) == 0,
    }


def build_manifest(data_dir: Path, out_path: Path | None = None) -> dict[str, Any]:
    """Load train/val/test JSONL files, validate integrity, and write manifest.json."""
    splits: dict[str, list[dict[str, Any]]] = {}
    files_meta: dict[str, Any] = {}
    for name in ("train", "val", "test"):
        p = data_dir / f"{name}.jsonl"
        rows = load_jsonl(p)
        splits[name] = rows
        files_meta[name] = {
            "path": f"data/processed/{name}.jsonl",
            "rows": len(rows),
            "sha256": sha256_file(p),
            "categories": dict(Counter(r["target"]["category"] for r in rows)),
            "severities": dict(Counter(r["target"]["severity"] for r in rows)),
            "slices": dict(Counter(r.get("slice", "clean") for r in rows)),
        }

    integrity = check_split_integrity(splits)
    manifest: dict[str, Any] = {
        "dataset_version": "1.0.0",
        "total_rows": sum(len(v) for v in splits.values()),
        "splits": files_meta,
        "integrity": integrity,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    result = build_manifest(root / "data" / "processed", root / "data" / "manifest.json")
    print(json.dumps(result["integrity"], indent=2))
    if not result["integrity"]["passed"]:
        raise SystemExit(1)
