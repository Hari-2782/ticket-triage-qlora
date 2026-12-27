"""MLflow experiment tracking wrapper with automatic local CSV/JSON registry fallback."""

from __future__ import annotations

import csv
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def get_git_sha(cwd: Path | None = None) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd) if cwd else None,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def log_experiment_run(
    *,
    run_name: str,
    arm: str,
    params: dict[str, Any],
    metrics: dict[str, Any],
    tags: dict[str, str] | None = None,
    artifacts: list[Path] | None = None,
    tracking_uri: str = "file:./mlruns",
    experiment_name: str = "ticket-triage-qlora",
    registry_csv: Path = Path("runs/run_registry.csv"),
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Log params, metrics, tags, and artifacts to MLflow (if installed) and local run registry."""
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    git_sha = get_git_sha()
    numeric_metrics = {
        k: float(v)
        for k, v in metrics.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    }

    mlflow_run_id: str | None = None
    mlflow_enabled = False
    try:
        import mlflow  # type: ignore

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        with mlflow.start_run(run_name=run_name) as run:
            mlflow_run_id = run.info.run_id
            mlflow_enabled = True
            mlflow.set_tags({"git_sha": git_sha, "arm": arm, **(tags or {})})
            mlflow.log_params({k: str(v) for k, v in params.items()})
            mlflow.log_metrics(numeric_metrics)
            for art in artifacts or []:
                if art.exists():
                    mlflow.log_artifact(str(art))
    except ImportError:
        pass

    record: dict[str, Any] = {
        "timestamp_utc": ts,
        "run_name": run_name,
        "arm": arm,
        "git_sha": git_sha,
        "mlflow_enabled": mlflow_enabled,
        "mlflow_run_id": mlflow_run_id or "",
        "params": params,
        "metrics": numeric_metrics,
        "tags": tags or {},
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "mlflow_mirror.json").write_text(json.dumps(record, indent=2), encoding="utf-8")

    # Append compact row to runs/run_registry.csv
    registry_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "timestamp_utc",
        "run_name",
        "arm",
        "git_sha",
        "mlflow_run_id",
        "schema_valid_rate",
        "exact_match_rate",
        "category_macro_f1",
        "severity_macro_f1",
        "entity_f1",
        "avg_prompt_tokens",
        "median_latency_ms",
    ]
    write_header = not registry_csv.exists()
    with registry_csv.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp_utc": ts,
                "run_name": run_name,
                "arm": arm,
                "git_sha": git_sha,
                "mlflow_run_id": mlflow_run_id or "",
                "schema_valid_rate": numeric_metrics.get("schema_valid_rate", ""),
                "exact_match_rate": numeric_metrics.get("exact_match_rate", ""),
                "category_macro_f1": numeric_metrics.get("category_macro_f1", ""),
                "severity_macro_f1": numeric_metrics.get("severity_macro_f1", ""),
                "entity_f1": numeric_metrics.get("entity_f1", ""),
                "avg_prompt_tokens": numeric_metrics.get("avg_prompt_tokens", ""),
                "median_latency_ms": numeric_metrics.get("median_latency_ms", ""),
            }
        )

    return record
