"""CPU unit tests for schema validation, dataset integrity, prompts, metrics, and MLflow/registry tracking."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.compare_runs import render_ab_report
from src.data_checks import build_manifest, check_split_integrity
from src.metrics import bootstrap_diff_ci, mcnemar_exact_p, score_predictions, set_f1
from src.prompts import approx_token_count, build_messages
from src.schema import canonical_json, extract_json_object, validate_record
from src.tracking import log_experiment_run

ROOT = Path(__file__).resolve().parent.parent


class TestSchemaAndPrompts(unittest.TestCase):
    def test_valid_record_and_canonical_json(self) -> None:
        rec = {
            "category": "billing",
            "severity": "critical",
            "product_area": "payments",
            "affected_entities": ["INV-123"],
            "requires_human_escalation": True,
            "missing_info": [],
        }
        self.assertEqual(validate_record(rec), [])
        parsed, issue = extract_json_object(canonical_json(rec))
        self.assertIsNone(issue)
        self.assertEqual(parsed, rec)

    def test_markdown_fence_flagged(self) -> None:
        raw = '```json\n{"category": "bug", "severity": "low", "product_area": "api", "affected_entities": [], "requires_human_escalation": false, "missing_info": []}\n```'
        parsed, issue = extract_json_object(raw)
        self.assertIsNotNone(parsed)
        self.assertEqual(issue, "had_markdown_fence")

    def test_invalid_enum_and_missing_key(self) -> None:
        errs = validate_record({"category": "unknown_cat", "severity": "low"})
        self.assertTrue(any("invalid_category" in e for e in errs))
        self.assertTrue(any("missing_key:product_area" in e for e in errs))

    def test_a1_prompt_longer_than_b_prompt(self) -> None:
        a1 = build_messages("Help! Invoice failed.", arm="A1")
        b = build_messages("Help! Invoice failed.", arm="B")
        self.assertGreater(approx_token_count(a1), approx_token_count(b) * 3)


class TestDatasetIntegrity(unittest.TestCase):
    def test_repo_dataset_passes_integrity(self) -> None:
        manifest = build_manifest(ROOT / "data" / "processed")
        self.assertEqual(manifest["total_rows"], 1500)
        self.assertEqual(manifest["splits"]["train"]["rows"], 1200)
        self.assertEqual(manifest["splits"]["val"]["rows"], 150)
        self.assertEqual(manifest["splits"]["test"]["rows"], 150)
        self.assertTrue(manifest["integrity"]["passed"])
        self.assertEqual(manifest["integrity"]["cross_split_exact_leakage_count"], 0)
        self.assertEqual(manifest["splits"]["test"]["slices"].get("ood"), 30)

    def test_leakage_detected(self) -> None:
        rec = {
            "category": "bug",
            "severity": "low",
            "product_area": "api",
            "affected_entities": [],
            "requires_human_escalation": False,
            "missing_info": [],
        }
        res = check_split_integrity(
            {
                "train": [{"id": "1", "text": "Same ticket text here.", "target": rec}],
                "test": [{"id": "2", "text": "same ticket text here!", "target": rec}],
            }
        )
        self.assertFalse(res["passed"])
        self.assertEqual(res["cross_split_exact_leakage_count"], 1)


class TestMetricsAndTracking(unittest.TestCase):
    def test_set_f1(self) -> None:
        self.assertEqual(set_f1([], []), 1.0)
        self.assertEqual(set_f1(["INV-1"], ["inv-1"]), 1.0)
        self.assertAlmostEqual(set_f1(["a", "b"], ["a", "c"]), 0.5)

    def test_score_predictions_and_report(self) -> None:
        gold = [
            {
                "id": "t1",
                "slice": "clean",
                "target": {
                    "category": "outage",
                    "severity": "critical",
                    "product_area": "api",
                    "affected_entities": ["/v2/users"],
                    "requires_human_escalation": True,
                    "missing_info": [],
                },
            },
            {
                "id": "t2",
                "slice": "ood",
                "target": {
                    "category": "other",
                    "severity": "low",
                    "product_area": "unknown",
                    "affected_entities": ["SAML-ACS-v3"],
                    "requires_human_escalation": False,
                    "missing_info": [],
                },
            },
        ]
        preds_a1 = [
            {"id": "t1", "raw_output": "not json", "prompt_tokens": 380, "latency_ms": 210},
            {"id": "t2", "raw_output": json.dumps(gold[1]["target"]), "prompt_tokens": 380, "latency_ms": 205},
        ]
        preds_b = [
            {"id": "t1", "raw_output": json.dumps(gold[0]["target"]), "prompt_tokens": 90, "latency_ms": 85},
            {"id": "t2", "raw_output": json.dumps(gold[1]["target"]), "prompt_tokens": 90, "latency_ms": 80},
        ]
        s_a1 = score_predictions(gold, preds_a1)
        s_b = score_predictions(gold, preds_b)
        self.assertEqual(s_a1["summary"]["exact_match_rate"], 0.5)
        self.assertEqual(s_b["summary"]["exact_match_rate"], 1.0)

        mc = mcnemar_exact_p(s_a1["exact_match_flags"], s_b["exact_match_flags"])
        self.assertEqual(mc["b_only"], 1)
        ci = bootstrap_diff_ci([0.0, 1.0], [1.0, 1.0], n_boot=200)
        self.assertGreater(ci["mean_diff_b_minus_a"], 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            out_md = Path(tmp) / "ab_report.md"
            text = render_ab_report({"A1": s_a1, "B": s_b}, out_md)
            self.assertIn("Aggregate Scorecard", text)
            self.assertTrue(out_md.exists())

            reg_csv = Path(tmp) / "run_registry.csv"
            rec = log_experiment_run(
                run_name="unit-test-run",
                arm="B",
                params={"lr": 2e-4, "lora_r": 16},
                metrics=s_b["summary"],
                registry_csv=reg_csv,
                out_dir=Path(tmp) / "run_out",
            )
            self.assertEqual(rec["arm"], "B")
            self.assertTrue(reg_csv.exists())
            self.assertTrue((Path(tmp) / "run_out" / "mlflow_mirror.json").exists())


if __name__ == "__main__":
    unittest.main()
