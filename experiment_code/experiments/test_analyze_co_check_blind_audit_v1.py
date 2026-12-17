"""Synthetic, local-only lifecycle and integrity controls for audit analysis."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("analyze_co_check_blind_audit_v1.py")
spec = importlib.util.spec_from_file_location("blind_analysis", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class Fixture:
    def __init__(self, root):
        root = root.resolve()
        self.root = root
        self.out = root / "results/co_check_blind_audit_v1"
        self.prepared = self.out / "prepared"
        self.prepared.mkdir(parents=True)
        self.contract = root / "paper_a/CO_CHECK_BLIND_AUDIT_CONTRACT_V1_2026-09-08.md"
        self.write_text(self.contract, "synthetic contract, not benchmark data")
        self.common = root / "experiments/wp_common.py"
        self.write_text(self.common, "def get_anscheck_prompt(task, question, answer_str, response, abstention=False):\n    return question + '|' + answer_str + '|' + response\n")
        self.runner = root / "experiments/run_co_check_blind_audit_v1.py"
        self.write_text(self.runner, "# Synthetic fixture provenance only; never executable API code.\n")
        self.controls = [{"audit_id": f"c{i}", "question_type": "single-session-user", "question": f"Q{i}",
                          "reference": "A", "hypothesis": "H", "expected": i % 2 == 0} for i in range(8)]
        self.write(self.out / "calibration_v1.json", {"fixtures": self.controls})
        self.packets = [{"audit_id": "b0", "question": "QB0", "reference": "A", "hypothesis": "H", "official_prompt": "QB0|A|H"},
                        {"audit_id": "b1", "question": "QB1", "reference": "A", "hypothesis": "H", "official_prompt": "QB1|A|H"}]
        self.mapping = [{"audit_id": "b0", "row_key": {"question_id": "q0", "mode": "safe_first", "budget": .75, "seed": 0}, "stratum": "D", "group": "low", "judge": True, "contains_gold": False, "label": False},
                        {"audit_id": "b1", "row_key": {"question_id": "q1", "mode": "random", "budget": .5, "seed": 1}, "stratum": "P", "group": "high", "judge": True, "contains_gold": True, "label": True}]
        self.write_jsonl(self.prepared / "blind_packets.jsonl", self.packets)
        self.write_jsonl(self.prepared / "sealed_mapping.jsonl", self.mapping)
        self.write(self.prepared / "presentation_order.json", {"audit_ids": ["b0", "b1"]})
        artifacts = [self.item(self.prepared / name) for name in ("blind_packets.jsonl", "sealed_mapping.jsonl", "presentation_order.json")]
        self.write(self.prepared / "manifest.json", {"inputs": [self.item(self.contract)], "artifacts": artifacts,
                                                   "n_selected": 2, "protocol_sha256": module.file_sha(self.contract)})
        sources = [self.prepared / "manifest.json", self.contract, self.out / "calibration_v1.json", self.common, self.runner]
        frozen = {"config": module.EXPECTED_CONFIG, "source_hashes": {str(p.relative_to(root)): module.file_sha(p) for p in sources},
                  "audit_ids": ["b0", "b1"], "calibration_prompts": {c["audit_id"]: module.sha(c["question"] + "|A|H") for c in self.controls}}
        self.fingerprint = module.sha(module.canonical(frozen))
        self.write(self.out / "run_manifest.json", {"fingerprint": self.fingerprint, "frozen": frozen,
                   "started_at": "2026-09-08T00:00:00+00:00", "api_max_rpm": 20, "api_concurrency": 2})
        self.attempts = []

    def write_text(self, path, text):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def write(self, path, value):
        self.write_text(path, json.dumps(value, sort_keys=True) + "\n")

    def write_jsonl(self, path, rows):
        self.write_text(path, "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))

    def item(self, path):
        return {"path": str(path.relative_to(self.root)), "sha256": module.file_sha(path)}

    def add(self, model, case, phase, verdict, attempt=1, error=False):
        audit_id = case["audit_id"]
        prompt = case.get("official_prompt", case.get("question", "") + "|A|H")
        cid = module.sha(model + "|" + audit_id)[:24]
        rawpath = self.out / "raw" / f"{cid}__{attempt}.json"
        request = {"model": model, "prompt": prompt, "config": module.EXPECTED_CONFIG, "response_path": str(rawpath)}
        self.write(rawpath.with_suffix(".request.json"), request)
        row = {"model": model, "audit_id": audit_id, "phase": phase, "fingerprint": self.fingerprint,
               "prompt_sha256": module.sha(prompt), "config": module.EXPECTED_CONFIG, "attempt": attempt,
               "started_at": "2026-09-08T00:00:01+00:00", "finished_at": "2026-09-08T00:00:02+00:00"}
        if error:
            self.write(rawpath, {"status": "ERROR", "error_type": "Timeout", "error": "synthetic"})
            row.update(status="ERROR", error_type="AuditError", error="PROVIDER_ERROR: synthetic")
        else:
            content = "yes" if verdict else "no"
            config = {"model": model, "temperature": 0, "max_completion_tokens": 2048}
            if model == "MiniMax-M3":
                config["extra_body"] = {"thinking": {"type": "disabled"}}
            raw = {"status": "RETURNED", "content": content, "requested_config": config,
                   "raw_response": {"model": model, "choices": [{"finish_reason": "stop", "message": {"content": content}}], "usage": {"total_tokens": 3}}}
            self.write(rawpath, raw)
            row.update(status="SUCCESS", verdict=verdict, content=content, content_sha256=module.sha(content), usage={"total_tokens": 3})
        row.update(response_path=str(rawpath.relative_to(self.root)), response_sha256=module.file_sha(rawpath))
        self.write(self.out / "attempts" / f"{cid}__{attempt}.json", row)
        self.attempts.append(row)

    def all_calibration(self):
        for case in self.controls:
            for model in module.MODELS:
                self.add(model, case, "calibration", case["expected"])

    def status(self, state, stop=None):
        successes = [r for r in self.attempts if r["status"] == "SUCCESS"]
        keys = {(r["model"], r["audit_id"]) for r in successes}
        errors = [r for r in self.attempts if r["status"] != "SUCCESS"]
        stop_keys = {(r["model"], r["audit_id"]) for r in (stop or {}).get("errors", [])}
        unresolved = ({(r["model"], r["audit_id"]) for r in errors} | stop_keys) - keys
        self.write_jsonl(self.out / "errors.jsonl", [{**r, "recovered": (r["model"], r["audit_id"]) in keys} for r in errors])
        self.write(self.out / "status.json", {"fingerprint": self.fingerprint, "status": state, "sample_size": 2,
                   "n_calibration_success": sum(r["phase"] == "calibration" for r in successes), "n_calibration_expected": 16,
                   "n_benchmark_expected": 4, "n_benchmark_success": sum(r["phase"] == "benchmark" for r in successes),
                   "n_attempts": len(self.attempts), "n_error_attempts": len(errors), "n_unresolved_requests": len(unresolved), "stop": stop})


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.fx = Fixture(Path(self.temp.name))

    def tearDown(self):
        self.temp.cleanup()

    def test_complete_cross_model_cells(self):
        self.fx.all_calibration()
        for i, case in enumerate(self.fx.packets):
            for j, model in enumerate(module.MODELS):
                self.fx.add(model, case, "benchmark", i == 1 or j == 0)
        self.fx.status("COMPLETE")
        result, reviews = module.analyze_run(self.fx.root, self.fx.out)
        self.assertEqual(result["decision_tables"]["D"]["both_yes"]["numerator"], 0)
        self.assertEqual(result["decision_tables"]["D"]["glm_yes_m3_no"]["numerator"], 1)
        self.assertEqual(result["decision_tables"]["P"]["both_yes"]["numerator"], 1)
        self.assertEqual(len(reviews), 1)

    def test_failed_calibration_never_produces_benchmark_science(self):
        c = self.fx.controls[0]
        self.fx.add(module.MODELS[0], c, "calibration", False)
        self.fx.add(module.MODELS[1], c, "calibration", True)
        self.fx.status("STOPPED_CALIBRATION_FAIL", {"kind": "CALIBRATION_FAIL", "audit_id": c["audit_id"], "models": [module.MODELS[0]], "expected": True})
        result, reviews = module.analyze_run(self.fx.root, self.fx.out)
        self.assertIsNone(result["decision_tables"])
        self.assertEqual(result["n_benchmark_success"], 0)
        self.assertFalse(result["calibration"]["passed"])
        self.assertEqual(len(result["calibration"]["completed_controls"]), 2)
        self.assertEqual(reviews, [])

    def test_technical_stop_reports_errors_without_full_sample_ratios(self):
        c = self.fx.controls[0]
        self.fx.add(module.MODELS[0], c, "calibration", False, error=True)
        self.fx.add(module.MODELS[0], c, "calibration", False, attempt=2, error=True)
        self.fx.add(module.MODELS[1], c, "calibration", True)
        self.fx.status("STOPPED_TECHNICAL_STOP", {"kind": "TECHNICAL_STOP", "errors": [{"model": module.MODELS[0], "audit_id": c["audit_id"], "phase": "calibration", "error": "RETRY_EXHAUSTED"}]})
        result, _ = module.analyze_run(self.fx.root, self.fx.out)
        self.assertEqual(result["errors"]["n_error_attempts"], 2)
        self.assertEqual(result["errors"]["n_unresolved_requests"], 1)
        self.assertIsNone(result["decision_tables"])

    def test_recovered_error_count_preserved(self):
        c = self.fx.controls[0]
        self.fx.add(module.MODELS[0], c, "calibration", False, error=True)
        self.fx.add(module.MODELS[0], c, "calibration", True, attempt=2)
        self.fx.add(module.MODELS[1], c, "calibration", True)
        for case in self.fx.controls[1:]:
            for model in module.MODELS:
                self.fx.add(model, case, "calibration", case["expected"])
        self.fx.status("CALIBRATION_PASS")
        result, _ = module.analyze_run(self.fx.root, self.fx.out)
        self.assertEqual(result["errors"]["n_recovered_error_attempts"], 1)
        self.assertEqual(result["errors"]["n_unresolved_requests"], 0)
        self.assertIsNone(result["decision_tables"])

    def test_raw_sdk_content_tamper_even_if_wrapper_rehashed(self):
        self.fx.add(module.MODELS[0], self.fx.controls[0], "calibration", True)
        record = self.fx.attempts[0]
        p = self.fx.root / record["response_path"]
        raw = json.loads(p.read_text()); raw["raw_response"]["choices"][0]["message"]["content"] = "no"
        self.fx.write(p, raw)
        record["response_sha256"] = module.file_sha(p)
        cid = module.sha(record["model"] + "|" + record["audit_id"])[:24]
        self.fx.write(self.fx.out / "attempts" / f"{cid}__1.json", record)
        self.fx.status("STOPPED_TECHNICAL_STOP")
        with self.assertRaises(ValueError):
            module.analyze_run(self.fx.root, self.fx.out)

    def test_request_payload_tamper_rejected(self):
        self.fx.add(module.MODELS[0], self.fx.controls[0], "calibration", True)
        p = next((self.fx.out / "raw").glob("*.request.json"))
        request = json.loads(p.read_text()); request["prompt"] += " added guidance"
        self.fx.write(p, request); self.fx.status("STOPPED_TECHNICAL_STOP")
        with self.assertRaises(ValueError):
            module.analyze_run(self.fx.root, self.fx.out)

    def test_returned_model_and_boolean_verdict_identity(self):
        self.fx.add(module.MODELS[0], self.fx.controls[0], "calibration", True)
        row = self.fx.attempts[0]
        raw = json.loads((self.fx.root / row["response_path"]).read_text())
        raw["raw_response"]["model"] = "unapproved-model"
        with self.assertRaises(ValueError):
            module.verify_success(module.MODELS[0], row, raw)
        raw["raw_response"]["model"] = module.MODELS[0]
        row["verdict"] = "yes"
        with self.assertRaises(ValueError):
            module.verify_success(module.MODELS[0], row, raw)

    def test_complete_status_with_missing_benchmark_rejected(self):
        self.fx.all_calibration(); self.fx.status("COMPLETE")
        with self.assertRaises(ValueError):
            module.analyze_run(self.fx.root, self.fx.out)


if __name__ == "__main__":
    unittest.main()
