"""Offline controls for the frozen co-check audit preparation contract."""
import importlib.util
import json
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("prepare_co_check_blind_audit_v1.py")
spec = importlib.util.spec_from_file_location("prepare_blind", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def row(qid="q", mode="safe_first", seed=0, hyp="blue"):
    return {"question_id": qid, "mode": mode, "budget": 0.75, "seed": seed,
            "hyp": hyp, "judge": True, "contains_gold": True, "label": True,
            "split": "low", "is_abstention": False, "question_type": "single-session-user",
            "surv": 1, "surv_tot": 1, "n_keep": 1, "n_canon": 2}


class PreparationTests(unittest.TestCase):
    def test_legacy_slice_boundary_rejects_possible_truncation(self):
        self.assertEqual(module.hypothesis_availability("x" * 199), "lt200")
        self.assertEqual(module.hypothesis_availability("x" * 200), "eq200_unknown_completeness")
        with self.assertRaises(ValueError):
            module.hypothesis_availability("x" * 201)

    def test_keep_first_preserves_hypothesis_difference_but_rejects_score_conflict(self):
        a, b = row(), row(hyp="the color is blue")
        records, report = module.deduplicate_records([module.source_record(a, 1), module.source_record(b, 2)])
        self.assertEqual(records[0]["row"]["hyp"], "blue")
        self.assertEqual(report["n_duplicate_rows"], 1)
        self.assertEqual(report["duplicates"][0]["changed_fields"], ["hyp"])
        b["judge"] = False
        with self.assertRaises(ValueError):
            module.deduplicate_records([module.source_record(a, 1), module.source_record(b, 2)])

    def test_containment_replays_only_known_complete_short_answers(self):
        functions = module.legacy_functions()
        meta = {"question_id": "q", "question": "What color?", "answer": "blue", "question_type": "single-session-user"}
        self.assertTrue(module.validate_saved_measurements(row(), meta, functions)["containment_replayed"])
        invalid = row(hyp="red")
        with self.assertRaises(ValueError):
            module.validate_saved_measurements(invalid, meta, functions)
        truncated = row(hyp="x" * 200)
        self.assertFalse(module.validate_saved_measurements(truncated, meta, functions)["containment_replayed"])

    def test_global_qid_uniqueness_and_unfilled_slots(self):
        candidates = []
        for mode, stratum in (("safe_first", "D"), ("random", "P"), ("freq", "N")):
            candidates.append({"record": module.source_record(row(mode=mode), 1),
                               "stratum": stratum, "group": "low", "budget": 0.75})
        selected, report = module.select_sample(candidates)
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["stratum"], "D")
        self.assertEqual(report["n_slots"], 48)
        self.assertEqual(report["n_shortfalls"], 47)
        self.assertEqual(len({x["record"]["row"]["question_id"] for x in selected}), len(selected))
        selected_again, report_again = module.select_sample(list(reversed(candidates)))
        self.assertEqual(selected, selected_again)
        self.assertEqual(report, report_again)

    def test_inventory_does_not_add_overlapping_qid_counts(self):
        a = row(hyp="red")
        a.update(contains_gold=False, label=False)
        b = row(seed=1, hyp="x" * 200)
        b.update(contains_gold=False, label=False)
        table = module.scope_inventory([a, b])
        d = table["strata"]["D"]
        self.assertEqual(d["all_lengths"]["n_unique_qids"], 1)
        self.assertEqual(d["lt200"]["n_unique_qids"], 1)
        self.assertEqual(d["eq200_unknown_completeness"]["n_unique_qids"], 1)
        self.assertEqual(d["n_qids_in_both_length_groups"], 1)

    def test_blind_packet_schema_not_text_keyword_filter(self):
        packet = {"audit_id": "opaque", "question": "What method was used?", "reference": "random sampling",
                  "hypothesis": "random sampling", "official_prompt": "Question: What method was used?"}
        module.validate_packet_fields(packet)
        with self.assertRaises(ValueError):
            module.validate_packet_fields({**packet, "method": "safe_first"})

    def test_official_prompts_are_exact_across_pure_sources(self):
        functions = module.legacy_functions()
        for task in ("single-session-user", "single-session-assistant", "multi-session", "temporal-reasoning", "knowledge-update", "single-session-preference"):
            self.assertEqual(functions["prompt"](task, "Q", "A", "H", False), functions["official_prompt"](task, "Q", "A", "H", False))


if __name__ == "__main__":
    unittest.main()
