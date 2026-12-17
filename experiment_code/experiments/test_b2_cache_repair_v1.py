"""Offline fixtures for cache validity and the historical directory-order defect."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import b2_cache_repair_v1 as repair

QID, MID = "q", "q.c001"
PROMPT = "exact original prompt"


def fixture_key(channel="store", model="MiniMax-M2.7", prompt=PROMPT):
    return hashlib.sha256(json.dumps({"stage": "pb_" + channel, "question_id": QID,
        "key": MID if channel == "store" else MID + ":w", "model": model, "prompt": prompt},
        ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def m27_fixture(channel="store", verdict="full"):
    return {"stage": "pb_" + channel, "question_id": QID,
            "key": MID if channel == "store" else MID + ":w",
            "prompt_sha256": fixture_key(channel), "json": {"recoverable": verdict}}


class CacheRepairTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="b2-repair-fixture-", dir="/private/tmp")
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def write(self, path, value):
        path.write_text(json.dumps(value))

    def test_exact_loader_ignores_invalid_sidecars_in_both_creation_orders(self):
        valid = self.root / (fixture_key() + ".json")
        invalid = self.root / (fixture_key() + ".invalid1.json")
        for order in ((valid, invalid), (invalid, valid)):
            for p in (valid, invalid):
                if p.exists(): p.unlink()
            for p in order:
                self.write(p, m27_fixture() if p == valid else {"parse_error": "bad", "json": {"recoverable": "none"}})
            reads = []
            def read(p):
                reads.append(p)
                return p.read_bytes()
            self.assertEqual(repair.load_m27(self.root, "store", QID, MID, PROMPT, read=read), "full")
            self.assertEqual(reads, [valid])

    def test_m27_valid_controls_and_bad_json_metadata_enums(self):
        path = self.root / (fixture_key() + ".json")
        for verdict in ("full", "partial", "none"):
            self.write(path, m27_fixture(verdict=verdict))
            self.assertEqual(repair.load_m27(self.root, "store", QID, MID, PROMPT), verdict)
        for field, value in (("stage", "pb_world"), ("question_id", "wrong"), ("key", "wrong"),
                             ("model", "wrong-model"), ("temperature", 1.0),
                             ("prompt_sha256", "0" * 64), ("json", None), ("json", {}),
                             ("json", {"recoverable": "unknown"}), ("json", {"recoverable": True}),
                             ("json", {"recoverable": None}), ("json", {"recoverable": "Full"})):
            with self.subTest(field=field, value=value):
                value_row = m27_fixture(); value_row[field] = value; self.write(path, value_row)
                with self.assertRaises(repair.RepairError): repair.load_m27(self.root, "store", QID, MID, PROMPT)
        path.write_text("{malformed")
        with self.assertRaises(repair.RepairError): repair.load_m27(self.root, "store", QID, MID, PROMPT)
        path.unlink()
        self.write(self.root / (fixture_key(model="wrong-model") + ".json"), m27_fixture())
        with self.assertRaises(repair.RepairError) as error: repair.load_m27(self.root, "store", QID, MID, PROMPT)
        self.assertEqual(error.exception.code, "missing_m27")

    def test_m27_rejects_duplicate_json_identity_keys(self):
        path = self.root / (fixture_key() + ".json")
        valid = json.dumps(m27_fixture())
        duplicate = valid.replace('"question_id": "q"', '"question_id": "wrong", "question_id": "q"')
        path.write_text(duplicate)
        with self.assertRaises(repair.RepairError): repair.load_m27(self.root, "store", QID, MID, PROMPT)

    def test_legacy_ds_controls_metadata_boundary_and_unresolved(self):
        path = self.root / ("s_" + hashlib.sha256((QID + MID).encode()).hexdigest()[:40] + ".json")
        with self.assertRaises(repair.RepairError) as error: repair.load_legacy_ds(self.root, "store", QID, MID)
        self.assertEqual(error.exception.code, "missing_ds")
        for verdict in ("full", "partial", "none"):
            self.write(path, {"v": verdict})
            self.assertEqual(repair.load_legacy_ds(self.root, "store", QID, MID), verdict)
        with self.assertRaises(repair.RepairError) as error:
            repair.load_legacy_ds(self.root, "store", QID, MID, refused=True)
        self.assertEqual(error.exception.code, "documented_provider_refusal")
        for bad in ({}, {"v": False}, {"v": "bad"}, {"v": "full", "model": "invented-authentication"}):
            self.write(path, bad)
            with self.assertRaises(repair.RepairError): repair.load_legacy_ds(self.root, "store", QID, MID)

    def test_other_full_channel_does_not_hide_missing_partial_recheck(self):
        self.write(self.root / (fixture_key("store") + ".json"), m27_fixture("store", "full"))
        self.write(self.root / (fixture_key("world") + ".json"), m27_fixture("world", "partial"))
        item, errors = repair.resolve_item(QID, MID, {"store": PROMPT, "world": PROMPT}, self.root, self.root, set())
        self.assertFalse(item["complete"])
        self.assertIsNone(item["score"])
        self.assertEqual(errors[0]["code"], "missing_ds")
        self.assertIsNone(item["channels"]["world"]["final_verdict"])

    def test_future_envelope_binds_identity_model_temperature_prompt_and_response(self):
        expected = {"channel": "store", "stage": "pb_store", "question_id": QID, "memory_fact_id": MID,
                    "model": "deepseek-v4-pro", "temperature": 0.0}
        response = '{"recoverable":"full"}'
        valid = {"schema_version": "b2-cache-envelope-v1", **expected,
                 "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(),
                 "response": response, "response_sha256": hashlib.sha256(response.encode()).hexdigest(),
                 "parsed": {"recoverable": "full"}}
        self.assertEqual(repair.validate_future_envelope(valid, expected, PROMPT), "full")
        mutations = {"schema_version": "old", "channel": "world", "stage": "pb_world", "question_id": "wrong",
                     "memory_fact_id": "wrong", "model": "wrong", "temperature": 1.0,
                     "prompt_sha256": "0" * 64, "response_sha256": "0" * 64,
                     "parsed": {"recoverable": "none"}, "response": '{"recoverable":"none"}'}
        for field, value in mutations.items():
            bad = copy.deepcopy(valid); bad[field] = value
            with self.subTest(field=field), self.assertRaises(repair.RepairError):
                repair.validate_future_envelope(bad, expected, PROMPT)
        for value in (False, None, "0", float("nan")):
            bad = copy.deepcopy(valid); bad["temperature"] = value
            with self.assertRaises(repair.RepairError): repair.validate_future_envelope(bad, expected, PROMPT)


def legacy_channel(records: list[dict]) -> str:
    result = None
    for record in records:
        result = str((record.get("json") or {}).get("recoverable", "none")).lower()
    return result


def legacy_counterexample() -> None:
    valid = {"json": {"recoverable": "full"}}
    invalid = {"parse_error": "empty response; no parsed JSON"}
    forward = legacy_channel([valid, invalid])
    reverse = legacy_channel([invalid, valid])
    print(json.dumps({"valid_then_invalid": forward, "invalid_then_valid": reverse,
                      "expected_invariant": "same valid verdict regardless of directory order"}, indent=2), flush=True)
    assert forward == reverse, "Legacy reconstruction fails directory-order independence"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy-counterexample", action="store_true")
    args = parser.parse_args()
    if args.legacy_counterexample:
        legacy_counterexample()
    else:
        unittest.main(argv=[__file__])
