"""Regression tests for the local Slotbound talent catalog."""

import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from slotbound_talent_collection import TalentCollection, TalentCollectionError


def record_from_process(path, ready, name):
    collection = TalentCollection(path)
    ready.wait(timeout=10)
    for _ in range(5):
        collection.record_many((name, "多才多艺"))


class TalentCollectionTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "talent_collection.json"

    def write(self, data):
        self.path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    def read(self):
        return json.loads(self.path.read_text(encoding="utf-8"))

    def test_same_file_merges_batches_from_concurrent_processes(self):
        existing = TalentCollection(self.path)
        context = get_context("spawn")
        talents = ("速攻", "坚韧", "血浴")
        ready = context.Barrier(len(talents))
        processes = []
        try:
            for name in talents:
                process = context.Process(target=record_from_process, args=(self.path, ready, name))
                process.start()
                processes.append(process)
            for process in processes:
                process.join(timeout=15)
                self.assertEqual(process.exitcode, 0)
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()
                    process.join()
                process.close()
        expected = dict.fromkeys(talents, 5)
        expected["多才多艺"] = 15
        actual = {name: entry["count"] for name, entry in self.read()["talents"].items()}
        self.assertEqual(actual, expected)
        self.assertEqual(existing.names(), tuple(sorted(expected)))

    def test_batch_preserves_legacy_records_and_recovers_a_damaged_count(self):
        self.write({
            "talents": {
                "速攻": {"count": 2, "last_seen": "2026-12-06T09:00:00+0800"},
                "血浴": {"count": None, "keep": "extra metadata"},
            },
        })
        collection = TalentCollection(self.path)
        self.assertEqual(set(collection.names()), {"血浴", "速攻"})
        collection.record_many(("多才多艺", " 血 浴 ", "血浴"))
        talents = self.read()["talents"]
        self.assertEqual(talents["速攻"], {"count": 2, "last_seen": "2026-12-06T09:00:00+0800"})
        self.assertEqual(talents["多才多艺"]["count"], 1)
        self.assertEqual(talents["血浴"]["count"], 2)
        self.assertEqual(talents["血浴"]["keep"], "extra metadata")

    def test_a_malformed_file_can_be_opened_but_is_not_overwritten(self):
        for content in ('{broken JSON', '{"talents": []}'):
            with self.subTest(content=content):
                self.path.write_text(content, encoding="utf-8")
                collection = TalentCollection(self.path)
                self.assertEqual(collection.names(), ())
                with self.assertRaisesRegex(TalentCollectionError, "无法读取"):
                    collection.record("血浴")
                self.assertEqual(self.path.read_text(encoding="utf-8"), content)

    def test_failed_replace_leaves_the_previous_collection_readable(self):
        collection = TalentCollection(self.path)
        collection.record("速攻")
        original = self.path.read_bytes()
        with patch.object(Path, "replace", side_effect=PermissionError("blocked replace")):
            with self.assertRaisesRegex(TalentCollectionError, "无法保存"):
                collection.record_many(("血浴", "多才多艺"))
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(collection.names(), ("速攻",))
