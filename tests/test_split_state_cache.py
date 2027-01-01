"""CPU-only conversion integrity tests; runnable with stdlib unittest."""
import json
from pathlib import Path
import tempfile
import unittest

import torch

from vos_memory_inspector.split_state_cache import (
    PAIR_SCHEMA, _equal, load_split_pair, sha256, split_dataset,
)
from vos_memory_inspector.state_schema import CanonicalState


class SplitStateCacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.input = self.root / "input"
        self.output = self.root / "output"
        self.path = self.input / "data/cache/fit/case.pt"
        self.path.parent.mkdir(parents=True)
        shape = (1, 1, 2)
        frames = torch.arange(2).reshape(shape)
        def state(channels):
            return CanonicalState(
                spatial_memory=torch.randn(*shape, channels, 2, 2),
                object_pointer=torch.randn(*shape, 4),
                presence_logits=torch.randn(*shape, 1),
                frame_indices=frames.clone(), slot_order=frames.clone(),
                is_conditioning=torch.tensor([[[True, False]]]),
                validity=torch.ones(shape, dtype=torch.bool),
                object_ids=(7,), switch_frame=1,
                metadata={"sentinel": "preserved"},
            ).validate()
        self.value = dict(schema_version=PAIR_SCHEMA,
                          source_canonical=state(2), target_canonical=state(3),
                          metadata=dict(cache_mode="state_only", source_model_id="sam2.1-small",
                                        target_model_id="sam2.1-base-plus"),
                          extra={"tensor": torch.tensor([float("nan"), -0.0])})
        self.save()
        self.prepare = self.path.with_suffix(".prepare.json")
        self.prepare.write_text('{"case": "original"}\n')

    def save(self):
        torch.save(self.value, self.path)
        Path(str(self.path) + ".sha256").write_text(sha256(self.path) + "\n")

    def record(self):
        return json.loads((self.output / "pairs.jsonl").read_text().splitlines()[0])

    def test_roundtrip_and_verified_resume(self):
        before = sha256(self.path)
        result = split_dataset(self.input, self.output)
        self.assertEqual(result["verified"], 1)
        record = self.record()
        self.assertIn("states/small/", record["source"]["path"])
        self.assertIn("states/base_plus/", record["target"]["path"])
        _equal(self.value, load_split_pair(self.output, record))
        state_path = self.output / record["source"]["path"]
        stamp = state_path.stat().st_mtime_ns
        self.assertEqual(split_dataset(self.input, self.output)["resumed"], 1)
        self.assertEqual(stamp, state_path.stat().st_mtime_ns)
        self.assertEqual(before, sha256(self.path))

    def test_corrupt_output_rejected(self):
        split_dataset(self.input, self.output)
        (self.output / self.record()["source"]["path"]).write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "output checksum"):
            split_dataset(self.input, self.output)
        self.assertEqual(json.loads((self.output / "progress.json").read_text())["state"], "failed")

    def test_changed_input_rejected(self):
        split_dataset(self.input, self.output)
        self.value["metadata"]["changed"] = True
        self.save()
        with self.assertRaisesRegex(ValueError, "input changed"):
            split_dataset(self.input, self.output)

    def test_bad_input_checksum_rejected(self):
        Path(str(self.path) + ".sha256").write_text("0" * 64)
        with self.assertRaisesRegex(ValueError, "input checksum"):
            split_dataset(self.input, self.output)

    def test_preparation_presence_change_rejected(self):
        split_dataset(self.input, self.output)
        self.prepare.unlink()
        with self.assertRaisesRegex(ValueError, "preparation metadata presence"):
            split_dataset(self.input, self.output)

    def test_nested_output_rejected(self):
        with self.assertRaisesRegex(ValueError, "non-nested"):
            split_dataset(self.input, self.input / "split")

    def test_misaligned_pair_rejected(self):
        self.value["target_canonical"].object_ids = (8,)
        self.save()
        with self.assertRaises(ValueError):
            split_dataset(self.input, self.output)

    def test_limit_marked_as_partial_scope(self):
        second = self.path.with_name("second.pt")
        second.write_bytes(self.path.read_bytes())
        Path(str(second) + ".sha256").write_text(sha256(second))
        result = split_dataset(self.input, self.output, limit=1)
        self.assertTrue(result["limited"])
        self.assertEqual(result["total_matched"], 2)
        result = split_dataset(self.input, self.output)
        self.assertFalse(result["limited"])
        self.assertEqual(result["verified"], 2)
        self.assertEqual(result["resumed"], 1)


if __name__ == "__main__":
    unittest.main()
