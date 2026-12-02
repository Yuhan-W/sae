"""Verify text-shard loading and SAE training from the CLI entry point."""

from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.sae_analysis import train
from experiments.sae_analysis.activations import load_text_shards


class TextShardTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.data = self.root / "text"
        self.output = self.root / "out"
        self.groups = np.arange(20, dtype=np.int32)
        self.h = np.random.default_rng(4).normal(size=(20, 8)).astype(np.float16)
        self.data.mkdir()
        (self.data / "run.json").write_text(
            json.dumps({"run_id": "r", "spec": {"config": {"dataset_id": "x"}}}),
            encoding="utf-8",
        )
        self.shards = self.data / "shards"
        for j, start in enumerate((0, 10)):
            shard = self.shards / f"s{j:05d}"
            shard.mkdir(parents=True)
            (shard / "complete.json").write_text(
                json.dumps({"run_id": "r", "files": {}}), encoding="utf-8",
            )
            rows = slice(start, start + 10)
            np.savez(shard / "layer_3.npz", h=self.h[rows], group_index=self.groups[rows])
        self.args = ["--text-shards", str(self.data), "--layer", "3", "--output", str(self.output)]

    def test_load_and_subsample(self) -> None:
        incomplete = self.shards / "s00002"
        incomplete.mkdir()
        np.savez(incomplete / "layer_3.npz", h=self.h, group_index=self.groups)
        stale = self.shards / "s00003"
        stale.mkdir()
        (stale / "complete.json").write_text(json.dumps({"run_id": "other", "files": {}}),
                                             encoding="utf-8")

        train_h, val_h, provenance = load_text_shards(self.data, 3)
        self.assertEqual(train_h.dtype, np.float32)
        self.assertEqual(val_h.dtype, np.float32)
        validation = self.groups % 10 == 0
        np.testing.assert_array_equal(val_h, self.h[validation])
        np.testing.assert_array_equal(train_h, self.h[~validation])
        self.assertEqual(provenance, {
            "source": "text_shards", "shards_dir": str(self.data), "run_id": "r", "dataset_id": "x",
            "layer": 3, "n_shards": 2, "val_every": 10, "n_train": 18, "n_val": 2,
            "d": 8, "max_train_tokens": None, "seed": 0,
        })

        sampled, sampled_val, sample_provenance = load_text_shards(self.data, 3, max_train_tokens=5, seed=7)
        repeated, _, _ = load_text_shards(self.data, 3, max_train_tokens=5, seed=7)
        expected = np.sort(np.random.default_rng(7).choice(18, size=5, replace=False))
        np.testing.assert_array_equal(sampled, train_h[expected])
        np.testing.assert_array_equal(sampled, repeated)
        np.testing.assert_array_equal(sampled_val, val_h)
        self.assertEqual(sample_provenance["n_train"], 5)

    def test_missing_layer(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing layer 4"):
            load_text_shards(self.data, 4)

    def test_train_from_text_shards(self) -> None:
        train.main([
            *self.args, "--width", "16", "--k", "2", "--steps", "5",
            "--batch-size", "16", "--device", "cpu",
        ])
        for name in ("sae.pt", "config.json", "metrics.json"):
            self.assertTrue((self.output / name).is_file())
        config = json.loads((self.output / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(config["dataset_id"], "x")
        self.assertEqual(config["train_provenance"]["source"], "text_shards")
        self.assertEqual(config["train_provenance"], config["val_provenance"])
        self.assertIsNone(config["collection_dataset_id"])
        self.assertIsNone(config["dataset_config"])

    def test_incompatible_source_arguments(self) -> None:
        for option, message in (
            ("--data", "--data cannot be used with --text-shards"),
            ("--collection", "not allowed with argument --text-shards"),
        ):
            with self.subTest(option=option):
                stderr = io.StringIO()
                with redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
                    train.main([*self.args, option, str(self.data)])
                self.assertEqual(error.exception.code, 2)
                self.assertIn(message, stderr.getvalue())
