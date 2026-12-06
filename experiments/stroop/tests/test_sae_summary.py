"""Test Stroop SAE acceptance using small CPU training runs."""

import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.sae_analysis import train
from experiments.sae_analysis.sae import TopKSAE
from experiments.stroop import sae_summary
from experiments.visual_binding.common import atomic_json, atomic_npz, finish_shard, initialize_run


class SAESummaryTests(unittest.TestCase):
    def test_acceptance_thresholds(self):
        for kind, limit in (("visual", 0.05), ("text", 0.01)):
            metrics = {"val": {"fvu": limit, "dead_fraction": 0.9},
                       "train": {"dead_fraction": 0.0999}, "val_extra": {"fvu": 1}}
            self.assertTrue(sae_summary._accepted(kind, metrics))
            metrics["train"]["dead_fraction"] = 0.10
            self.assertFalse(sae_summary._accepted(kind, metrics))
            metrics["train"]["dead_fraction"] = 0
            for fvu in (limit + 0.0001, None):
                metrics["val"]["fvu"] = fvu
                self.assertFalse(sae_summary._accepted(kind, metrics))

    def test_summary_from_trained_shards(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            collect_root, sae_root, output = root / "collect", root / "saes", root / "report"
            rng = np.random.default_rng(5)
            expected = {}
            for name, seed, field, keys in (
                ("a6", 0, "is_glyph", ("glyph_fvu", "background_fvu")),
                ("c21", 1, "is_final", ("final_fvu", "non_final_fvu")),
            ):
                kind, layer = sae_summary.SAES[name]
                shards = collect_root / kind
                run_id = initialize_run(shards, {"dataset_id": "fake"})
                mask = np.arange(32) % 2 == 0
                groups = {}
                for index in (0, 1, 3, 10):
                    folder = shards / "shards" / f"s{index:05d}"
                    filename = f"layer_{layer}.npz"
                    h = rng.normal(size=(32, 4)).astype(np.float16)
                    atomic_npz(folder / filename, h=h, group_index=np.full(32, index, dtype=np.int32),
                               **{field: mask})
                    finish_shard(folder, run_id, [filename])
                    groups[index] = h.astype(np.float32)
                atomic_json(shards / "shards" / "s99999" / "complete.json", {"run_id": "stale"})
                run = sae_root / f"{name}_s{seed}"
                args = [
                    "--text-shards", str(shards), "--layer", str(layer), "--output", str(run),
                    "--width", "16", "--k", "4", "--steps", "20", "--batch-size", "16",
                    "--seed", str(seed), "--device", "cpu", "--text-val-every", "3",
                ]
                if kind == "text":
                    extra = root / "extra.npy"
                    np.save(extra, rng.normal(size=(32, 4)).astype(np.float16))
                    args.extend(["--extra-train-tokens", str(extra), "--extra-val-fraction", "0.25"])
                train.main(args)
                model = TopKSAE.from_checkpoint(run / "sae.pt")
                metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
                expected[name, seed] = {
                    **{key: train.evaluate(model, np.concatenate(
                        [groups[index][subset] for index in (0, 3)],
                    ))["fvu"] for key, subset in zip(keys, (mask, ~mask))},
                    "text_val_every": 3,
                    "fvu": metrics["val"]["fvu"], "l0": metrics["val"]["l0"],
                    "val_dead_fraction": metrics["val"]["dead_fraction"],
                    "train_dead_fraction": metrics["train"]["dead_fraction"],
                    "val_extra_fvu": metrics.get("val_extra", {}).get("fvu"),
                    "accepted": (metrics["val"]["fvu"] <= sae_summary.FVU_MAX[kind]
                                 and metrics["train"]["dead_fraction"] < sae_summary.DEAD_MAX),
                }

            result = sae_summary.summarize(sae_root, collect_root, output)
            self.assertEqual(len(result["rows"]), 12)
            for row in result["rows"]:
                key = row["name"], row["seed"]
                if key in expected:
                    self.assertEqual(row["status"], "complete")
                    for metric, value in expected[key].items():
                        self.assertEqual(row[metric], value)
                        if metric.endswith("_fvu") and metric != "val_extra_fvu":
                            self.assertTrue(math.isfinite(row[metric]))
                else:
                    self.assertEqual(row["status"], "missing")
                    self.assertFalse(row["accepted"])
            self.assertTrue(all(not verdict["all_seeds_accepted"]
                                for verdict in result["saes"].values()))
            encoded = (output / "sae_summary.json").read_text(encoding="utf-8")
            self.assertEqual(json.loads(encoded), result)
            json.dumps(result, allow_nan=False)
            markdown = (output / "sae_summary.md").read_text(encoding="utf-8")
            self.assertIn("| Glyph FVU | Background FVU | Final FVU | Non-final FVU |", markdown)
            self.assertIn("| a6 | 0 | complete |", markdown)
            self.assertIn("| c24 | 2 | missing |", markdown)
            for metrics in expected.values():
                self.assertIn(f"{metrics['fvu']:.4f}", markdown)

            run = sae_root / "a6_s0"
            config_path = run / "config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            for change, error in (
                ({"train_provenance": {"run_id": "wrong"}}, "a6_s0: training run ID"),
                ({"layer": 12}, "a6_s0: expected layer 6"),
            ):
                with self.subTest(change=change):
                    atomic_json(config_path, {**config, **change})
                    with self.assertRaisesRegex(ValueError, error):
                        sae_summary.summarize(sae_root, collect_root, output)
            atomic_json(config_path, config)

            second_run = sae_root / "a6_s1"
            atomic_json(second_run / "config.json", {**config, "text_val_every": 10})
            atomic_json(second_run / "metrics.json",
                        json.loads((run / "metrics.json").read_text(encoding="utf-8")))
            with self.assertRaisesRegex(ValueError, "a6_s1: text_val_every 10 differs from 3"):
                sae_summary.summarize(sae_root, collect_root, output)


if __name__ == "__main__":
    unittest.main()
