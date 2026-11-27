"""Exercise paired-change geometry with controlled synthetic activations."""

import csv
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from experiments.sae_analysis.activations import collect_tokens, load_manifest, write_standin
from experiments.sae_analysis.geometry import (
    analyze_group, cross_group_consistency, load_method, main, summarize,
)
from experiments.sae_analysis.sae import save_checkpoint
from experiments.sae_analysis.train import train_sae


class GeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name) / "geometry fixtures"
        cls.data, cls.collection = write_standin(cls.root / "noisy", d=32, noise=0.05)
        cls.clean_data, cls.clean_collection = write_standin(
            cls.root / "noise free", d=32, noise=0.0,
        )
        cls.manifest = load_manifest(cls.data)
        cls.clean_manifest = load_manifest(cls.clean_data)
        cls.eval_groups = [group for group in cls.manifest["groups"] if group["split"] != "train"]

        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        train_h, train_provenance = collect_tokens(
            cls.collection, cls.manifest, 6, ("train",),
        )
        val_h, _ = collect_tokens(cls.collection, cls.manifest, 6, ("validation",))
        model, _ = train_sae(
            train_h, val_h, width=64, k=6, steps=600, batch_size=1024, lr=1e-3, device="cpu",
        )
        cls.checkpoint = cls.root / "trained sae.pt"
        save_checkpoint(model, cls.checkpoint, {"train_provenance": train_provenance})
        cls.methods = {
            name: load_method(
                name, cls.checkpoint, collection=cls.collection, manifest=cls.manifest, layer=6,
            )
            for name in ("sae", "random_sae", "pca")
        }

    def test_identity(self):
        rows, _ = analyze_group(self.eval_groups[0], self.collection, 6, self.methods)
        terms = {}
        for row in rows:
            if row["metric"] in ("frac_captured", "frac_error", "frac_cross"):
                key = (row["group_id"], row["method"], row["pair"], row["scope"])
                terms.setdefault(key, []).append(row["value"])
        self.assertEqual(len(terms), 30)
        self.assertTrue(any(np.isfinite(values).all() for values in terms.values()))
        for key, values in terms.items():
            with self.subTest(key=key):
                self.assertEqual(len(values), 3)
                if np.isfinite(values).all():
                    self.assertAlmostEqual(sum(values), 1, delta=1e-6)

    def test_noise_free_raw_relations(self):
        for group in self.clean_manifest["groups"]:
            with self.subTest(group=group["group_id"]):
                rows, _ = analyze_group(
                    group, self.clean_collection, 6, {"sae": self.methods["sae"]},
                )
                raw = {row["metric"]: row["value"] for row in rows if row["space"] == "h"}
                self.assertGreater(raw["reuse_cosine"], 0.999)
                self.assertLess(raw["swap_opposition"], -0.999)
                background = {
                    row["metric"]: row["value"] for row in rows
                    if row["pair"] == "target_recolor" and row["scope"] == "background"
                }
                for metric in ("frac_captured", "frac_error", "frac_cross", "cos_recon"):
                    self.assertTrue(np.isnan(background[metric]))

    def test_perfect_reconstruction_method(self):
        rows, _ = analyze_group(
            self.eval_groups[0], self.collection, 6, {"identity": lambda h: (None, h.copy())},
        )
        expected = {"frac_captured": 1, "frac_error": 0, "cos_recon": 1}
        checked = 0
        for row in rows:
            if row["scope"] == "object" and row["metric"] in expected:
                self.assertEqual(row["value"], expected[row["metric"]])
                checked += 1
        self.assertEqual(checked, 15)

    def test_pca_full_rank(self):
        method = load_method(
            "pca", self.checkpoint, collection=self.collection, manifest=self.manifest,
            layer=6, pca_rank=32,
        )
        rows, _ = analyze_group(self.eval_groups[0], self.collection, 6, {"pca": method})
        errors = [
            row["value"] for row in rows
            if row["scope"] == "object" and row["metric"] == "frac_error"
        ]
        self.assertEqual(len(errors), 5)
        for error in errors:
            self.assertLess(error, 1e-8)
        for row in rows:
            if row["metric"] == "support_jaccard":
                self.assertTrue(np.isnan(row["value"]))

    def test_trained_beats_random(self):
        metrics = {name: {"cos_recon": [], "frac_error": []} for name in ("sae", "random_sae")}
        methods = {name: self.methods[name] for name in metrics}
        for group in self.eval_groups:
            rows, _ = analyze_group(group, self.collection, 6, methods)
            for row in rows:
                if row["pair"] == "target_recolor" and row["scope"] == "object":
                    if row["metric"] in metrics[row["method"]]:
                        metrics[row["method"]][row["metric"]].append(row["value"])
        self.assertGreater(np.median(metrics["sae"]["cos_recon"]),
                           np.median(metrics["random_sae"]["cos_recon"]))
        self.assertLess(np.median(metrics["sae"]["frac_error"]),
                        np.median(metrics["random_sae"]["frac_error"]))

    def test_summary_bootstrap(self):
        with self.assertRaises(ValueError):
            summarize([], n_boot=0)
        with self.assertRaises(ValueError):
            summarize([], n_boot=1.5)
        template = {
            "split": "validation", "method": "sae", "pair": "target_recolor",
            "scope": "object", "space": "", "metric": "frac_captured",
        }
        rows = [
            {**template, "group_id": f"g{i}", "value": value}
            for i, value in enumerate([1, 3, 8, np.nan])
        ]
        rows.append({**rows[0], "metric": "frac_error"})
        captured, error = summarize(rows, n_boot=500, seed=7)
        self.assertEqual(captured["n"], 3)
        self.assertEqual(captured["median"], 3)
        self.assertEqual(captured["mean"], 4)
        self.assertLessEqual(captured["ci_low"], captured["mean"])
        self.assertLessEqual(captured["mean"], captured["ci_high"])
        self.assertEqual(error["n"], 1)
        self.assertTrue(np.isnan(error["ci_low"]))
        self.assertTrue(np.isnan(error["ci_high"]))

    def test_cross_group(self):
        template = {"method": "sae", "space": "h", "key": ("red", "blue")}
        vectors = [
            {**template, "group_id": "g0", "vector": np.array([1.0, 0.0])},
            {**template, "group_id": "g0", "vector": np.array([0.0, 1.0])},
            {**template, "group_id": "g1", "vector": np.array([1.0, 0.0])},
            {**template, "group_id": "g2", "vector": np.array([-1.0, 0.0])},
            {**template, "group_id": "g2", "key": ("blue", "red"), "vector": np.ones(2)},
        ]
        result, = cross_group_consistency(vectors)
        self.assertEqual(result["median"], 0)
        self.assertEqual(result["n_pairs"], 5)
        self.assertEqual(result["n_keys"], 1)

    def test_cli_end_to_end(self):
        output = self.root / "geometry output"
        args = [
            "--checkpoint", str(self.checkpoint), "--collection", str(self.collection),
            "--data", str(self.data), "--layer", "6", "--bootstrap", "50", "--output", str(output),
        ]
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            main(args)
        self.assertEqual([line.split()[0] for line in stdout.getvalue().splitlines()],
                         ["sae", "random_sae", "pca"])
        result = json.loads((output / "geometry.json").read_text(encoding="utf-8"))
        self.assertEqual({row["method"] for row in result["summary"]}, set(self.methods))
        self.assertLess(result["token_level_identity_max_abs_error"], 1e-6)
        self.assertEqual(result["config"]["pca_fit_provenance"]["rank"], 6)
        self.assertEqual(result["config"]["checkpoint_extra"]["train_provenance"]["splits"], ["train"])
        with (output / "rows.csv").open(encoding="utf-8", newline="") as handle:
            rows = csv.DictReader(handle)
            self.assertEqual(rows.fieldnames, [
                "group_id", "split", "method", "pair", "scope", "space", "metric", "value",
            ])
            self.assertEqual({row["group_id"] for row in rows},
                             {group["group_id"] for group in self.eval_groups})
        with self.assertRaises(FileExistsError):
            main(args)


if __name__ == "__main__":
    unittest.main()
