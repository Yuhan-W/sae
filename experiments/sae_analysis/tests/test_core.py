"""Test the synthetic activation, model, and training pipeline on CPU."""

from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from experiments.sae_analysis import train
from experiments.sae_analysis.activations import (
    VARIANTS,
    check_collection_matches,
    collect_tokens,
    load_manifest,
    load_scene,
    scene_path,
    usable_groups,
    write_standin,
)
from experiments.sae_analysis.sae import TopKSAE, save_checkpoint


def setUpModule() -> None:
    """Keep the small CPU workloads from oversubscribing worker threads."""
    unittest.addModuleCleanup(torch.set_num_threads, torch.get_num_threads())
    torch.set_num_threads(1)


class CoreTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "run dir"
        self.root.mkdir()

    def test_standin_layout(self) -> None:
        data, collection = write_standin(self.root, n_groups=20, d=32, grid=8)
        manifest = load_manifest(data)
        groups = manifest["groups"]
        self.assertEqual(len(groups), 20)
        self.assertEqual(Counter(group["split"] for group in groups), {
            "train": 12, "validation": 4, "test_iid": 2, "test_composition": 2,
        })
        for group in groups:
            self.assertEqual(tuple(scene["variant"] for scene in group["scenes"]), VARIANTS)

        scene = load_scene(collection, groups[0]["group_id"], "base", 6)
        self.assertEqual(scene["tokens"].shape, (64, 32))
        self.assertEqual(scene["tokens"].dtype, np.float32)
        self.assertEqual(scene["coverage"].shape, (2, 64))
        self.assertEqual(scene["coverage"].dtype, np.float32)
        self.assertEqual(set(np.unique(scene["coverage"])), {0, 1})
        self.assertTrue(np.all(scene["coverage"].sum(axis=0) <= 1))
        self.assertEqual(scene["yx"].shape, (64, 2))
        self.assertEqual(scene["yx"].dtype, np.int64)
        complete, missing = usable_groups(manifest, collection, ["train"])
        self.assertEqual(len(complete), 12)
        self.assertEqual(missing, [])

    def test_standin_recolor_difference(self) -> None:
        data, collection = write_standin(self.root, noise=0.0)
        group = load_manifest(data)["groups"][0]
        base = load_scene(collection, group["group_id"], "base", 6)
        recolor = load_scene(collection, group["group_id"], "target_recolor", 6)
        covered = base["coverage"][group["edited_side"]].astype(bool)
        difference = recolor["tokens"] - base["tokens"]
        np.testing.assert_allclose(difference[~covered], 0, atol=1e-6)
        covered_rows = difference[covered]
        np.testing.assert_allclose(
            covered_rows, np.broadcast_to(covered_rows[0], covered_rows.shape), atol=1e-6,
        )
        self.assertGreater(np.linalg.norm(covered_rows[0]), 0.5)

    def test_collection_dataset_binding(self) -> None:
        data, collection = write_standin(self.root)
        manifest = load_manifest(data)
        run_path = collection / "run.json"
        run = json.loads(run_path.read_text(encoding="utf-8"))
        run["spec"]["config"]["dataset_id"] = "different-dataset"
        run_path.write_text(json.dumps(run), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "different-dataset.*standin-"):
            check_collection_matches(collection, manifest)
        run_path.unlink()
        self.assertIsNone(check_collection_matches(collection, manifest))

    def test_missing_group_reported(self) -> None:
        data, collection = write_standin(self.root)
        manifest = load_manifest(data)
        group_id = manifest["groups"][0]["group_id"]
        scene_path(collection, group_id, "position_swap").unlink()
        complete, missing = usable_groups(manifest, collection, ["train"])
        self.assertEqual(missing, [group_id])
        self.assertNotIn(group_id, [group["group_id"] for group in complete])
        _, provenance = collect_tokens(collection, manifest, 6, ["train"], variants=["base"])
        self.assertEqual(provenance["missing_group_ids"], [group_id])
        self.assertNotIn(group_id, provenance["group_ids"])

    def test_collect_tokens_subsample(self) -> None:
        data, collection = write_standin(self.root)
        manifest = load_manifest(data)
        tokens, _ = collect_tokens(collection, manifest, 6, ["train"])
        first, _ = collect_tokens(collection, manifest, 6, ["train"], max_tokens=100, seed=1)
        repeated, _ = collect_tokens(collection, manifest, 6, ["train"], max_tokens=100, seed=1)
        different, _ = collect_tokens(collection, manifest, 6, ["train"], max_tokens=100, seed=2)
        self.assertEqual(first.shape, (100, 64))
        indices = np.random.default_rng(1).choice(len(tokens), 100, replace=False)
        np.testing.assert_array_equal(first, tokens[np.sort(indices)])
        np.testing.assert_array_equal(first, repeated)
        self.assertFalse(np.array_equal(first, different))

    def test_sae_shapes_and_constraints(self) -> None:
        torch.manual_seed(0)
        model = TopKSAE(d=16, width=40, k=5, scale=2.0)
        h = torch.randn(12, 16)
        _, z = model(h)
        self.assertEqual(z.shape, (12, 40))
        self.assertTrue(torch.all(z.count_nonzero(dim=-1) <= 5))
        self.assertTrue(torch.all(z >= 0))
        model.normalize_decoder_()
        torch.testing.assert_close(model.W_dec.norm(dim=0), torch.ones(40), rtol=0, atol=1e-5)
        raw = model.decode_raw(model.encode_raw(h))
        self.assertTrue(torch.equal(raw, 2.0 * model.decode(model.encode(h / 2.0))))
        checkpoint = self.root / "sae.pt"
        save_checkpoint(model, checkpoint, extra={})
        restored = TopKSAE.from_checkpoint(checkpoint)
        self.assertTrue(torch.equal(restored.encode_raw(h), model.encode_raw(h)))
        self.assertTrue(torch.equal(restored.decode_raw(restored.encode_raw(h)), raw))
        for k in (0, 41):
            with self.assertRaises(ValueError):
                TopKSAE(d=16, width=40, k=k)

    def test_train_recovers_standin(self) -> None:
        data, collection = write_standin(self.root, d=64, n_groups=20, noise=0.05)
        manifest = load_manifest(data)
        train_h, _ = collect_tokens(collection, manifest, 6, ["train"])
        val_h, _ = collect_tokens(collection, manifest, 6, ["validation"])
        model, metrics = train.train_sae(
            train_h, val_h, width=128, k=8, steps=1500, batch_size=1024, lr=1e-3, device="cpu",
        )
        self.assertLess(metrics["val"]["fvu"], 0.15)
        self.assertLessEqual(metrics["val"]["l0"], 8)
        torch.testing.assert_close(model.W_dec.norm(dim=0), torch.ones(128), rtol=0, atol=1e-5)

    def test_cli_end_to_end_and_determinism(self) -> None:
        metrics = []
        for run in ("first", "second"):
            output = self.root / run
            train.main([
                "--standin", "--layer", "6", "--width", "64", "--k", "4", "--steps", "200",
                "--batch-size", "512", "--device", "cpu", "--seed", "3", "--output", str(output),
            ])
            for name in ("sae.pt", "config.json", "metrics.json"):
                self.assertTrue((output / name).is_file())
            config_text = (output / "config.json").read_text(encoding="utf-8")
            config = json.loads(
                config_text,
                parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
            )
            self.assertEqual(config["seed"], 3)
            self.assertGreater(config["scale"], 0)
            self.assertTrue(config["dataset_id"].startswith("standin-"))
            metrics_text = (output / "metrics.json").read_text(encoding="utf-8")
            self.assertNotIn("NaN", metrics_text)
            self.assertNotIn("Infinity", metrics_text)
            metrics.append(json.loads(
                metrics_text,
                parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
            ))
        self.assertEqual(metrics[0]["train"], metrics[1]["train"])
        self.assertEqual(metrics[0]["val"], metrics[1]["val"])

    def test_strict_json_and_undefined_fvu(self) -> None:
        self.assertEqual(
            train._finite_or_none({"a": float("nan"), "b": [float("inf"), 1.0]}),
            {"a": None, "b": [None, 1.0]},
        )
        numpy_values = train._finite_or_none({
            "x": np.float32(1.5), "y": np.int64(2), "z": np.float64("nan"),
        })
        self.assertEqual(numpy_values, {"x": 1.5, "y": 2, "z": None})
        json.dumps(numpy_values, allow_nan=False)
        constant = np.ones((8, 4), dtype=np.float32)
        model = TopKSAE(d=4, width=8, k=2)
        self.assertIsNone(train.evaluate(model, constant)["fvu"])

    def test_train_rejects_values_outside_float32_range(self) -> None:
        train_h = np.ones((2, 3), dtype=np.float64)
        train_h[0, 0] = 1e39
        with self.assertRaisesRegex(ValueError, "values exceed the float32 range"):
            train.train_sae(train_h, np.ones((2, 3)), width=8, k=2, steps=1)

    def test_cli_refuses_nonempty_output(self) -> None:
        (self.root / "existing.txt").write_text("Existing output", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            train.main(["--standin", "--layer", "6", "--device", "cpu", "--output", str(self.root)])
