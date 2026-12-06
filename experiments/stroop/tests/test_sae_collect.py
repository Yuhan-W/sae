"""Test Stroop SAE collection and shape export with fake residual states."""

import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from experiments.sae_analysis.activations import load_text_shards, write_standin
from experiments.stroop import dataset, sae_collect
from experiments.stroop.capture import coverage_weights
from experiments.visual_binding.common import atomic_json, file_hash, read_json

IMAGE_ID = 10
VISION_END = 11
HIDDEN_SIZE = 4
SIZE = 224
SPAN = 3


class FakeStates:
    def __init__(self, image_drift=False, missing_vision_end=False):
        self.calls = 0
        self.image_drift = image_drift
        self.missing_vision_end = missing_vision_end

    def __call__(self, _backend, image, prompt, layers):
        self.calls += 1
        assert image.mode == "RGB"
        pi = [entry[-1] for entry in sae_collect.PROMPTS].index(prompt)
        n_image = (image.width // dataset.TOKEN_PX) ** 2
        after_image = 0 if self.missing_vision_end else VISION_END
        ids = [0] + [IMAGE_ID] * n_image + [after_image, 20 + pi, 30 + pi, 40]
        image_hash = hashlib.sha256(image.tobytes()).digest()[0]
        hidden = {}
        for layer in layers:
            states = (np.arange(len(ids), dtype=np.float32)[:, None] / 8
                      + np.arange(HIDDEN_SIZE, dtype=np.float32) / 16
                      + image_hash / 4 + layer)
            if self.image_drift:
                states[1:n_image + 1] += pi
            states[-SPAN:] += pi
            hidden[layer] = states
        return ids, hidden


class SAECollectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name)
        cls.data = cls.root / "dataset"
        split = {**dataset.SPLITS["sae_train"], "layouts": 1}
        with patch.dict(dataset.SPLITS, {"sae_train": split}):
            cls.manifest = dataset.generate(cls.data, size=SIZE, splits=["sae_train"])
        cls.groups = sae_collect.select_groups(cls.manifest, per_word_font=1)
        cls.backend = SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(
            image_token_id=IMAGE_ID, vision_end_token_id=VISION_END,
        )))

    def test_select_groups(self):
        fonts = dataset.TRAIN_FONTS
        words = ("blue", "red")
        groups = [
            {"split": "sae_train", "word": word, "font": font, "layout": layout}
            for layout in range(5) for word in words for font in reversed(fonts)
        ]
        dev = {**groups[0], "split": "dev"}
        expected = [
            (word, font, layout)
            for word in words for font in fonts for layout in range(4)
        ]
        selected = sae_collect.select_groups({"groups": [dev, *groups]})
        self.assertEqual([(g["word"], g["font"], g["layout"]) for g in selected], expected)
        with self.assertRaisesRegex(ValueError, "Too few groups"):
            sae_collect.select_groups({"groups": [g for g in groups if g["font"] != fonts[-1]]})
        with self.assertRaisesRegex(ValueError, "No groups"):
            sae_collect.select_groups({"groups": [dev]})

    def test_background_sample(self):
        weights = np.array([0, 0.25, 0, 0, 1, 0])
        first = sae_collect.background_sample(weights, 2, np.random.default_rng(42))
        second = sae_collect.background_sample(weights, 2, np.random.default_rng(42))
        np.testing.assert_array_equal(first, second)
        self.assertEqual(len(first), 2)
        self.assertTrue(np.all(np.diff(first) > 0))
        self.assertTrue(np.all(weights[first] == 0))
        np.testing.assert_array_equal(
            sae_collect.background_sample(weights, 10, np.random.default_rng(42)), [0, 2, 3, 5],
        )

    def test_collect_dataset_and_resume(self):
        output = self.root / "activations"
        states = FakeStates()
        args = (self.data, output, self.backend, states, {"model": "fake"}, (6, 12), (21, 24))
        run_ids = sae_collect.collect_dataset(*args, per_word_font=1, max_groups=2)
        self.assertEqual(states.calls, 56)

        for kind, layers in (("visual", (6, 12)), ("text", (21, 24))):
            run = read_json(output / kind / "run.json")
            self.assertEqual(run["run_id"], run_ids[kind])
            self.assertEqual(run["spec"]["config"]["dataset_id"], self.manifest["dataset_id"])
            self.assertEqual(run["spec"]["config"]["layers"], list(layers))
            self.assertEqual(sorted(p.name for p in (output / kind / "shards").iterdir()),
                             ["s00000", "s00001"])
            for layer in layers:
                train, val, _ = load_text_shards(output / kind, layer)
                for index, group, loaded in zip(range(2), self.groups, (val, train)):
                    folder = output / kind / "shards" / f"s{index:05d}"
                    meta = read_json(folder / "meta.json")
                    self.assertEqual(meta["group_id"], group["group_id"])
                    self.assertEqual(meta["site_a_max_abs_diff"], 0.0)
                    with np.load(folder / f"layer_{layer}.npz") as archive:
                        self.assertEqual(archive["h"].dtype, np.float16)
                        np.testing.assert_array_equal(archive["group_index"], index)
                        np.testing.assert_array_equal(loaded, archive["h"])
                        if kind == "visual":
                            self.check_visual(archive, group, meta, layer)
                        else:
                            self.check_text(archive, group, meta, layer)

        first_files = {path: path.stat().st_mtime_ns for path in output.rglob("*") if path.is_file()}
        self.assertEqual(sae_collect.collect_dataset(*args, per_word_font=1), run_ids)
        self.assertEqual(states.calls, len(self.groups) * 28)
        self.assertEqual({path: path.stat().st_mtime_ns for path in first_files}, first_files)
        all_files = {path: path.stat().st_mtime_ns for path in output.rglob("*") if path.is_file()}
        self.assertEqual(sae_collect.collect_dataset(*args, per_word_font=1), run_ids)
        self.assertEqual(states.calls, len(self.groups) * 28)
        self.assertEqual({path: path.stat().st_mtime_ns for path in output.rglob("*")
                          if path.is_file()}, all_files)
        with self.assertRaisesRegex(ValueError, "configuration/source changed"):
            sae_collect.collect_dataset(*args, per_word_font=1, seed=3)

    def check_visual(self, archive, group, meta, layer):
        with Image.open(self.data / group["mask"]) as mask:
            weights = coverage_weights(mask, SIZE)
        glyph = np.flatnonzero(weights > 0)
        n_background = min(len(glyph), np.count_nonzero(weights == 0))
        n_cells = len(glyph) + n_background
        cells = archive["cell"][:n_cells]
        np.testing.assert_array_equal(cells[:len(glyph)], glyph)
        np.testing.assert_array_equal(weights[cells[len(glyph):]], 0)
        self.assertEqual(meta["n_glyph"], len(glyph))
        self.assertEqual(meta["n_background"], n_background)
        self.assertEqual(len(archive["h"]), len(dataset.VARIANTS) * n_cells)
        self.assertEqual(np.count_nonzero(archive["is_glyph"]), len(dataset.VARIANTS) * len(glyph))
        for vi, variant in enumerate(group["variants"]):
            rows = slice(vi * n_cells, (vi + 1) * n_cells)
            self.assertEqual(variant["variant"], dataset.VARIANTS[vi])
            with Image.open(self.data / variant["image"]) as image:
                _, hidden = FakeStates()(self.backend, image, dataset.QUESTIONS["ink"][0], [layer])
            np.testing.assert_array_equal(archive["variant"][rows], vi)
            np.testing.assert_array_equal(archive["cell"][rows], cells)
            np.testing.assert_array_equal(archive["coverage"][rows], weights[cells])
            np.testing.assert_array_equal(archive["is_glyph"][rows], weights[cells] > 0)
            np.testing.assert_array_equal(archive["h"][rows], hidden[layer][cells + 1].astype("f2"))

    def check_text(self, archive, group, meta, layer):
        self.assertEqual(len(archive["h"]), len(dataset.VARIANTS) * 4 * SPAN)
        self.assertEqual(np.count_nonzero(archive["is_final"]), 28)
        for vi, variant in enumerate(group["variants"]):
            with Image.open(self.data / variant["image"]) as image:
                for pi, (label, _, _, prompt) in enumerate(sae_collect.PROMPTS):
                    row = (4 * vi + pi) * SPAN
                    rows = slice(row, row + SPAN)
                    ids, hidden = FakeStates()(self.backend, image, prompt, [layer])
                    self.assertEqual(meta["positions"][variant["variant"]][label]["question_start"],
                                     len(ids) - SPAN)
                    np.testing.assert_array_equal(archive["variant"][rows], vi)
                    np.testing.assert_array_equal(archive["prompt"][rows], pi)
                    np.testing.assert_array_equal(archive["offset_from_end"][rows], [2, 1, 0])
                    np.testing.assert_array_equal(archive["is_final"][rows], [False, False, True])
                    np.testing.assert_array_equal(archive["token_id"][rows], ids[-SPAN:])
                    np.testing.assert_array_equal(archive["h"][rows], hidden[layer][-SPAN:].astype("f2"))

    def test_prompt_dependent_image_states(self):
        with self.assertRaisesRegex(ValueError, "Image-token states depend on the prompt"):
            sae_collect.collect_group(self.data, self.groups[0], 0, SIZE, self.backend,
                                      FakeStates(image_drift=True), (6,), (21,), 0, VISION_END)

    def test_missing_vision_end(self):
        with self.assertRaisesRegex(ValueError, "vision_end"):
            sae_collect.collect_group(self.data, self.groups[0], 0, SIZE, self.backend,
                                      FakeStates(missing_vision_end=True), (6,), (21,), 0, VISION_END)

    def test_export_collection(self):
        output = self.root / "export_activations"
        sae_collect.collect_dataset(self.data, output, self.backend, FakeStates(), {}, (6,), (21,),
                                    per_word_font=1, max_groups=2)
        shards = output / "visual"
        train, _, _ = load_text_shards(shards, 6)
        atomic_json(shards / "shards" / "s99999" / "complete.json", {"run_id": "stale"})
        data, collection = write_standin(self.root / "shapes", n_groups=10, grid=4, d=HIDDEN_SIZE)
        export = output / "shape_L6.npy"
        args = (data, collection, 6, ["train"], export)
        with patch.object(sae_collect, "atomic_json", side_effect=OSError("sidecar write failed")):
            with self.assertRaisesRegex(OSError, "sidecar write failed"):
                sae_collect.export_collection(*args, match_shards=shards)
        self.assertFalse(export.exists())
        result = sae_collect.export_collection(*args, match_shards=shards)
        tokens = np.load(export)
        self.assertEqual(tokens.shape, (len(train), HIDDEN_SIZE))
        self.assertEqual(tokens.dtype, np.float16)
        self.assertEqual(read_json(export.with_suffix(".json")), result)
        self.assertEqual(result["data"], str(data))
        self.assertEqual(result["collection"], str(collection))
        self.assertEqual(result["layer"], 6)
        self.assertEqual(result["splits"], ["train"])
        self.assertEqual(result["seed"], 0)
        self.assertEqual(result["match_shards"], str(shards))
        self.assertEqual(result["requested"], len(train))
        self.assertEqual(result["n_tokens"], len(train))
        self.assertEqual(result["sha256"], file_hash(export))
        self.assertNotIn("group_ids", result["provenance"])
        with self.assertRaisesRegex(ValueError, "Requested 1000 tokens.*576"):
            sae_collect.export_collection(*args, max_tokens=1000)
        for options in ({}, {"max_tokens": 10, "match_shards": shards}):
            with self.assertRaisesRegex(ValueError, "exactly one"):
                sae_collect.export_collection(*args, **options)


if __name__ == "__main__":
    unittest.main()
