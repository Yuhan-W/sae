"""Test Q2 Stroop glyph pooling and shard capture without a model."""

from contextlib import redirect_stdout
import hashlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from experiments.stroop import capture, dataset
from experiments.visual_binding.common import complete_shard, read_json

IMAGE_ID = 10
COLOR_ID = 11
HIDDEN_SIZE = 4


class FakeTokenizer:
    def encode(self, text, add_special_tokens):
        assert text == " color" and not add_special_tokens
        return [COLOR_ID]


class FakeStates:
    def __init__(self, glyph_drift=False):
        self.calls = 0
        self.glyph_drift = glyph_drift

    def __call__(self, _backend, image, prompt, layers):
        self.calls += 1
        assert image.mode == "RGB"
        prompts = tuple(prompt for prompts in dataset.QUESTIONS.values() for prompt in prompts)
        prompt_index = prompts.index(prompt)
        n_image = (image.width // dataset.TOKEN_PX) ** 2
        ids = [0] + [IMAGE_ID] * n_image + [COLOR_ID if prompt_index < 2 else 1, 2]
        value = hashlib.sha256(image.tobytes()).digest()[0]
        states = {}
        for layer in layers:
            hidden = np.full((len(ids), HIDDEN_SIZE), value + layer, dtype=np.float32)
            if self.glyph_drift:
                hidden[1:n_image + 1] += prompt_index
            hidden[-2:] += prompt_index
            hidden[-2:, -1] += 100_000
            states[layer] = hidden
        return ids, states


class CaptureTests(unittest.TestCase):
    def test_coverage_and_pooling(self):
        mask = np.zeros((448, 448), dtype=np.uint8)
        mask[:28, 28:56] = 255
        mask[28:42, 56:84] = 255
        weights = capture.coverage_weights(Image.fromarray(mask), 448)
        expected = np.zeros(256, dtype=np.float32)
        expected[1] = 1
        expected[18] = 0.5
        self.assertEqual(weights.dtype, np.float32)
        np.testing.assert_array_equal(weights, expected)

        hidden = np.arange(258, dtype=np.float32).reshape(-1, 1)
        pooled = capture.pool_sites({3: hidden}, {"image": list(range(256)), "b": 256, "c": 257},
                                    weights)
        np.testing.assert_allclose(pooled["a_L3"], [10 / 1.5])
        np.testing.assert_array_equal(pooled["b_L3"], [256])
        np.testing.assert_array_equal(pooled["c_L3"], [257])

    def test_site_positions(self):
        ids = [0] + [IMAGE_ID] * 256 + [COLOR_ID, 2]
        expected = {"image": list(range(1, 257)), "b": 257, "c": 258}
        self.assertEqual(capture.site_positions(ids, IMAGE_ID, COLOR_ID), expected)
        self.assertEqual(capture.site_positions(ids[:-2] + [1, 2], IMAGE_ID, None),
                         {**expected, "b": None})
        for invalid in (ids[:-2] + [1, 2], ids + [COLOR_ID]):
            with self.assertRaisesRegex(ValueError, 'one " color" token'):
                capture.site_positions(invalid, IMAGE_ID, COLOR_ID)
        with self.assertRaisesRegex(ValueError, "256 image tokens"):
            capture.site_positions(ids[2:], IMAGE_ID, COLOR_ID)

    def test_capture_shards_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, output = root / "data", root / "acts"
            manifest = dataset.generate(data, size=224, splits=("test_iid",))
            backend = SimpleNamespace(
                model=SimpleNamespace(config=SimpleNamespace(image_token_id=IMAGE_ID)),
                processor=SimpleNamespace(tokenizer=FakeTokenizer()),
            )
            states = FakeStates()
            args = (data, output, backend, states, {"model": "fake"}, ("test_iid",))
            layers = (0, 3)
            run_id = capture.capture_dataset(*args, layers, max_groups=2)
            self.assertEqual(states.calls, 48)
            self.assertEqual(len(list((output / "groups").iterdir())), 2)
            for group in manifest["groups"][:2]:
                folder = output / "groups" / group["group_id"]
                self.assertTrue(complete_shard(folder, run_id))
                meta = read_json(folder / "meta.json")
                self.assertEqual(meta["inks"], list(dataset.COLOR_WORDS))
                self.assertEqual(meta["site_a_max_abs_diff"], 0)
                self.assertEqual(meta["n_glyph_tokens"] + meta["n_background_tokens"], 64)
                self.assertGreater(meta["coverage_sum"], 0)
                self.assertEqual(meta["positions"]["ink_t0"],
                                 {"b": 65, "c": 66, "image_first": 1, "image_last": 64})
                self.assertIsNone(meta["positions"]["word_t1"]["b"])
                with np.load(folder / "acts.npz") as archive:
                    sites = ("a", "b_ink_t0", "b_ink_t1", "c_ink_t0", "c_ink_t1",
                             "c_word_t0", "c_word_t1")
                    self.assertEqual(set(archive.files), {f"{s}_L{l}" for s in sites for l in layers})
                    expected = []
                    for ink in dataset.COLOR_WORDS:
                        variant = next(v for v in group["variants"] if v["variant"] == ink)
                        with Image.open(data / variant["image"]) as image:
                            expected.append(hashlib.sha256(image.tobytes()).digest()[0])
                    expected = np.repeat(np.asarray(expected)[:, None], HIDDEN_SIZE, axis=1)
                    for key in archive.files:
                        self.assertEqual(archive[key].shape, (6, HIDDEN_SIZE))
                        self.assertEqual(archive[key].dtype, np.float32)
                    np.testing.assert_allclose(archive["a_L0"], expected, rtol=1e-6)
                    expected[:, -1] += 100_000
                    np.testing.assert_array_equal(archive["b_ink_t1_L0"], expected + 1)
                    np.testing.assert_array_equal(archive["c_word_t1_L3"], expected + 6)

            with redirect_stdout(io.StringIO()):
                self.assertEqual(capture.capture_dataset(*args, layers), run_id)
            expected_calls = len(manifest["groups"]) * 24
            self.assertEqual(states.calls, expected_calls)
            self.assertEqual(capture.capture_dataset(*args, layers), run_id)
            self.assertEqual(states.calls, expected_calls)
            with self.assertRaisesRegex(ValueError, "configuration/source changed"):
                capture.capture_dataset(*args, (0,))

            drift_output = root / "drift"
            capture.capture_dataset(data, drift_output, backend, FakeStates(glyph_drift=True),
                                    {}, ("test_iid",), (0,), max_groups=1)
            group = manifest["groups"][0]
            meta = read_json(drift_output / "groups" / group["group_id"] / "meta.json")
            self.assertAlmostEqual(meta["site_a_max_abs_diff"], 3, places=4)

            def nonfinite_states(backend, image, prompt, layers):
                ids, hidden = states(backend, image, prompt, layers)
                if prompt == dataset.QUESTIONS["word"][1]:
                    hidden[0][1, 0] = np.inf
                return ids, hidden

            invalid_output = root / "invalid"
            with self.assertRaisesRegex(ValueError, "Non-finite activation.*word_t1"):
                capture.capture_dataset(data, invalid_output, backend, nonfinite_states,
                                        {}, ("test_iid",), (0,), max_groups=1)
            self.assertFalse((invalid_output / "groups" / group["group_id"]).exists())
