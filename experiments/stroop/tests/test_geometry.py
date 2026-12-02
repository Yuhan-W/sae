"""Test Q2 Stroop geometry with synthetic four-dimensional activation shards."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.stroop import dataset, geometry
from experiments.visual_binding.common import atomic_json, atomic_npz, finish_shard, read_json

RUN_ID = "synthetic-acts"
LAYERS = (0, 3)


def write_shard(root, name, split, kind, direction, *, drift=0):
    folder = root / "groups" / name
    meta = {"group_id": name, "split": split, "word_type": kind,
            "word": {"color": "red", "neutral": "chair", "letters": dataset.LETTERS}[kind],
            "inks": list(dataset.COLOR_WORDS), "site_a_max_abs_diff": drift}
    states = np.outer(np.arange(len(dataset.COLOR_WORDS)), direction).astype(np.float32)
    atomic_npz(folder / "acts.npz", **{f"{site}_L{layer}": states for site in geometry.SITE_KEYS
                                       for layer in LAYERS})
    atomic_json(folder / "meta.json", meta)
    finish_shard(folder, RUN_ID, ["acts.npz", "meta.json"])


class GeometryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.acts, self.output = root / "acts", root / "geometry"
        atomic_json(self.acts / "run.json", {"run_id": RUN_ID, "spec": {
            "config": {"layers": LAYERS, "dataset_id": "synthetic-data"}}})
        write_shard(self.acts, "n1", "dev", "neutral", [1, 0, 0, 0])
        write_shard(self.acts, "n2", "dev", "neutral", [3, 0, 0, 0])
        write_shard(self.acts, "l1", "dev", "letters", [1, 1, 0, 0])
        write_shard(self.acts, "c0", "dev", "color", [0, 1, 0, 0])
        write_shard(self.acts, "n3", "test_iid", "neutral", [2, 0, 0, 0])
        write_shard(self.acts, "c1", "test_iid", "color", [0, 2, 0, 0], drift=0.125)
        write_shard(self.acts, "c2", "test_iid", "color", [0, 3, 0, 0])
        write_shard(self.acts, "l2", "test_font", "letters", [1, 1, 0, 0])
        (self.acts / "groups" / "pending").mkdir()

    def test_geometry(self):
        records = geometry.load_acts(self.acts)
        self.assertEqual(len(records), 8)
        self.assertEqual(records[0]["arrays"]["a_L0"].dtype, np.float32)
        summary = geometry.run_geometry(self.acts, self.output, n_boot=25, seed=10)
        self.assertEqual(summary, read_json(self.output / "geometry_summary.json"))
        self.assertEqual(summary, geometry.run_geometry(self.acts, self.output, n_boot=25, seed=10))
        metadata = read_json(self.output / "directions.json")
        self.assertEqual(metadata, {"layers": list(LAYERS), "site_keys": list(geometry.SITE_KEYS),
                                   "inks": list(dataset.COLOR_WORDS), "n_neutral_dev_groups": 2,
                                   "n_letters_dev_groups": 1, "dataset_id": "synthetic-data",
                                   "acts_run_id": RUN_ID})
        with np.load(self.output / "directions.npz") as archive:
            self.assertEqual(len(archive.files), 7 * 2 * 30 * 2)
            self.assertEqual(archive["a_L0_red_blue"].dtype, np.float32)
            np.testing.assert_array_equal(archive["a_L0_red_blue"], [2, 0, 0, 0])
            np.testing.assert_array_equal(archive["a_L0_blue_red"], [-2, 0, 0, 0])
            np.testing.assert_array_equal(archive["letters_a_L0_red_blue"], [1, 1, 0, 0])
        self.assertEqual(summary["site_a_identity"]["max_abs_diff"], 0.125)
        self.assertEqual(summary["group_counts"], {
            "dev": {"letters": 1, "neutral": 2, "cong_to_incong": 1, "incong_to_cong": 1,
                    "incong_to_incong": 1},
            "test_iid": {"letters": 0, "neutral": 1, "cong_to_incong": 2, "incong_to_cong": 2,
                         "incong_to_incong": 2},
            "test_font": {"letters": 1, "neutral": 0, "cong_to_incong": 0, "incong_to_cong": 0,
                          "incong_to_incong": 0},
        })
        self.assertEqual(summary["dev_group_counts"], {"color": 1, "neutral": 2, "letters": 1})
        encoding = summary["encoding"]["results"]["a_L0"]
        reference = encoding["test_iid/neutral"]
        self.assertEqual(reference, {"cosine": {"mean": 1, "ci95": [1, 1]},
                                     "relative_error": {"mean": 0, "ci95": [0, 0]}})
        differences = summary["differences"]["results"]["a_L0"]
        self.assertNotIn("test_iid/neutral", differences)
        for kind in ("cong_to_incong", "incong_to_cong", "incong_to_incong"):
            cell = differences[f"test_iid/{kind}"]
            self.assertEqual(cell["cosine"], {"mean": -1, "ci95": [-1, -1]})
            self.assertGreater(cell["relative_error"]["ci95"][0], 0)
        self.assertIn("test_font/letters", differences)
        self.assertAlmostEqual(summary["letters_vs_neutral"]["results"]["a_L0"], 2 ** -0.5)
        spectra = summary["mean_vs_centered_spectrum"]["results"]
        self.assertEqual(set(spectra), {"a_L0", "a_L3"})
        self.assertEqual(spectra["a_L0"]["test_iid/neutral"], {
            "n_pairs": 30, "mean_fraction": 0, "centered_top5_fractions": [1, 0, 0, 0]})

    def test_pair_types(self):
        for word_type, word, ink_from, ink_to, expected in (
            ("letters", dataset.LETTERS, "red", "blue", "letters"),
            ("neutral", "garden", "red", "blue", "neutral"),
            ("color", "red", "red", "blue", "cong_to_incong"),
            ("color", "red", "blue", "red", "incong_to_cong"),
            ("color", "red", "blue", "green", "incong_to_incong"),
        ):
            with self.subTest(expected=expected):
                self.assertEqual(geometry.pair_type(word_type, word, ink_from, ink_to), expected)

    def test_identical_changes_and_leave_one_out(self):
        changes = np.tile([2, 0, 0, 0], (5, 1))
        self.assertEqual(geometry.mean_and_spectrum(changes), {
            "n_pairs": 5, "mean_fraction": 1, "centered_top5_fractions": [0, 0, 0, 0]})
        total = np.array([9, 4, 0, 0])
        own_change = np.array([1, 2, 0, 0])
        np.testing.assert_array_equal(geometry.leave_one_out_direction(total, 3, own_change),
                                      [4, 1, 0, 0])
        with self.assertRaises(ValueError):
            geometry.leave_one_out_direction(total, 1, own_change)

    def test_zero_norm_change(self):
        write_shard(self.acts, "zero", "test_iid", "neutral", [0, 0, 0, 0])
        with self.assertRaisesRegex(ValueError, "Zero-norm"):
            geometry.run_geometry(self.acts, self.output, n_boot=10)
