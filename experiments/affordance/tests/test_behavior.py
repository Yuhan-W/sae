"""Test phase 0 scoring without loading a model."""

from contextlib import redirect_stdout
import hashlib
from io import StringIO
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from experiments.affordance import behavior, dataset
from experiments.visual_binding.common import complete_shard, read_json


class FakeBackend:
    def __init__(self):
        self.calls = 0

    def prepare(self, image, prompts):
        assert image.mode == "RGB" and len(prompts) == 1
        return hashlib.sha256(image.tobytes()).digest(), prompts[0]

    def score(self, inputs, surfaces):
        self.calls += 1
        assert len(surfaces) == len(set(surfaces)) == 4
        image_hash, prompt = inputs
        scores = [-2 - hashlib.sha256(image_hash + (prompt + surface).encode()).digest()[0] / 64
                  for surface in surfaces]
        return {"log_probs": scores, "token_ids": [[i] for i in range(4)]}


class ScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        cls.data = cls.root / "stimuli"
        cls.manifest = dataset.generate(cls.data, splits=["dev"])

    def test_plan_rows(self):
        group = self.manifest["groups"][0]
        config = self.manifest["config"]
        rows = behavior.plan_rows(group, config)
        expected_order = list(itertools.product(behavior.PRIMARY_IMAGES, behavior.JUDGMENTS, ("A", "B")))
        self.assertEqual(len(rows), 42)
        self.assertEqual([(r["image_name"], r["judgment"], r["template"]) for r in rows], expected_order)
        prompts = config["prompts"]
        for row in rows:
            judgment = row["judgment"]
            spec = group["images"][row["image_name"]]
            answer = {
                "reach_pos": "yes" if spec["reach"] else "no",
                "reach_neg": "no" if spec["reach"] else "yes",
                "position": spec["relative_side"].lower(),
            }[judgment]
            self.assertEqual(row["answer"], answer)
            self.assertEqual(row["prompt"], prompts["preamble"] + " " + prompts[judgment][row["template"]])

    def test_scoring_resume_and_describe(self):
        backend = FakeBackend()
        output = self.root / "scores"
        args = (self.data, output, backend, {"model": "fake"}, ("dev",))
        run_id = behavior.score_dataset(*args, max_groups=1)
        self.assertEqual(backend.calls, 42)
        self.assertEqual(behavior.score_dataset(*args, max_groups=1), run_id)
        self.assertEqual(backend.calls, 84)
        self.assertEqual(behavior.score_dataset(*args), run_id)
        self.assertEqual(backend.calls, 1260)
        self.assertEqual(behavior.score_dataset(*args), run_id)
        self.assertEqual(backend.calls, 1260)
        folders = list((output / "groups").iterdir())
        self.assertEqual(len(folders), 30)
        self.assertTrue(all(complete_shard(folder, run_id) for folder in folders))
        (folders[0] / "complete.json").unlink()
        warning = StringIO()
        with redirect_stdout(warning):
            self.assertEqual(len(behavior.load_rows(output)), 1218)
        self.assertIn("ignored 1 incomplete", warning.getvalue())
        self.assertEqual(behavior.score_dataset(*args), run_id)
        self.assertEqual(backend.calls, 1302)
        rows = behavior.load_rows(output)
        expected_order = list(itertools.product(
            sorted(group["group_id"] for group in self.manifest["groups"]),
            behavior.PRIMARY_IMAGES, behavior.JUDGMENTS, ("A", "B"),
        ))
        self.assertEqual([(r["group_id"], r["image_name"], r["judgment"], r["template"]) for r in rows],
                         expected_order)

        for row in rows:
            a, b = row["candidates"]
            self.assertEqual(row["surfaces"], [a, a.capitalize(), b, b.capitalize()])
            scores = row["surface_log_probs"]
            merged = row["merged_log_probs"]
            norm = row["normalized_log_probs"]
            for candidate in (a, b):
                self.assertAlmostEqual(merged[candidate], np.logaddexp(scores[candidate],
                                                                      scores[candidate.capitalize()]))
                self.assertAlmostEqual(norm[candidate], merged[candidate] - np.logaddexp(merged[a], merged[b]))
            self.assertAlmostEqual(math.exp(norm[a]) + math.exp(norm[b]), 1, delta=1e-9)
            self.assertAlmostEqual(row["margin"], norm[a] - norm[b])
            self.assertAlmostEqual(row["candidate_mass"], sum(map(math.exp, scores.values())))
            self.assertEqual(row["token_ids"], {surface: [i] for i, surface in enumerate(row["surfaces"])})
            self.assertEqual(row["n_tokens"], dict.fromkeys(row["surfaces"], 1))
            polarity = row["polarity"]
            self.assertEqual(row["aligned_margin"], polarity * row["margin"] if polarity else None)
            self.assertEqual(row["prediction"], a if merged[a] >= merged[b] else b)
            self.assertEqual(row["correct"], row["prediction"] == row["answer"])
            self.assertEqual(row["tie"], merged[a] == merged[b])

        summary = behavior.describe(rows)
        json.dumps(summary, allow_nan=False)
        dev = summary["dev"]
        self.assertEqual((dev["n_groups"], dev["n_rows"]), (30, 1260))
        for judgment, templates in dev["accuracy"].items():
            for template, accuracy in templates.items():
                correct = [r["correct"] for r in rows if (r["judgment"], r["template"]) == (judgment, template)]
                self.assertEqual(accuracy, sum(correct) / len(correct))
        for judgment in behavior.POLARITY:
            by_truth = {}
            for truth in (True, False):
                correct = [r["correct"] for r in rows if r["judgment"] == judgment and r["reach"] == truth]
                by_truth[str(truth).lower()] = sum(correct) / len(correct)
            self.assertEqual(dev["reach_accuracy"][judgment]["by_reach"], by_truth)
            self.assertEqual(dev["reach_accuracy"][judgment]["balanced_accuracy"], sum(by_truth.values()) / 2)
        for flag in (True, False):
            correct = [r["correct"] for r in rows if r["judgment"] == "position" and r["half_disagrees"] == flag]
            self.assertEqual(dev["position_accuracy_by_half_disagrees"][str(flag).lower()],
                             sum(correct) / len(correct))
        result = subprocess.run([sys.executable, "-m", "experiments.affordance.behavior", "describe",
                                 "--scores", str(output)], check=True, capture_output=True, text=True)
        self.assertIn("reach_pos", result.stdout)
        self.assertEqual(read_json(output / "describe.json"), summary)

    def test_hybrids(self):
        output = self.root / "hybrid-scores"
        behavior.score_dataset(self.data, output, FakeBackend(), {}, ("dev",),
                               image_names=behavior.ALL_IMAGES, max_groups=1)
        rows = behavior.load_rows(output)
        self.assertEqual(len(rows), 66)
        self.assertEqual(tuple(dict.fromkeys(row["image_name"] for row in rows)), behavior.ALL_IMAGES)

    def test_invalid_split(self):
        with self.assertRaisesRegex(ValueError, "Splits absent from dataset"):
            behavior.score_dataset(self.data, self.root / "unused", FakeBackend(), {}, ("train",))

    def test_dataset_id_mismatch(self):
        output = self.root / "wrong-dataset"
        actual = self.manifest["dataset_id"]
        with self.assertRaisesRegex(ValueError, f"Dataset ID mismatch: expected wrong, found {actual}"):
            behavior.score_dataset(self.data, output, FakeBackend(), {}, ("dev",),
                                   expected_dataset_id="wrong")
        self.assertFalse(output.exists())

    def test_selected_groups(self):
        output = self.root / "selected-groups"
        backend = FakeBackend()
        group_ids = ["dev_c02_r1", "dev_c00_r0"]
        args = (self.data, output, backend, {}, ("dev",))
        with self.assertRaisesRegex(ValueError, "unknown-a, unknown-b"):
            behavior.score_dataset(*args, group_ids=["unknown-a", "unknown-b"])
        self.assertFalse(output.exists())

        expected = self.manifest["dataset_id"]
        run_id = behavior.score_dataset(*args, max_groups=1, expected_dataset_id=expected,
                                        group_ids=group_ids)
        self.assertEqual({folder.name for folder in (output / "groups").iterdir()}, {group_ids[0]})
        self.assertEqual(backend.calls, 42)
        self.assertEqual(behavior.score_dataset(*args, expected_dataset_id=expected,
                                                group_ids=group_ids), run_id)
        folders = list((output / "groups").iterdir())
        self.assertEqual({folder.name for folder in folders}, set(group_ids))
        self.assertTrue(all(complete_shard(folder, run_id) for folder in folders))
        self.assertEqual(backend.calls, 84)

    def test_score_cli_requires_dataset_id(self):
        result = subprocess.run([sys.executable, "-m", "experiments.affordance.behavior", "score",
                                 "--data", str(self.data), "--output", str(self.root / "cli-scores"),
                                 "--revision", "test"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("the following arguments are required: --expect-dataset-id", result.stderr)

    def test_ties_and_nonfinite_scores(self):
        class ConstantBackend(FakeBackend):
            def score(self, inputs, surfaces):
                return {"log_probs": [self.value] * 4, "token_ids": [[i] for i in range(4)]}

        backend = ConstantBackend()
        backend.value = -2.0
        output = self.root / "tie-scores"
        behavior.score_dataset(self.data, output, backend, {}, ("dev",), max_groups=1)
        for row in behavior.load_rows(output):
            self.assertTrue(row["tie"])
            self.assertEqual(row["prediction"], row["candidates"][0])
        for value in (math.nan, math.inf, -math.inf, 1000.0):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "finite"):
                backend.value = value
                behavior.score_dataset(self.data, self.root / "invalid-scores", backend, {},
                                       ("dev",), max_groups=1)

    def test_large_shared_negative_offset(self):
        class FixedBackend(FakeBackend):
            def prepare(self, image, prompts):
                return prompts[0]

            def score(self, inputs, surfaces):
                return {"log_probs": self.scores, "token_ids": [[i] for i in range(4)]}

        backend = FixedBackend()
        row = behavior.plan_rows(self.manifest["groups"][0], self.manifest["config"])[0]
        offset = -1e16
        for delta in (0.0, -2.0):
            with self.subTest(delta=delta):
                backend.scores = [offset, offset + delta, offset, offset]
                scored = behavior._score_row(row, None, backend)
                yes_mass = 1 + math.exp(delta)
                total_mass = yes_mass + 2
                norm = scored["normalized_log_probs"]
                self.assertAlmostEqual(math.exp(norm["yes"]), yes_mass / total_mass, delta=1e-9)
                self.assertAlmostEqual(math.exp(norm["yes"]) + math.exp(norm["no"]), 1, delta=1e-9)
                self.assertAlmostEqual(scored["margin"], math.log(yes_mass / 2))
                self.assertEqual(scored["aligned_margin"], scored["margin"])
                self.assertEqual(scored["merged_log_probs"], {"yes": offset, "no": offset})
                self.assertEqual(scored["candidate_mass"], 0.0)
                self.assertEqual(scored["prediction"], "yes" if delta == 0 else "no")
                self.assertEqual(scored["tie"], delta == 0)
