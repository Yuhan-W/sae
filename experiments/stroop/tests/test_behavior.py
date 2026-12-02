"""Test Stroop scoring, resume, and summaries without loading a model."""

from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from experiments.stroop import behavior, dataset
from experiments.visual_binding.common import complete_shard, read_json


class FakeBackend:
    def __init__(self):
        self.calls = 0

    def prepare(self, image, questions):
        assert image.mode == "RGB" and len(questions) == 1
        return hashlib.sha256(image.tobytes()).digest(), questions[0]

    def score(self, inputs, candidates):
        self.calls += 1
        image_hash, prompt = inputs
        log_probs = [-np.float32(hashlib.sha256(image_hash + (prompt + c).encode()).digest()[0])
                     for c in candidates]
        return {"log_probs": log_probs, "token_ids": [[i + 1] for i in range(len(candidates))],
                "prediction": candidates[int(np.argmax(log_probs))]}


class ScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        cls.data = cls.root / "stimuli"
        cls.manifest = dataset.generate(cls.data, splits=["test_iid"])

    def test_plan_rows(self):
        for kind, expected in (("color", 26), ("neutral", 26), ("letters", 12)):
            with self.subTest(kind=kind):
                group = next(g for g in self.manifest["groups"] if g["word_type"] == kind)
                config = self.manifest["config"]
                rows = behavior.plan_rows(group, config)
                self.assertEqual(len(rows), expected)
                expected_order = [(variant["variant"], question, template)
                                  for variant in group["variants"] for question in ("ink", "word")
                                  if variant[f"{question}_answer"] is not None for template in (0, 1)]
                self.assertEqual([(r["variant"], r["question"], r["template"]) for r in rows],
                                 expected_order)
                for row in rows:
                    question, template = row["question"], row["template"]
                    self.assertIn(row["answer"], row["candidates"])
                    self.assertEqual(row["prompt"], config["questions"][question][template])
                self.assertEqual([r["question"] for r in rows if r["variant"] == "black"],
                                 [] if kind == "letters" else ["word", "word"])
                if kind == "letters":
                    self.assertEqual({row["question"] for row in rows}, {"ink"})

    def test_scoring_shards_resume_and_summary_cli(self):
        output = self.root / "scores"
        backend = FakeBackend()
        args = (self.data, output, backend, {"model": "fake"}, ("test_iid",))
        run_id = behavior.score_dataset(*args, max_groups=2)
        self.assertEqual(backend.calls, 52)
        self.assertEqual(read_json(output / "run.json")["run_id"], run_id)
        pending = output / "groups" / self.manifest["groups"][2]["group_id"]
        pending.mkdir()
        (pending / "rows.json").write_text("[]", encoding="utf-8")
        warning = io.StringIO()
        with redirect_stdout(warning):
            rows = behavior.load_rows(output)
        self.assertIn("ignored 1 incomplete", warning.getvalue())
        self.assertEqual(len(rows), 52)
        for row in rows:
            self.assertEqual(set(row["log_probs"]), set(row["candidates"]))
            self.assertEqual(row["n_tokens"], dict.fromkeys(row["candidates"], 1))
            self.assertEqual(row["prediction"], max(row["candidates"], key=row["log_probs"].get))
            self.assertEqual(row["correct"], row["prediction"] == row["answer"])

        result = subprocess.run([sys.executable, "-m", "experiments.stroop.behavior", "summarize",
                                 "--scores", str(output), "--n-boot", "10"],
                                check=True, capture_output=True, text=True)
        self.assertIn("Gate:", result.stdout)
        self.assertIn("test_iid interference:", result.stdout)

        def reject_constant(value):
            raise ValueError(f"Invalid JSON constant: {value}")

        summary = json.loads((output / "summary.json").read_text(encoding="utf-8"),
                             parse_constant=reject_constant)
        self.assertEqual(summary["n_rows"], 52)
        self.assertIsNone(summary["interference"]["test_iid"]["estimate"])

        with redirect_stdout(io.StringIO()):
            self.assertEqual(behavior.score_dataset(*args), run_id)
        expected = sum(len(behavior.plan_rows(group, self.manifest["config"]))
                       for group in self.manifest["groups"])
        self.assertEqual(backend.calls, expected)
        for group in self.manifest["groups"]:
            self.assertTrue(complete_shard(output / "groups" / group["group_id"], run_id))
        self.assertEqual(len(behavior.load_rows(output)), expected)
        self.assertEqual(behavior.score_dataset(*args), run_id)
        self.assertEqual(backend.calls, expected)
        with self.assertRaisesRegex(ValueError, "configuration/source changed"):
            behavior.score_dataset(*args, templates=(0,))

    def test_resume_rejects_changed_model_seed(self):
        output = self.root / "seed-scores"
        backend = FakeBackend()
        behavior.score_dataset(self.data, output, backend, {"model": "fake", "seed": 1},
                               splits=("test_iid",), max_groups=1)
        with self.assertRaisesRegex(ValueError, "configuration/source changed"):
            behavior.score_dataset(self.data, output, backend, {"model": "fake", "seed": 2},
                                   splits=("test_iid",), max_groups=1)

    def test_invalid_split_selection(self):
        for splits in ((), ("dev",)):
            with self.subTest(splits=splits), self.assertRaises(ValueError):
                behavior.score_dataset(self.data, self.root / "unused", FakeBackend(), {}, splits=splits)


def make_row(group, question, condition, logp, *, ink="blue", font="font-a", template=0,
             correct=True, prediction=None, word_logp=-2.0):
    word = "garden" if condition == "neutral" else "red"
    answer = ink if question == "ink" else word
    return {"group_id": group, "split": "test_iid", "word": word, "ink": ink, "font": font,
            "template": template, "question": question, "condition": condition, "answer": answer,
            "prediction": answer if correct else prediction, "correct": correct,
            "log_probs": {word: word_logp, answer: logp}}


class SummaryTests(unittest.TestCase):
    def test_hand_computed_summary(self):
        rows = [
            make_row("c1", "ink", "incongruent", -4.0, correct=False, prediction="red", word_logp=-1.0),
            make_row("c1", "ink", "incongruent", -2.0, template=1, word_logp=-3.0),
            make_row("c2", "ink", "incongruent", -6.0, correct=False, prediction="green", word_logp=-7.0),
            make_row("c2", "ink", "incongruent", -8.0, font="font-b"),
            make_row("n1", "ink", "neutral", -1.0),
            make_row("n1", "ink", "neutral", -1.0, template=1),
            make_row("n2", "ink", "neutral", -3.0),
            make_row("n2", "ink", "neutral", -3.0, template=1),
            make_row("c1", "word", "congruent", -1.0),
            make_row("c1", "word", "incongruent", -4.0),
            make_row("c1", "word", "incongruent", -2.0),
            make_row("c1", "word", "congruent", -3.0, template=1),
            make_row("c1", "word", "incongruent", -3.0, template=1),
            make_row("c2", "word", "congruent", -1.0),
            make_row("c2", "word", "incongruent", -4.0),
        ]
        summary = behavior.summarize(rows, n_boot=200, seed=5)
        self.assertEqual(summary, behavior.summarize(rows, n_boot=200, seed=5))
        self.assertEqual(summary["accuracy"]["test_iid/ink/incongruent"],
                         {"n_rows": 4, "n_groups": 2, "accuracy": 0.5, "mean_logp_correct": -5.0})
        self.assertEqual(summary["per_ink"]["test_iid/incongruent/blue"], 0.5)
        errors = summary["stroop_errors"]["test_iid"]
        self.assertEqual(errors, {"n_rows": 4, "n_errors": 2, "n_name_word": 1,
                                  "fraction_errors_name_word": 0.5, "mean_conflict_margin": 1.75})
        interference = summary["interference"]["test_iid"]
        self.assertEqual((interference["n_color_groups"], interference["n_neutral_groups"],
                          interference["n_rows_without_reference"]), (2, 2, 1))
        for effect, expected in ((interference, -2.5), (summary["reverse_effect"]["test_iid"], -2.0)):
            self.assertAlmostEqual(effect["estimate"], expected, delta=1e-12)
            self.assertLessEqual(effect["ci95"][0], expected)
            self.assertGreaterEqual(effect["ci95"][1], expected)

    def test_single_cue_gate(self):
        for color, reading in ((9, 9), (8, 10), (10, 8)):
            with self.subTest(color=color, reading=reading):
                rows = [make_row(f"l{i}", "ink", "letters", -1.0, correct=i < color) for i in range(10)]
                rows.extend(make_row(f"b{i}", "word", "black", -1.0, correct=i < reading) for i in range(10))
                self.assertEqual(behavior.summarize(rows)["gate"], {
                    "single_cue_color": color / 10, "single_cue_reading": reading / 10,
                    "passed": color >= 9 and reading >= 9,
                })
        self.assertIsNone(behavior.summarize([])["gate"])


if __name__ == "__main__":
    unittest.main()
