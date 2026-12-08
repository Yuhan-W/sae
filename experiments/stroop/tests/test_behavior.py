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
        self.last_candidates = None

    def prepare(self, image, questions):
        assert image.mode == "RGB" and len(questions) == 1
        return hashlib.sha256(image.tobytes()).digest(), questions[0]

    def score(self, inputs, candidates):
        self.calls += 1
        image_hash, prompt = inputs
        log_probs = [-np.log(len(candidates)) - 1.0
                     - np.float32(hashlib.sha256(image_hash + (prompt + c).encode()).digest()[0]) / 64
                     for c in candidates]
        self.last_candidates = list(candidates)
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
        self.assertEqual(read_json(output / "run.json")["spec"]["config"]["case_forms"],
                         ["lower", "capitalized"])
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
            self.assertEqual(set(row["surface_log_probs"]),
                             {form for c in row["candidates"] for form in behavior.surface_forms(c)})
            self.assertEqual(set(row["n_tokens"]), set(row["surface_log_probs"]))
            for candidate in row["candidates"]:
                self.assertAlmostEqual(row["log_probs"][candidate], np.logaddexp(
                    row["surface_log_probs"][candidate], row["surface_log_probs"][candidate.capitalize()]),
                    delta=1e-12)
            self.assertGreater(row["candidate_mass"], 0)
            self.assertLessEqual(row["candidate_mass"], 1)
            self.assertEqual(row["prediction"], max(row["candidates"], key=row["log_probs"].get))
            self.assertEqual(row["correct"], row["prediction"] == row["answer"])
        expected_surfaces = [form for candidate in rows[-1]["candidates"]
                             for form in behavior.surface_forms(candidate)]
        self.assertEqual(backend.last_candidates, expected_surfaces)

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

        old_output = self.root / "old-format-scores"
        behavior.score_dataset(self.data, old_output, FakeBackend(), {"model": "fake"},
                               splits=("test_iid",), max_groups=1)
        run_path = old_output / "run.json"
        run_config = read_json(run_path)
        run_config["spec"]["config"].pop("case_forms")
        run_path.write_text(json.dumps(run_config), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "configuration/source changed"):
            behavior.score_dataset(self.data, old_output, FakeBackend(), {"model": "fake"},
                                   splits=("test_iid",), max_groups=1)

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
    candidates = ["red", "blue", "green", "yellow", "purple", "orange"]
    answer_logp = logp
    values = {candidate: -4.0 for candidate in candidates}
    values[answer] = answer_logp
    if word in candidates and word != answer:
        values[word] = word_logp
    return {"group_id": group, "split": "test_iid", "word": word, "ink": ink, "font": font,
            "template": template, "question": question, "condition": condition, "answer": answer,
            "prediction": answer if correct else prediction, "correct": correct,
            "log_probs": values}


class SummaryTests(unittest.TestCase):
    def test_capitalized_surface_can_win(self):
        surfaces = [form for candidate in ("red", "blue")
                    for form in behavior.surface_forms(candidate)]
        surface_scores = [-5.0, -0.1, -5.0, -2.0]
        _, merged = behavior.merge_surface_scores(("red", "blue"), surfaces, surface_scores)
        self.assertEqual(max(merged, key=merged.get), "red")
        self.assertGreater(surface_scores[1], surface_scores[0])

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
        self.assertEqual(summary["accuracy"]["test_iid/ink/incongruent"]["mean_logp_correct"], -5.0)
        self.assertIsNone(summary["accuracy"]["test_iid/ink/incongruent"]["mean_candidate_mass"])
        self.assertEqual(summary["per_ink"]["test_iid/incongruent/blue"], 0.5)
        errors = summary["stroop_errors"]["test_iid"]
        self.assertEqual(errors, {"n_rows": 4, "n_errors": 2, "n_name_word": 1,
                                  "fraction_errors_name_word": 0.5, "mean_conflict_margin": 1.75})
        interference = summary["interference"]["test_iid"]
        self.assertEqual((interference["n_color_groups"], interference["n_neutral_groups"],
                          interference["n_rows_without_reference"]), (2, 2, 1))
        self.assertAlmostEqual(summary["interference_raw"]["test_iid"]["estimate"], -2.5, delta=1e-12)
        self.assertAlmostEqual(interference["estimate"], -2.050072985671533, delta=1e-12)
        self.assertLessEqual(interference["ci95"][0], interference["estimate"])
        self.assertGreaterEqual(interference["ci95"][1], interference["estimate"])
        self.assertAlmostEqual(summary["accuracy"]["test_iid/ink/incongruent"]
                               ["mean_p_correct_normalized"], 0.1493950970273719, delta=1e-12)
        reverse = summary["reverse_effect"]["test_iid"]
        self.assertAlmostEqual(reverse["estimate"], -1.0177327606530755, delta=1e-12)
        self.assertLessEqual(reverse["ci95"][0], reverse["estimate"])
        self.assertGreaterEqual(reverse["ci95"][1], reverse["estimate"])
        self.assertAlmostEqual(summary["reverse_effect_raw"]["test_iid"]["estimate"], -2.0, delta=1e-12)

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
