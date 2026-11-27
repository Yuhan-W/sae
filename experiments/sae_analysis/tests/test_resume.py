"""Verify exact CPU resume, checkpoint timing, and CLI behavior."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.sae_analysis import train


def setUpModule() -> None:
    """Keep small CPU workloads from oversubscribing worker threads."""
    unittest.addModuleCleanup(torch.set_num_threads, torch.get_num_threads())
    torch.set_num_threads(1)


class ResumeTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "run dir"
        self.root.mkdir()
        self.state_path = self.root / "train_state.pt"
        rng = np.random.default_rng(9)
        self.train_h = rng.normal(size=(512, 16)).astype(np.float32)
        self.val_h = rng.normal(size=(128, 16)).astype(np.float32)
        self.config = {
            "width": 32, "k": 4, "steps": 30, "batch_size": 64, "log_every": 5, "dead_steps": 2,
        }

    def run_training(self, **options) -> tuple:
        return train.train_sae(self.train_h, self.val_h, **{**self.config, **options})

    def assert_state_dicts_equal(self, first: dict, second: dict) -> None:
        self.assertEqual(first.keys(), second.keys())
        for key in first:
            with self.subTest(tensor=key):
                self.assertTrue(torch.equal(first[key], second[key]))

    def test_exact_cpu_resume(self) -> None:
        full_model, full = self.run_training()
        with patch.object(train, "evaluate", side_effect=AssertionError("Early evaluation")):
            _, stopped = self.run_training(state_path=self.state_path, stop_at_step=17)
        self.assertIs(stopped["completed"], False)
        self.assertEqual(stopped["step"], 17)
        self.assertTrue(self.state_path.is_file())
        self.assertEqual(list(self.root.glob("*.tmp")), [])

        resumed_model, resumed = self.run_training(state_path=str(self.state_path), resume=True)
        self.assert_state_dicts_equal(full_model.state_dict(), resumed_model.state_dict())
        numerical_keys = ("step", "train_mse", "aux_loss", "dead_fraction")
        for metrics in (full, resumed):
            self.assertIs(metrics["completed"], True)
            self.assertGreater(metrics["train_seconds"], 0)
            self.assertEqual(metrics["train_seconds"], sum(s["seconds"] for s in metrics["sessions"]))
            self.assertIsNone(metrics["peak_cuda_memory_bytes"])
            for session in metrics["sessions"]:
                self.assertGreater(session["seconds"], 0)
                steps_run = session["end_step"] - session["start_step"] + 1
                self.assertEqual(session["tokens_per_second"], 64 * steps_run / session["seconds"])
                self.assertIsNone(session["peak_cuda_memory_bytes"])
            for entry in metrics["history"]:
                self.assertGreater(entry["elapsed_s"], 0)
                self.assertGreater(entry["tokens_per_s"], 0)
        for key in ("train", "val"):
            self.assertEqual(full[key], resumed[key])
        self.assertEqual(
            [[entry[key] for key in numerical_keys] for entry in full["history"]],
            [[entry[key] for key in numerical_keys] for entry in resumed["history"]],
        )
        self.assertEqual(resumed["resumed_from_step"], 17)
        self.assertEqual(resumed["sessions"][0], stopped["sessions"][0])
        self.assertEqual(
            [(s["start_step"], s["end_step"]) for s in resumed["sessions"]], [(1, 17), (18, 30)],
        )
        self.assertFalse(self.state_path.exists())
        self.assertEqual(list(self.root.glob("*.tmp")), [])

    def test_periodic_checkpoint_replaced_at_stop(self) -> None:
        with patch.object(train, "_save_training_state", wraps=train._save_training_state) as save:
            self.run_training(state_path=self.state_path, checkpoint_every=10, stop_at_step=25)
        self.assertEqual([call.args[1]["step"] for call in save.call_args_list], [10, 20, 25])
        saved = torch.load(self.state_path, map_location="cpu")
        self.assertEqual(saved["step"], 25)
        self.assertEqual([s["end_step"] for s in saved["sessions"]], [25])
        self.assertEqual(list(self.root.glob("*.tmp")), [])

    def test_zero_time_budget(self) -> None:
        _, stopped = self.run_training(state_path=self.state_path, time_budget_s=0)
        self.assertIs(stopped["completed"], False)
        self.assertEqual(stopped["step"], 1)
        self.assertEqual(stopped["history"], [])

    def test_stop_at_or_after_requested_step(self) -> None:
        self.run_training(state_path=self.state_path, stop_at_step=28)
        _, stopped = self.run_training(state_path=self.state_path, resume=True, stop_at_step=27)
        self.assertIs(stopped["completed"], False)
        self.assertEqual(stopped["step"], 29)
        _, completed = self.run_training(state_path=self.state_path, resume=True, time_budget_s=0)
        self.assertIs(completed["completed"], True)
        self.assertFalse(self.state_path.exists())

    def test_resume_rejects_mismatches(self) -> None:
        self.run_training(state_path=self.state_path, stop_at_step=2)
        with self.assertRaisesRegex(ValueError, r"lr \(saved=0\.0005, current=0\.001\)"):
            self.run_training(state_path=self.state_path, resume=True, lr=1e-3)
        self.train_h[0, 0] += 1
        with self.assertRaisesRegex(ValueError, "train_sha256"):
            self.run_training(state_path=self.state_path, resume=True)

    def test_invalid_options(self) -> None:
        for name, value in (
            ("checkpoint_every", -1), ("checkpoint_every", True),
            ("stop_at_step", 0), ("stop_at_step", 31), ("stop_at_step", True),
            ("time_budget_s", -1), ("time_budget_s", float("inf")), ("time_budget_s", float("nan")),
        ):
            with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name):
                self.run_training(state_path=self.state_path, **{name: value})
        with self.assertRaisesRegex(ValueError, "state_path"):
            self.run_training(checkpoint_every=5)
        with self.assertRaises(FileNotFoundError):
            self.run_training(state_path=self.state_path, resume=True)

    def test_cli_resume(self) -> None:
        args = [
            "--standin", "--standin-groups", "20", "--standin-d", "16", "--layer", "6",
            "--width", "32", "--k", "4", "--steps", "40", "--batch-size", "256", "--device", "cpu",
        ]
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            train.main([*args, "--output", str(self.root), "--stop-at-step", "20"])
        self.assertEqual(stdout.getvalue(),
                         f"Stopped at step 20/40; state saved to {self.state_path}. Rerun with --resume.\n")
        self.assertTrue(self.state_path.is_file())
        output_names = ("sae.pt", "config.json", "metrics.json")
        for name in output_names:
            self.assertFalse((self.root / name).exists())

        full_output = self.root / "uninterrupted"
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            train.main([*args, "--output", str(self.root), "--resume"])
            train.main([*args, "--output", str(full_output)])
        self.assertEqual([line.split()[:2] for line in stdout.getvalue().splitlines()],
                         [["Val", "FVU"], ["Val", "FVU"]])
        for name in output_names:
            self.assertTrue((self.root / name).is_file())
        self.assertFalse(self.state_path.exists())
        saved = torch.load(self.root / "sae.pt", map_location="cpu")
        full = torch.load(full_output / "sae.pt", map_location="cpu")
        self.assert_state_dicts_equal(saved["state_dict"], full["state_dict"])

        def reject_constant(value: str) -> None:
            raise ValueError(value)

        metrics = json.loads((self.root / "metrics.json").read_text(encoding="utf-8"),
                             parse_constant=reject_constant)
        self.assertIs(metrics["completed"], True)
        self.assertEqual(len(metrics["sessions"]), 2)
        self.assertEqual(metrics["resumed_from_step"], 20)

    def test_cli_resume_errors(self) -> None:
        args = ["--standin", "--layer", "6", "--output", str(self.root), "--resume"]
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
            train.main([*args, "--overwrite"])
        self.assertEqual(error.exception.code, 2)
        self.assertIn("--resume cannot be used with --overwrite", stderr.getvalue())
        with self.assertRaises(FileNotFoundError):
            train.main(args)


if __name__ == "__main__":
    unittest.main()
