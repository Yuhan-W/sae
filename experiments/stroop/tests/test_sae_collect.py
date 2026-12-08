"""Test Stroop SAE collection and shape export with fake residual states."""

from contextlib import redirect_stdout
import hashlib
from io import StringIO
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import pytest

from experiments.sae_analysis.activations import load_text_shards, write_standin
from experiments.stroop import dataset, sae_collect
from experiments.stroop.capture import coverage_weights
from experiments.visual_binding.common import atomic_json, file_hash, finish_shard, read_json
from experiments.visual_binding.model import Backend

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

    def test_check_collection(self):
        output = self.root / "check_activations"
        count = len(self.groups)
        config = {"dataset_id": self.manifest["dataset_id"], "group_ids": [g["group_id"] for g in self.groups]}
        for kind in ("visual", "text"):
            atomic_json(output / kind / "run.json", {"run_id": kind, "spec": {"config": config}})
            for i in range(count - int(kind == "text")):
                folder = output / kind / "shards" / f"s{i:05d}"
                atomic_json(folder / "meta.json", {"group_id": config["group_ids"][i]})
                finish_shard(folder, kind, ["meta.json"])
        args = ["sae_collect", "check", "--data", str(self.data), "--output", str(output),
                "--per-word-font", "1"]
        with patch("sys.argv", args), redirect_stdout(StringIO()) as logs:
            with self.assertRaises(SystemExit) as error:
                sae_collect.main()
        self.assertEqual(error.exception.code, 1)
        self.assertEqual(logs.getvalue().splitlines(),
                         [f"visual: {count}/{count} completed shards", f"text: {count - 1}/{count} completed shards"])

        folder = output / "text" / "shards" / f"s{count - 1:05d}"
        atomic_json(folder / "meta.json", {"group_id": config["group_ids"][-1]})
        finish_shard(folder, "text", ["meta.json"])
        with patch("sys.argv", args), redirect_stdout(StringIO()) as logs:
            sae_collect.main()
        self.assertEqual(logs.getvalue().splitlines(),
                         [f"visual: {count}/{count} completed shards", f"text: {count}/{count} completed shards"])

        extra = output / "text" / "shards" / "s99998"
        atomic_json(extra / "meta.json", {"group_id": config["group_ids"][-1]})
        finish_shard(extra, "text", ["meta.json"])
        with patch("sys.argv", args), redirect_stdout(StringIO()) as logs:
            with self.assertRaises(SystemExit) as error:
                sae_collect.main()
        self.assertEqual(error.exception.code, 1)
        self.assertIn("extra completed shard", logs.getvalue())
        self.assertIn("s99998", logs.getvalue())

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

    def test_cli_init_and_worker_partition(self):
        output = self.root / "workers"
        cli = ["sae_collect", "collect", "--data", str(self.data), "--output", str(output),
               "--revision", "fake", "--per-word-font", "1"]
        processor = SimpleNamespace(
            image_processor=SimpleNamespace(to_dict=lambda: {"fake": True}),
            tokenizer=SimpleNamespace(
                backend_tokenizer=SimpleNamespace(to_str=lambda: '{"model": "fake"}'),
                padding_side="left",
            ),
            chat_template="fake template",
        )
        backend = object.__new__(Backend)
        backend.model = self.backend.model
        backend.processor = processor
        worker_groups = [set(), set()]

        def fake_group(_data, group, index, *_args, meta):
            meta["group_id"] = group["group_id"]
            return {}, {}

        with patch("experiments.visual_binding.collect.backend_from_args", return_value=backend) as load:
            with (patch("sys.argv", [*cli, "--init-only"]),
                  patch.object(Backend, "load_processor", return_value=processor) as load_processor,
                  patch.object(sae_collect, "collect_group") as group):
                sae_collect.main()
                group.assert_not_called()
                load.assert_not_called()
                load_processor.assert_called_once()
            records = {kind: (output / kind / "run.json").read_bytes() for kind in ("visual", "text")}
            self.assertFalse((output / "visual" / "shards").exists())
            with patch.object(sae_collect, "collect_group", side_effect=fake_group) as collect_group:
                for index in range(2):
                    args = [*cli, "--num-workers", "2", "--worker-index", str(index)]
                    with patch("sys.argv", [*args, "--max-groups", "1"]):
                        sae_collect.main()
                    self.assertEqual([call.args[2] for call in collect_group.call_args_list], [index])
                    collect_group.reset_mock()
                    with patch("sys.argv", args):
                        sae_collect.main()
                    worker_groups[index] = {index, *(call.args[2] for call in collect_group.call_args_list)}
                    self.assertEqual(worker_groups[index], set(range(index, len(self.groups), 2)))
                    collect_group.reset_mock()
                with patch("sys.argv", cli):
                    sae_collect.main()
                collect_group.assert_not_called()
        self.assertFalse(worker_groups[0] & worker_groups[1])
        self.assertEqual(set.union(*worker_groups), set(range(len(self.groups))))
        self.assertTrue(sae_collect.check_collection(self.data, output, 1))
        for kind, record in records.items():
            self.assertEqual((output / kind / "run.json").read_bytes(), record)

    def test_writer_overlap_drain_and_error_propagation(self):
        output = self.root / "writer"
        args = (self.data, output, self.backend, FakeStates(), {}, (6,), (21,))
        first_write_started = Event()
        second_forward_started = Event()
        original_write = sae_collect.write_group

        def write(folders, *args):
            if folders["visual"].name == "s00000":
                first_write_started.set()
                assert second_forward_started.wait(5)
            original_write(folders, *args)

        def compute(_data, group, index, *_args, meta):
            if index == 1:
                assert first_write_started.wait(5)
                second_forward_started.set()
            meta["group_id"] = group["group_id"]
            return {}, {}

        with patch.object(sae_collect, "collect_group", side_effect=compute):
            with patch.object(sae_collect, "write_group", side_effect=write):
                sae_collect.collect_dataset(*args, per_word_font=1, max_groups=2)
            for kind in ("visual", "text"):
                self.assertTrue((output / kind / "shards" / "s00001" / "complete.json").is_file())
            with patch.object(sae_collect, "write_group", side_effect=OSError("shard write failed")):
                with self.assertRaisesRegex(OSError, "shard write failed"):
                    sae_collect.collect_dataset(*args, per_word_font=1, max_groups=1)

    def test_early_worker_waits_for_both_run_records(self):
        output = self.root / "early_worker"
        args = (self.data, output, self.backend, FakeStates(), {}, (6,), (21,))
        options = {"per_word_font": 1, "max_groups": 0, "num_workers": 2}
        delays = []
        initialized = {}

        def publish_on_poll(seconds):
            delays.append(seconds)
            self.assertFalse((output / "text" / "run.json").exists())
            initialized.update(sae_collect.collect_dataset(*args, **options))

        clock = SimpleNamespace(monotonic=lambda: 0, sleep=publish_on_poll)
        with patch.object(sae_collect, "time", clock):
            actual = sae_collect.collect_dataset(*args, **options, worker_index=1)
        self.assertEqual(delays, [5])
        self.assertEqual(actual, initialized)
        self.assertEqual(set(actual), {"visual", "text"})

    def test_early_worker_times_out_without_run_records(self):
        output = self.root / "worker_timeout"
        args = (self.data, output, self.backend, FakeStates(), {}, (6,), (21,))
        delays = []
        clock = SimpleNamespace(monotonic=lambda: sum(delays), sleep=delays.append)
        with patch.object(sae_collect, "time", clock):
            with self.assertRaisesRegex(TimeoutError, "worker 0.*visual, text"):
                sae_collect.collect_dataset(*args, per_word_font=1, num_workers=2, worker_index=1)
        self.assertEqual(delays, [5] * 180)
        self.assertFalse(output.exists())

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
        self.assertNotIn("capped", result)
        self.assertEqual(result["sha256"], file_hash(export))
        self.assertNotIn("group_ids", result["provenance"])
        with self.assertRaisesRegex(ValueError, "Requested 1000 tokens.*576"):
            sae_collect.export_collection(*args, max_tokens=1000)
        uncapped = sae_collect.export_collection(*args, max_tokens=576, cap_to_available=True)
        self.assertFalse(uncapped["capped"])
        all_rows = np.load(export)
        capped = sae_collect.export_collection(*args, max_tokens=1000, cap_to_available=True)
        self.assertTrue(capped["capped"])
        self.assertEqual(capped["requested"], 1000)
        self.assertEqual(capped["n_tokens"], 576)
        self.assertEqual(read_json(export.with_suffix(".json")), capped)
        np.testing.assert_array_equal(np.load(export), all_rows)
        for options in ({}, {"max_tokens": 10, "match_shards": shards}):
            with self.assertRaisesRegex(ValueError, "exactly one"):
                sae_collect.export_collection(*args, **options)


@pytest.fixture
def shell_workdir():
    root = Path(__file__).resolve().parents[3]
    with tempfile.TemporaryDirectory(dir=root) as directory:
        yield root, Path(directory)


@pytest.mark.parametrize("visible", ["", "5,7"])
def test_sbatch_gpu_assignment(shell_workdir, visible):
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("Bash is required for the sbatch dry run")
    root, tmp_path = shell_workdir
    scripts = {
        "nvidia-smi": """#!/usr/bin/env bash
if [[ "${1:-}" == -L ]]; then
    if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then exit 1; fi
    if [[ "$FAKE_GPU_COUNT" == unavailable ]]; then exit 1; fi
    for (( i=0; i<FAKE_GPU_COUNT; i++ )); do printf 'GPU %s: fake\n' "$i"; done
fi
""",
        "fake-python": """#!/usr/bin/env bash
if [[ "$1" == -c ]]; then exit 0; fi
printf 'gpu=%s %s\n' "${CUDA_VISIBLE_DEVICES:-}" "$*"
""",
    }
    for name, script in scripts.items():
        path = tmp_path / name
        path.write_bytes(script.encode())
        path.chmod(0o755)
    (tmp_path / "manifest.json").touch()
    (tmp_path / "c4.npy").write_bytes(b"fake C4 tokens")
    record = tmp_path / "run.json"
    record.write_text("{}", encoding="utf-8")
    workdir = tmp_path.relative_to(root)
    env = {**os.environ, "PY": "fake-python", "DATA": workdir.as_posix(),
           "SAE_ROOT": (workdir / "trained").as_posix(), "MAX_GROUPS": "1",
           "FAKE_GPU_COUNT": "2", "GENERIC_L21": (workdir / "c4.npy").as_posix(),
           "GENERIC_L24": (workdir / "c4.npy").as_posix(),
           "TASKS": "a12:0 c24:0 a12:1 a12:2", "SUMMARY": "0", "CUDA_VISIBLE_DEVICES": visible,
           "UTIL_LOG": (workdir / "util.csv").as_posix(), "SLURM_SUBMIT_DIR": root.as_posix()}
    for key in ("SLURM_JOB_ID", "NUM_GPUS", "CONCURRENT"):
        env.pop(key, None)

    def run(name, **overrides):
        return subprocess.run(
            [bash, "-c", 'export PATH="$(cd "$1" && pwd):$PATH"; exec bash "$2"',
             "dry-run", tmp_path.as_posix(), f"experiments/stroop/{name}.sbatch"],
            cwd=root, env={**env, **overrides}, capture_output=True,
            encoding="utf-8", errors="replace", timeout=30,
        )

    first, second = visible.split(",") if visible else ("0", "1")
    collect = run("sae_collect")
    assert collect.returncode == 0, collect.stdout + collect.stderr
    assert "--init-only" not in collect.stdout
    assert "collect_generic_text" not in collect.stdout
    for index, device in enumerate((first, second)):
        assert any(line.startswith(f"gpu={device} ") and line.endswith(
            f"--num-workers 2 --worker-index {index}") for line in collect.stdout.splitlines())

    allocation = {"NUM_GPUS": "3"} if visible else {"NUM_GPUS": "2", "FAKE_GPU_COUNT": "1"}
    for name in ("sae_collect", "sae_train", "sae_splice"):
        excessive = run(name, **allocation)
        assert excessive.returncode == 2, excessive.stdout + excessive.stderr
        assert "NUM_GPUS must be between 1 and" in excessive.stderr
    single = run("sae_collect", NUM_GPUS="1") if visible else run(
        "sae_collect", FAKE_GPU_COUNT="unavailable")
    assert single.returncode == 0, single.stdout + single.stderr
    assert f"gpu={first} -m experiments.stroop.sae_collect collect" in single.stdout
    assert "--worker-index" not in single.stdout

    splice = run("sae_splice", NUM_GPUS="1")
    assert splice.returncode == 2, splice.stdout + splice.stderr
    assert "Submit splice on" in splice.stderr

    if visible:
        for kind in ("c21", "c24"):
            record.unlink()
            result = run("sae_train", TASKS=f"a12:0 {kind}:0")
            assert result.returncode == 5, result.stdout + result.stderr
            assert f"{workdir.as_posix()}/run.json" in result.stderr
            record.write_text("{}", encoding="utf-8")
        tokens = tmp_path / "c4.npy"
        tokens.unlink()
        result = run("sae_train", TASKS="a12:0 c24:0")
        assert result.returncode == 5, result.stdout + result.stderr
        assert f"{workdir.as_posix()}/c4.npy" in result.stderr
        tokens.write_bytes(b"fake C4 tokens")
        assert not (tmp_path / "trained").exists()
        for overrides in ({"TASKS": "a12:0 c24:0 a12:1"}, {"CONCURRENT": "1"}):
            result = run("sae_train", **overrides)
            assert result.returncode == 2, result.stdout + result.stderr
            assert "Supply TASKS in multiples of 2" in result.stderr
        finished = tmp_path / "trained" / "a12_s0"
        finished.mkdir(parents=True)
        for name in ("sae.pt", "config.json", "metrics.json"):
            (finished / name).touch()
        result = run("sae_train", TASKS="a12:0 c24:0")
        assert result.returncode == 0, result.stdout + result.stderr
        assert "Warning: pending training tasks (c24:0) use 1 of 2 GPUs" in result.stderr
        assert (finished.parent / "c24_s0.log").read_text().startswith(f"gpu={first} ")
        assert not (finished.parent / "a12_s0.log").exists()
        for path in finished.iterdir():
            path.unlink()
        finished.rmdir()

    train = run("sae_train")
    assert train.returncode == 0, train.stdout + train.stderr
    for task, device, kind, layer, seed in (
        ("a12_s0", first, "visual", 12, 0), ("c24_s0", second, "text", 24, 0),
        ("a12_s1", first, "visual", 12, 1), ("a12_s2", second, "visual", 12, 2),
    ):
        log = (tmp_path / "trained" / f"{task}.log").read_text()
        assert log.startswith(f"gpu={device} ")
        assert f"/{kind} --layer {layer} " in log
        assert f"--seed {seed} " in log


def test_retry_preserves_script_arguments(shell_workdir):
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("Bash is required for the retry dry run")
    root, directory = shell_workdir
    stub = directory / "sbatch"
    stub.write_bytes(b"""#!/usr/bin/env bash
printf '%s\n' "$@" >> "$SUBMISSIONS"
printf '\n' >> "$SUBMISSIONS"
if [[ "$2" == --dependency=afternotok:* ]]; then
    printf '102;cluster\n'
else
    printf '101;cluster\n'
fi
""")
    stub.chmod(0o755)
    log = directory / "submissions.txt"
    script_args = ["job.sbatch", "--dependency=local-input", "-dry-run", "--", "two words", ""]
    def run(*flags):
        return subprocess.run(
            [bash, "-c", 'export PATH="$(cd "$1" && pwd):$PATH"; shift; exec bash "$@"',
             "dry-run", directory.as_posix(), "experiments/stroop/submit_retry.sh", "1",
             *flags, *script_args],
            cwd=root, env={**os.environ, "SUBMISSIONS": log.relative_to(root).as_posix()},
            capture_output=True, encoding="utf-8", timeout=30,
        )

    for flags in (("--partition",), ("--dependency", "afterok:42"),
                  ("--comment", "pilot run"), ("-p", "c12m85-a100-1")):
        result = run(*flags)
        assert result.returncode == 2, result.stderr
        assert "Attach values" in result.stderr
        assert not log.exists()
    scheduler = ["--partition=c12m85-a100-1", "--comment=pilot run", "--no-requeue"]
    result = run(*scheduler, "--dependency=afterok:42")
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["101", "102"]
    assert log.read_text().splitlines() == [
        "--parsable", *scheduler, "--dependency=afterok:42",
        *script_args, "", "--parsable", "--dependency=afternotok:101", "--kill-on-invalid-dep=yes",
        *scheduler, *script_args, "",
    ]


def test_generic_job_verifies_layers(shell_workdir):
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("Bash is required for the C4 verification dry run")
    root, directory = shell_workdir
    revision = "test"
    atomic_json(directory / "run.json", {
        "args": {"layers": "21", "revision": revision},
        "n_tokens": 3, "d": 2,
    })
    np.save(directory / "layer_21.npy", np.zeros((3, 2), dtype=np.float16))
    fake_python = directory / "fake-python"
    fake_python.write_bytes(b"""#!/usr/bin/env bash
if [[ "$1" == -m ]]; then
    exec "$TEST_PY" "$FAKE_COLLECT" "$GENERIC_OUT" "$GENERIC_LAYERS" "$MODEL_REVISION"
fi
exec "$TEST_PY" "$@"
""")
    fake_python.chmod(0o755)
    fake_collect = directory / "fake_collect.py"
    fake_collect.write_text(
        "import json\nfrom pathlib import Path\nimport sys\nimport numpy as np\n"
        "directory = Path(sys.argv[1])\nmarker = directory / 'run.json'\n"
        "assert not marker.exists()\n"
        "for layer in sys.argv[2].split(','):\n"
        "    np.save(directory / f'layer_{layer}.npy', np.zeros((3, 2), dtype=np.float16))\n"
        "marker.write_text(json.dumps({'args': {'layers': sys.argv[2], 'revision': sys.argv[3]},"
        " 'n_tokens': 3, 'd': 2}), encoding='utf-8')\n"
        "print('Collected C4 layers')\n", encoding="utf-8",
    )
    workdir = directory.relative_to(root)
    env = {**os.environ, "SLURM_SUBMIT_DIR": root.as_posix(),
           "GENERIC_OUT": workdir.as_posix(), "GENERIC_LAYERS": "21,24", "MODEL_REVISION": revision,
           "PY": (workdir / fake_python.name).as_posix(), "TEST_PY": Path(sys.executable).as_posix(),
           "FAKE_COLLECT": (workdir / fake_collect.name).as_posix(),
           "UTIL_LOG": (workdir / "util.csv").as_posix()}
    command = [bash, "experiments/stroop/sae_generic.sbatch"]
    result = subprocess.run(command, cwd=root, env=env, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert b"layer 24 is missing from the run record" in result.stderr
    assert b"Collected C4 layers" in result.stdout
    assert read_json(directory / "run.json")["args"]["layers"] == "21,24"
    assert (directory / "layer_24.npy").is_file()
    result = subprocess.run(command, cwd=root, env=env, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert b"Verified C4 layers 21,24" in result.stdout
    assert b"Collected C4 layers" not in result.stdout


if __name__ == "__main__":
    unittest.main()
