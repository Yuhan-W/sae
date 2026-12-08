"""Test Stroop transfer with a deterministic CPU backend."""

from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image, ImageColor
import torch
from torch import nn

from experiments.stroop import dataset, geometry, transfer
from experiments.stroop.behavior import surface_forms
from experiments.visual_binding.common import (
    atomic_json, atomic_npz, complete_shard, file_hash, finish_shard, read_json,
)

IMAGE_ID, COLOR_ID = 1, 2
HIDDEN = len(dataset.COLOR_WORDS)
VOCAB = 32
DIRECTION = np.full(HIDDEN, 0.5, dtype=np.float32)



FAKE_SPEC = {"model": "fake", "revision": "fake-rev", "dtype": "float32", "processor": {"fake": True}}

class FakeTokenizer:
    pad_token_id = 0

    def __init__(self):
        forms = [form for word in dataset.COLOR_WORDS for form in surface_forms(word)]
        self.tokens = {form: [8 + i] for i, form in enumerate(forms)}
        self.tokens.update({" color": [COLOR_ID], "garden": [20, 21], "Garden": [22, 23],
                            "pencil": [24, 25], "Pencil": [26, 27]})

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return self.tokens[text]


class FakeBlock(nn.Module):
    def forward(self, hidden, mask):
        count = mask.cumsum(dim=1).clamp_min(1)
        mean = (hidden * mask).cumsum(dim=1) / count
        # Dyadic activations make cached float32 states exact in the float64 model.
        mixing = (mean * 8).round() / 8
        return (hidden + mixing,)


class FakeBackend:
    def __init__(self):
        self.processor = SimpleNamespace(tokenizer=FakeTokenizer())
        self.model = nn.Module()
        self.model.config = SimpleNamespace(image_token_id=IMAGE_ID)
        self.model.model = nn.Module()
        self.model.model.language_model = nn.Module()
        self.blocks = nn.ModuleList(FakeBlock() for _ in range(3))
        self.model.model.language_model.layers = self.blocks
        self.model.embed = nn.Embedding(VOCAB, HIDDEN, dtype=torch.float64)
        self.model.lm_head = nn.Linear(HIDDEN, VOCAB, bias=False, dtype=torch.float64)
        with torch.no_grad():
            self.model.embed.weight.zero_()
            self.model.embed.weight[20:28] = torch.arange(HIDDEN, dtype=torch.float64) / 8
            self.model.lm_head.weight.zero_()
            for i in range(HIDDEN):
                self.model.lm_head.weight[8 + 2 * i:10 + 2 * i, i] = 1
            self.model.lm_head.weight[20:28, 0] = 0.25
        self.calls = 0
        self.last_batch = None

    def candidate_ids(self, candidates):
        assert len(set(candidates)) == len(candidates)
        return [self.processor.tokenizer.encode(form) for form in candidates]

    def prepare(self, image, prompts):
        prompt, = prompts
        ink_question = prompt in dataset.QUESTIONS["ink"]
        n_image = (image.width // dataset.TOKEN_PX) ** 2
        ids = torch.tensor([[IMAGE_ID] * n_image + [COLOR_ID if ink_question else 3, 4]])
        rgb = np.asarray(image)
        ink = next((i for i, hex_color in enumerate(dataset.INKS.values())
                    if np.any(np.all(rgb == ImageColor.getrgb(hex_color), axis=-1))), 0)
        # The second ink template deliberately predicts red for every image.
        if prompt == dataset.QUESTIONS["ink"][1]:
            ink = 0
        pixels = torch.zeros((1, HIDDEN), dtype=torch.float64)
        pixels[0, ink] = 4
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids),
                "pixel_values": pixels, "image_grid_thw": torch.tensor([[1, 1, n_image]])}

    @torch.inference_mode()
    def forward(self, inputs, logit_start):
        self.calls += 1
        self.last_batch = inputs
        ids = inputs["input_ids"]
        mask = inputs["attention_mask"].unsqueeze(-1)
        hidden = self.model.embed(ids)
        hidden += (ids == IMAGE_ID).unsqueeze(-1) * inputs["pixel_values"].unsqueeze(1)
        for block in self.blocks:
            hidden, = block(hidden, mask)
        return self.model.lm_head(hidden[:, logit_start:]), {}


class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_engine(self):
        backend = FakeBackend()
        with Image.new("RGB", (56, 56), dataset.INKS["red"]) as image:
            inputs = backend.prepare(image, [dataset.QUESTIONS["ink"][0]])
        last = inputs["input_ids"].shape[1] - 1
        sequences = backend.candidate_ids(["red", "garden", "Garden"])
        clean, states = transfer.run_conditions(backend, inputs, None, [], transfer.CLEAN,
                                                sequences, {0: [last]})
        delta = np.array([[-32, 0, 0, 0, 0, 0]], dtype=np.float32)
        conditions = [*transfer.CLEAN, ("self", "self", None),
                      ("cached", "replace", states[0]), ("add", "add", delta)]
        scores, _ = transfer.run_conditions(backend, inputs, 0, [last], conditions, sequences)
        self.assertEqual(backend.calls, 2)
        self.assertEqual(scores.dtype, np.float64)
        self.assertEqual(states[0].dtype, np.float32)
        np.testing.assert_array_equal(scores[:3], np.repeat(clean, 3, axis=0))
        self.assertTrue(np.all(scores[3] != scores[0]))
        batch = backend.last_batch
        self.assertEqual(batch["input_ids"].shape, (12, last + 2))
        self.assertEqual(batch["attention_mask"][:3, -1].tolist(), [0, 1, 1])
        self.assertEqual(int(batch["input_ids"][0, -1]), backend.processor.tokenizer.pad_token_id)
        torch.testing.assert_close(batch["pixel_values"], inputs["pixel_values"].repeat(12, 1))
        torch.testing.assert_close(batch["image_grid_thw"], inputs["image_grid_thw"].repeat(12, 1))

        for index, sequence in enumerate(sequences):
            manual = 0.0
            for k, token in enumerate(sequence):
                ids = torch.cat((inputs["input_ids"], torch.tensor([sequence[:k]], dtype=torch.long)), 1)
                logits, _ = backend.forward({**inputs, "input_ids": ids,
                                             "attention_mask": torch.ones_like(ids)}, logit_start=-1)
                manual += float(logits[0, 0].float().log_softmax(-1)[token])
            self.assertEqual(scores[0, index], manual)

        standalone, edited = transfer.run_conditions(backend, inputs, 0, [last], conditions[-1:],
                                                     sequences, {0: [last]})
        np.testing.assert_array_equal(standalone[0], scores[3])
        np.testing.assert_array_equal(edited[0], states[0] + delta)
        self.assertTrue(all(not block._forward_hooks for block in backend.blocks))
        with self.assertRaisesRegex(ValueError, "one vector per edit position"):
            transfer.run_conditions(backend, inputs, 0, [last], [("bad", "add", delta[:, :-1])],
                                    sequences, {0: [last]})
        self.assertTrue(all(not block._forward_hooks for block in backend.blocks))

    def test_check_self(self):
        transfer.check_self(0, "g", "a", 3)
        with self.assertRaisesRegex(ValueError, "group g, site a, layer 3"):
            transfer.check_self(1e-9, "g", "a", 3)

    def test_plan_pairs(self):
        for kind, word in (("color", "green"), ("neutral", "garden"), ("letters", "<letters>")):
            with self.subTest(kind=kind):
                group = {"group_id": f"group-{kind}", "word": word, "word_type": kind}
                pairs = transfer.plan_pairs(group, 10)
                self.assertEqual(pairs, transfer.plan_pairs(group, 10))
                self.assertEqual(len(set((i, j) for i, j, _ in pairs)), 3)
                for i, j, label in pairs:
                    self.assertNotEqual(i, j)
                    self.assertEqual(label, geometry.pair_type(kind, word, dataset.COLOR_WORDS[i],
                                                               dataset.COLOR_WORDS[j]))
                if kind == "color":
                    self.assertEqual([label for _, _, label in pairs], list(geometry.PAIR_TYPES[2:]))

    def _write_inputs(self, root, manifest):
        directions, acts = root / "directions", root / "acts"
        neutral = [g for g in manifest["groups"] if g["split"] == "dev" and g["word_type"] == "neutral"]
        keys = [f"{site}_L{layer}" for site in geometry.SITE_KEYS for layer in (0, 1)]
        atomic_json(directions / "directions.json",
                    {"dataset_id": manifest["dataset_id"], "acts_run_id": "fake-acts",
                     "n_neutral_dev_groups": len(neutral), "inks": dataset.COLOR_WORDS, "layers": [0, 1]})
        atomic_npz(directions / "directions.npz", **{
            f"{key}_{dataset.COLOR_WORDS[i]}_{dataset.COLOR_WORDS[j]}": DIRECTION
            for key in keys for i, j in geometry.PAIRS})
        atomic_json(acts / "run.json", {"run_id": "fake-acts", "spec": {"config": {"model": FAKE_SPEC}}})
        activations = np.arange(HIDDEN, dtype=np.float32)[:, None] * DIRECTION[None, :]
        for group in neutral:
            folder = acts / "groups" / group["group_id"]
            atomic_npz(folder / "acts.npz", **dict.fromkeys(keys, activations))
            atomic_json(folder / "meta.json", {key: group[key] for key in transfer.GROUP_FIELDS})
            finish_shard(folder, "fake-acts", ["acts.npz", "meta.json"])
        return directions, acts, len(neutral)

    def _assert_shards(self, output, run_id, groups, mode, n_neutral):
        for group in groups:
            folder = output / "groups" / group["group_id"]
            self.assertTrue(complete_shard(folder, run_id))
            rows = read_json(folder / "rows.json")
            self.assertEqual(len(rows), 30 if mode == "test" and group["word_type"] != "letters" else 18)
            self.assertEqual({row["question"] for row in rows},
                             {"ink", "word"} if len(rows) == 30 else {"ink"})
            for row in rows:
                word_fields = {"word_competitor"} if row["question"] == "word" else set()
                self.assertEqual(set(row), {*transfer.GROUP_FIELDS, "ink_from", "ink_to",
                                            "pair_type", "question", "template", "site", "layer",
                                            "M_I", "M_J", "natural", "dM", "self_abs",
                                            "cached_abs", "direction_norm", "excluded", *word_fields})
                if word_fields:
                    if row["pair_type"] == "incong_to_cong":
                        self.assertEqual(row["word_competitor"], row["ink_from"])
                        self.assertLess(row["M_I"], 0)
                        self.assertGreater(row["M_J"], 0)
                        self.assertGreater(row["dM"]["oracle"], 0)
                    else:
                        self.assertEqual(row["word_competitor"], row["ink_to"])
                self.assertEqual(row["natural"], row["M_J"] - row["M_I"])
                self.assertEqual(row["self_abs"], 0)
                self.assertEqual(row["dM"]["none"], 0)
                self.assertEqual(row["excluded"], row["word_type"] != "color" and row["template"] == 1)
                conditions = {"none", "self", "aligned"}
                if row["site"] == "a":
                    conditions.add("exchanged")
                else:
                    self.assertFalse(row["site"] == "b" and row["question"] == "word")
                if mode == "test":
                    conditions.update(("cached", "oracle", "reversed"))
                    self.assertEqual(row["cached_abs"], 0)
                    if row["question"] == "ink":
                        conditions.update(f"random_{k}" for k in range(5))
                else:
                    self.assertIsNone(row["cached_abs"])
                self.assertEqual(set(row["dM"]), conditions)
                expected = DIRECTION
                if mode == "sweep" and row["word_type"] == "neutral":
                    i, j = (dataset.COLOR_WORDS.index(row[key]) for key in ("ink_from", "ink_to"))
                    expected = DIRECTION * ((n_neutral - (j - i)) / (n_neutral - 1))
                self.assertAlmostEqual(row["direction_norm"], np.linalg.norm(expected), places=6)

    def test_transfer_shards_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            manifest = dataset.generate(data, size=224)
            directions, acts, n_neutral = self._write_inputs(root, manifest)
            layers = dict.fromkeys(transfer.SITES, [0])
            backend = FakeBackend()
            for mode, splits in (("sweep", ("dev",)), ("test", ("test_iid", "test_font"))):
                with self.subTest(mode=mode):
                    output = root / mode
                    selected = None
                    if mode == "test":
                        selected = [next(g for g in manifest["groups"]
                                         if g["split"] == split and g["word_type"] == kind)
                                    for split in splits for kind in ("neutral", "color", "letters")]
                    args = (data, directions, output, backend, FAKE_SPEC, mode, splits, layers)
                    kwargs = {"groups": selected, "acts": acts}
                    run_id = transfer.transfer_dataset(*args, **kwargs, max_groups=1)
                    self.assertEqual(len(list((output / "groups").iterdir())), 1)
                    calls = backend.calls
                    archive_path = directions / "directions.npz"
                    original = archive_path.read_bytes()
                    with np.load(archive_path, allow_pickle=False) as archive:
                        changed = dict(archive)
                    changed[next(iter(changed))] *= 2
                    try:
                        atomic_npz(archive_path, **changed)
                        with self.assertRaisesRegex(ValueError, "configuration/source changed"):
                            transfer.transfer_dataset(*args, **kwargs)
                        self.assertEqual(backend.calls, calls)
                    finally:
                        archive_path.write_bytes(original)
                    with redirect_stdout(io.StringIO()):
                        self.assertEqual(transfer.transfer_dataset(*args, **kwargs), run_id)
                    self.assertGreater(backend.calls, calls)
                    calls = backend.calls
                    self.assertEqual(transfer.transfer_dataset(*args, **kwargs), run_id)
                    self.assertEqual(backend.calls, calls)
                    config = read_json(output / "run.json")["spec"]["config"]
                    self.assertEqual(config["directions_sha256"], {
                        name: file_hash(directions / name)
                        for name in ("directions.json", "directions.npz")
                    })
                    if mode == "sweep":
                        self.assertEqual(config["sweep_acts_run_id"], read_json(acts / "run.json")["run_id"])
                        ids = config["groups"]
                        by_id = {g["group_id"]: g for g in manifest["groups"]}
                        selected = [by_id[gid] for gid in ids]
                        self.assertEqual([g["word_type"] for g in selected],
                                         ["neutral"] * 12 + ["color"] * 12)
                        rng = np.random.default_rng(transfer.PAIR_SEED)
                        expected = []
                        for kind in ("neutral", "color"):
                            candidates = sorted(gid for gid, g in by_id.items()
                                                if g["split"] == "dev" and g["word_type"] == kind)
                            expected.extend(candidates[i] for i in rng.choice(len(candidates), 12, replace=False))
                        self.assertEqual(ids, expected)
                    self._assert_shards(output, run_id, selected, mode, n_neutral)
                    with self.assertRaisesRegex(ValueError, "configuration/source changed"):
                        transfer.transfer_dataset(*args[:-1], {**layers, "c": [1]}, **kwargs)

    def test_sweep_rejects_directions_from_partial_capture(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            manifest = dataset.generate(data, size=224)
            directions, acts, n_neutral = self._write_inputs(root, manifest)
            meta_path = directions / "directions.json"
            metadata = read_json(meta_path)
            metadata["n_neutral_dev_groups"] = n_neutral - 1
            atomic_json(meta_path, metadata)
            neutral_ids = [group["group_id"] for group in manifest["groups"]
                           if group["split"] == "dev" and group["word_type"] == "neutral"]
            folder = acts / "groups" / neutral_ids[-1]
            (folder / "complete.json").unlink()

            backend = FakeBackend()
            layers = dict.fromkeys(transfer.SITES, [0])
            args = (data, directions, root / "sweep", backend, FAKE_SPEC, "sweep",
                    ("dev",), layers)
            for capture_complete in (False, True):
                with self.subTest(capture_complete=capture_complete):
                    if capture_complete:
                        finish_shard(folder, metadata["acts_run_id"], ["acts.npz", "meta.json"])
                    with self.assertRaisesRegex(ValueError, "full dev-neutral cohort"):
                        transfer.transfer_dataset(*args, acts=acts, groups=[neutral_ids[0]])
                    self.assertEqual(backend.calls, 0)

    def test_rejects_model_mismatch_with_capture(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            manifest = dataset.generate(data, size=224)
            directions, acts, _ = self._write_inputs(root, manifest)
            backend = FakeBackend()
            layers = dict.fromkeys(transfer.SITES, [0])
            for mode, splits in (("sweep", ("dev",)), ("test", ("test_iid",))):
                with self.subTest(mode=mode):
                    spec = {**FAKE_SPEC, "revision": "other-same-width-checkpoint"}
                    with self.assertRaisesRegex(ValueError, "does not match the capture model"):
                        transfer.transfer_dataset(data, directions, root / f"bad_{mode}", backend,
                                                  spec, mode, splits, layers, acts=acts)
                    self.assertEqual(backend.calls, 0)
                    self.assertFalse((root / f"bad_{mode}").exists())
                with self.subTest(mode=mode, missing="revision"):
                    partial = {key: value for key, value in FAKE_SPEC.items() if key != "revision"}
                    with self.assertRaisesRegex(ValueError, "identity fields missing"):
                        transfer.transfer_dataset(data, directions, root / f"partial_{mode}", backend,
                                                  partial, mode, splits, layers, acts=acts)
                    self.assertEqual(backend.calls, 0)
                with self.subTest(mode=mode, acts=None):
                    with self.assertRaisesRegex(ValueError, "acts directory is required"):
                        transfer.transfer_dataset(data, directions, root / f"none_{mode}", backend,
                                                  FAKE_SPEC, mode, splits, layers)
                    self.assertEqual(backend.calls, 0)

    def test_summary(self):
        def row(gid, natural, aligned, *, kind="neutral", template=0, layer=0,
                split="test_iid", random=0, exchanged=0, excluded=False):
            deltas = {"none": 0, "self": 0, "aligned": aligned, "exchanged": exchanged}
            if split != "dev":
                deltas.update({"oracle": natural, "random_0": random - 1, "random_1": random + 1})
            return {"group_id": gid, "split": split, "question": "ink", "template": template,
                    "site": "a", "layer": layer, "pair_type": kind, "natural": natural,
                    "dM": deltas, "cached_abs": 0.02, "excluded": excluded}

        rows = [row("n0", 2, 1), row("n0", 6, 3, template=1), row("n1", 8, 4),
                row("bad", 100, -100, excluded=True), row("n0", 5, 1, layer=1, random=1),
                row("n0", 5, 1, layer=2, exchanged=-1), row("n0", 0, 1, layer=3),
                row("c0", 1, 0.5, kind="cong_to_incong"),
                row("c0", 3, 1.5, kind="incong_to_cong"),
                row("c1", 4, 2, kind="incong_to_incong")]
        result = transfer.summarize(rows, n_boot=200)
        self.assertEqual(result, transfer.summarize(rows, n_boot=200))
        self.assertEqual((result["n_rows"], result["n_included"], result["n_excluded"]), (10, 9, 1))
        cells = result["results"]
        neutral = cells["test_iid/ink/pooled/a/0/neutral"]
        self.assertEqual((neutral["n_rows"], neutral["n_groups"]), (3, 2))
        self.assertEqual(neutral["dM"]["aligned"]["median"], 3)
        self.assertEqual(neutral["natural"]["median"], 6)
        self.assertEqual(neutral["dM"]["random"]["median"], 0)
        self.assertEqual(neutral["transfer_ratio"], 0.5)
        self.assertEqual(neutral["oracle_ratio"], 1)
        self.assertEqual(neutral["max_cached_abs"], 0.02)
        self.assertTrue(neutral["transfer_exists"])
        for layer in (1, 2):
            self.assertFalse(cells[f"test_iid/ink/pooled/a/{layer}/neutral"]["transfer_exists"])
        self.assertIsNone(cells["test_iid/ink/pooled/a/3/neutral"]["transfer_ratio"])
        self.assertEqual(cells["test_iid/ink/1/a/0/neutral"]["natural"]["median"], 6)
        conflict = cells["test_iid/ink/pooled/a/0/conflict"]
        self.assertEqual((conflict["n_rows"], conflict["n_groups"]), (3, 2))
        comparison = result["conflict_minus_neutral"]["test_iid/ink/pooled/a/0"]
        self.assertEqual(comparison["natural"]["median"], -3)
        self.assertEqual(comparison["aligned"]["median"], -1.5)
        for estimate in (neutral["natural"], neutral["dM"]["aligned"], *comparison.values()):
            low, high = estimate["ci95"]
            self.assertLessEqual(low, estimate["median"])
            self.assertGreaterEqual(high, estimate["median"])

        sweep = transfer.summarize([row("n0", 5, 2, split="dev"),
                                    row("n0", 5, 4, layer=3, split="dev"),
                                    row("n0", 0, 4, layer=6, split="dev")])
        ranking = sweep["layer_ranking"]["a"]
        self.assertEqual([entry["layer"] for entry in ranking], [3, 0, 6])
        self.assertEqual(ranking[0]["aligned"], {"median": 4, "ci95": [4, 4]})
        self.assertEqual(ranking[0]["exchanged"], {"median": 0, "ci95": [0, 0]})
        self.assertNotIn("transfer_exists", sweep["results"]["dev/ink/pooled/a/0/neutral"])


if __name__ == "__main__":
    unittest.main()
