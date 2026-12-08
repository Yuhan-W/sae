"""Exercise phase 2 capture, edit preparation, and readout with planted signals."""

import json
import shutil
from types import SimpleNamespace
import zlib

import numpy as np
from PIL import Image
import pytest

from experiments.stroop import sae_codes as sc
from experiments.visual_binding.common import atomic_json, atomic_npz, finish_shard, read_json


def _models(d, width, planted=False):
    import torch
    from experiments.sae_analysis.sae import TopKSAE

    models = {}
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        for name in sc.SAE_NAMES.values():
            for seed in sc.SEEDS:
                torch.manual_seed(seed)
                model = TopKSAE(d, width, 2, scale=2 if planted else 1).eval()
                if planted:
                    model.W_enc.zero_()
                    model.W_enc[3, 1] = 1
                models[name, seed] = model
    return models


class FakeStates:
    def __init__(self):
        self.calls = 0
        self.drift = False

    def __call__(self, backend, image, prompt, layers):
        self.calls += 1
        assert image.mode == "RGB"
        ink = image.getpixel((0, 0))[0]
        t = sc.QUESTIONS["ink"].index(prompt)
        ids = [0] + [9] * 256 + [4] * (t + 1)
        hidden = {}
        for layer in layers:
            h = np.zeros((len(ids), 4), dtype=np.float32)
            h[1] = [ink + 1, 0, -5, layer]
            h[2] = [-2, 7, layer, 0]
            h[-1] = [ink, layer, t, -1]
            if self.drift:
                h[3, 2] += t  # A background token, invisible in the pooled residual.
            hidden[layer] = h
        return ids, hidden


def test_capture_pooling_templates_and_resume(tmp_path, monkeypatch):
    import torch

    mask = np.zeros((448, 448), dtype=np.uint8)
    mask[:28, :28] = 255
    mask[:14, 28:56] = 255
    Image.fromarray(mask).save(tmp_path / "mask.png")
    variants = []
    for i, ink in enumerate(sc.COLOR_WORDS):
        filename = f"{ink}.png"
        Image.new("RGB", (448, 448), (i, 0, 0)).save(tmp_path / filename)
        variants.append({"variant": ink, "image": filename})
    common = {"word": "lamp", "word_type": "neutral", "font": "fake", "mask": "mask.png",
              "variants": variants[::-1]}
    groups = [dict(common, group_id="first", split="dev"),
              dict(common, group_id="second", split="test_iid"),
              dict(common, group_id="third", split="dev", word_type="color", word=sc.COLOR_WORDS[0])]
    manifest = {"dataset_id": "tiny", "groups": groups, "config": {"size": 448}}
    monkeypatch.setattr(sc, "load_dataset", lambda _: manifest)
    backend = SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(image_token_id=9)))
    states = FakeStates()
    saes = _models(4, 8)
    out = tmp_path / "codes"
    args = (tmp_path, out, backend, states, saes, {}, {"model": "fake"}, "cpu")
    run_id = sc.capture_dataset(*args, max_groups=1)
    assert states.calls == 12
    assert sc.capture_dataset(*args) == sc.capture_dataset(*args) == run_id
    assert states.calls == 36
    records = sc.load_codes(out)
    assert len(records) == 3
    for r in records:
        assert r["meta"]["keep_tokens"] == (r["meta"]["group_id"] == "first")
        assert ("a_tok_L6" in r["arrays"]) == r["meta"]["keep_tokens"]
    with np.load(out / "groups/first/codes.npz") as archive:
        assert archive["a_tok_L6"].dtype == np.float16
    first = records[0]
    assert first["meta"]["n_glyph"] == 2
    assert first["meta"]["coverage_sum"] == 1.5
    for i, ink in enumerate(sc.COLOR_WORDS):
        with Image.open(tmp_path / f"{ink}.png") as image, torch.no_grad():
            for t, prompt in enumerate(sc.QUESTIONS["ink"]):
                _, hidden = states(backend, image, prompt, [6, 12, 21, 24])
                for site, layers in sc.SITE_LAYERS.items():
                    for layer in layers:
                        if site == "a":
                            tokens = hidden[layer][1:257]
                            np.testing.assert_array_equal(first["arrays"][f"a_tok_L{layer}"][i], tokens)
                            raw = (tokens[0] + 0.5 * tokens[1]) / 1.5
                            prefix = "a"
                        else:
                            tokens = hidden[layer][-1:]
                            raw = tokens[0]
                            prefix = f"c_t{t}"
                        raw_key = prefix.replace(site, f"{site}_h", 1) + f"_L{layer}"
                        np.testing.assert_allclose(first["arrays"][raw_key][i], raw)
                        for seed in sc.SEEDS:
                            model = saes[f"{site}{layer}", seed]
                            z = model.encode_raw(torch.from_numpy(tokens)).numpy()
                            expected = (z[0] + 0.5 * z[1]) / 1.5 if site == "a" else z[0]
                            key = raw_key.replace("_h", "_z") + f"_s{seed}"
                            np.testing.assert_allclose(first["arrays"][key][i], expected, atol=1e-6)
    states.drift = True
    with pytest.raises(ValueError, match="depend on the prompt"):
        sc.capture_group(tmp_path, groups[0], 448, backend, states, saes, "cpu", True)


def _shard(root, group_id, arrays, **meta):
    folder = root / "groups" / group_id
    atomic_json(folder / "meta.json", dict(meta, group_id=group_id))
    atomic_npz(folder / "codes.npz", **arrays)
    finish_shard(folder, "synthetic", ["codes.npz", "meta.json"])


def test_prepare_exact_cohort_rank_scores_and_bases(tmp_path):
    from experiments.sae_analysis.sae import save_checkpoint

    root = tmp_path / "models"
    saes = _models(64, 64, planted=True)
    with pytest.raises(FileNotFoundError):
        sc.load_saes(root, "cpu")
    for (name, seed), sae in saes.items():
        path = root / f"{name}_s{seed}" / "sae.pt"
        path.parent.mkdir(parents=True)
        save_checkpoint(sae, path, {})
    group_ids = [f"g{i:02d}" for i in range(48)]
    captured = tmp_path / "codes"
    config = {"dev_neutral_group_ids": group_ids, "dataset_id": "test",
              "sae_spec": sc._sae_spec(root, saes)}
    atomic_json(captured / "run.json", {"run_id": "synthetic", "spec": {"config": config}})
    ink = np.arange(6, dtype=np.float32)
    h = np.zeros((6, 64), dtype=np.float32)
    h[:, 1] = ink
    z = np.zeros_like(h)
    z[:, 3] = ink / 2
    arrays = {}
    for site, _, raw, code in sc._sites():
        if site.startswith("a"):
            # Two distinct token edits; their squared energies add before group averaging.
            arrays[raw.replace("_h", "_tok")] = np.stack([h, 2 * h], axis=1).astype(np.float16)
        else:
            arrays[raw] = h
            for seed in sc.SEEDS:
                arrays[f"{code}_s{seed}"] = z
    output = tmp_path / "prepared"
    for i, gid in enumerate(group_ids):
        # Make one final-token edit matrix attain the maximum possible rank of 48.
        full_rank = np.zeros_like(h)
        full_rank[:, i] = ink
        arrays["c_h_t1_L24"] = full_rank
        if i == 47:
            with pytest.raises(ValueError, match="all 48 manifest"):
                sc.prepare(captured, root, output)
        _shard(captured, gid, arrays, split="dev", word_type="neutral")
    summary = sc.prepare(captured, root, output)
    assert summary["n_dev_neutral"] == 48
    assert read_json(output / "prepared.json")["pairs"] == list(map(list, sc.PAIRS))
    with np.load(output / "prepared.npz") as archive:
        for site, _, _, _ in sc._sites():
            visual = site.startswith("a")
            for seed in sc.SEEDS:
                ranks = archive[f"rank_{site}_s{seed}"]
                assert ranks.dtype == np.int32 and ranks.shape == (30, 64)
                np.testing.assert_array_equal(ranks[:, :4], np.tile([3, 0, 1, 2], (30, 1)))
                expected = [(j - i) ** 2 * (5 if visual else 1) for i, j in sc.PAIRS]
                np.testing.assert_allclose(archive[f"rankscore_{site}_s{seed}"][:, 0], expected)
                assert summary["energy_fractions"][site]["sae"][str(seed)]["by_pair"] == [[1] * 4] * 30
            pca = archive[f"pca_{site}"]
            if site == "c24_t1":
                assert (archive[f"pcarank_{site}"] == 48).all()
                np.testing.assert_allclose(summary["energy_fractions"][site]["pca"]["mean_over_pairs"],
                                           np.minimum(sc.TOP_K, 48) / 48)
            else:
                assert (archive[f"pcarank_{site}"] == 1).all()
                assert np.all(np.abs(pca[:, 1, 0]) > 0.99)
                assert not pca[:, :, 1:].any()
            for draw, q in enumerate(archive[f"random_{site}"]):
                np.testing.assert_allclose(q.T @ q, np.eye(64), atol=1e-6)
                rng = np.random.default_rng([sc.BASIS_SEED, zlib.crc32(site.encode()), draw])
                reference, _ = np.linalg.qr(rng.standard_normal((64, 64)))
                np.testing.assert_array_equal(q, reference.astype(np.float32))


def test_selectivity_zero_variance_and_balanced_ink_noise():
    a = np.zeros((4, 6, 3))
    a[:, 2, 0] = 1
    a[2:, :, 1] = 10
    words = ["a", "a", "b", "b"]
    eta, preferred = sc.ink_selectivity(a, words)
    assert eta[0] == pytest.approx(1) and preferred[0] == 2
    assert np.isnan(eta[1:]).all()
    assert sc.word_selectivity(a, words)[1] == pytest.approx(1)
    a[:, 0, 1] += [0.01, -0.01, 0.01, -0.01]
    assert sc.ink_selectivity(a, words)[0][1] == pytest.approx(0)
    assert sc.word_selectivity(a, words)[1] > 0.999


@pytest.mark.parametrize(("scale", "offset", "expected", "expected_level"), [
    (1.0, 0.7, 0.0, 0.7),
    (0.6, 0.0, -0.4, -0.4),
])
def test_conflict_identity_codes(scale, offset, expected, expected_level):
    words = np.asarray(["lamp"] * 6 + list(sc.COLOR_WORDS) * 6)
    neutral = words == "lamp"
    color = ~neutral
    h = np.broadcast_to(np.eye(6), (len(words), 6, 6)).copy()
    h[color] = h[color] * scale + offset
    centered = np.eye(6) - 1 / 6
    projections = h @ (centered / np.linalg.norm(centered, axis=0))
    rng = np.random.default_rng(sc.BOOT_SEED)
    weights = tuple(sc._bootstrap_weights(mask.sum(), 80, rng) for mask in (neutral, color))
    args = (h, projections, np.ones(6, dtype=bool), np.arange(6), neutral, color, words, weights)
    contrast = sc._conflict(*args)
    level = sc._conflict(*args, level=True)
    for cohort in sc.COHORTS:
        for key in ("att_sae", "att_raw"):
            assert contrast[cohort][key]["estimate"] == pytest.approx(expected, abs=1e-9)
        assert not contrast[cohort]["change_in_z"]
        assert level[cohort]["att_sae"]["estimate"] == pytest.approx(expected_level)
        if offset:
            assert level[cohort]["att_raw"]["estimate"] == pytest.approx(0, abs=1e-9)
            assert level[cohort]["change_in_z"]


@pytest.mark.parametrize("sparse", [False, True])
def test_absorption_permutation_null(sparse):
    rng = np.random.default_rng(345)
    words = np.repeat(sc.COLOR_WORDS, 8)
    color = rng.random((len(words), 6, 4096))
    if sparse:
        indices = np.argpartition(color, 32, axis=-1)[:, :, :32]
        values = np.take_along_axis(color, indices, axis=-1)
        color.fill(0)
        np.put_along_axis(color, indices, values, axis=-1)
    result = sc._absorption(color, words, color[:1])
    assert result["n_eligible"] > 0
    assert result["count"] <= 0.01 * result["n_eligible"]
    assert result["count_uncalibrated"] > 0.5 * result["n_eligible"]
    assert result["null_eta_median"] == pytest.approx(0.7, abs=0.08)


def test_glyph_sizes_uses_dataset_masks_and_checks_dataset_id(tmp_path, monkeypatch):
    codes = tmp_path / "codes"
    data = tmp_path / "dataset"
    (data / "masks").mkdir(parents=True)
    ids = []
    groups = []
    for split in sc.CAPTURE_SPLITS:
        for index, word in enumerate(("lamp", *sc.COLOR_WORDS)):
            kind = "neutral" if index == 0 else "color"
            group_id = f"{split}-{index}"
            ids.append(group_id)
            if split in sc.TEST_SPLITS:
                mask_path = f"masks/{group_id}.png"
                mask = Image.new("L", (448, 448))
                mask.paste(255, (0, 0, 28, 28))
                mask.save(data / mask_path)
                groups.append({"group_id": group_id, "split": split, "word": word,
                               "word_type": kind, "font": "fake", "font_size": 64 + index,
                               "mask": mask_path})
            arrays = {raw: np.ones((6, 2), dtype=np.float32)
                      for _, _, raw, _ in sc._sites()}
            for _, _, _, code in sc._sites():
                for seed in sc.SEEDS:
                    arrays[f"{code}_s{seed}"] = np.ones((6, 2), dtype=np.float32)
            _shard(codes, group_id, arrays, split=split, word=word, word_type=kind,
                   font="fake", coverage_sum=1.0)
    config = {"group_ids": ids, "dataset_id": "matching"}
    atomic_json(codes / "run.json", {"run_id": "synthetic", "spec": {"config": config}})
    monkeypatch.setattr(sc, "load_dataset", lambda path, verify_images=False: {
        "dataset_id": "matching", "groups": groups})
    def unexpected_reconstruction(*args):
        pytest.fail("Dataset masks should bypass reconstruction.")

    monkeypatch.setattr(sc.dataset, "plan_groups", unexpected_reconstruction)
    monkeypatch.setattr(sc.dataset, "glyph_mask", unexpected_reconstruction)
    summary = sc.readout(codes, tmp_path / "out", n_boot=2, data=data)
    assert summary["glyph_source"] == "dataset_masks"
    for group in groups:
        assert summary["glyph_groups"][group["group_id"]] == {
            "font_size": group["font_size"], "coverage": 1.0}
    group = groups[0]
    split = group["split"]
    group["split"] = "dev"
    with pytest.raises(ValueError, match=f"Cannot match test group {group['group_id']}.*dataset manifest"):
        sc.readout(codes, tmp_path / "other", n_boot=2, data=data)
    group["split"] = split
    monkeypatch.setattr(sc, "load_dataset", lambda path, verify_images=False: {
        "dataset_id": "different", "groups": groups})
    with pytest.raises(ValueError, match="Dataset ID mismatch"):
        sc.readout(codes, tmp_path / "other", n_boot=2, data=data)


def test_readout_paired_attenuation_and_absorption(tmp_path, monkeypatch):
    codes = tmp_path / "codes"
    peak = 2
    ids = []
    plans = {split: [] for split in sc.TEST_SPLITS}
    group_index = 0
    for split in sc.CAPTURE_SPLITS:
        for w in range(-1, 6):
            word = "lamp" if w < 0 else sc.COLOR_WORDS[w]
            kind = "neutral" if w < 0 else "color"
            for layout in range(4):
                z = np.zeros((6, 5), dtype=np.float32)
                z[peak, 0] = 1 if split == "dev" or w in (-1, peak) else 0.5
                z[:, 1] = w + 1
                if w == peak:
                    z[peak, 2] = 2
                # Latent 3 selects another ink on dev but has no test ink effect.
                if split == "dev":
                    z[0, 3] = 1
                h = np.eye(6, dtype=np.float32) + layout
                arrays = {}
                for _, _, raw, code in sc._sites():
                    arrays[raw] = h
                    for seed in sc.SEEDS:
                        arrays[f"{code}_s{seed}"] = z
                ids.append(f"g{group_index:03d}")
                size = (60 + 10 * layout) if w < 0 else (60, 90, 59, 91)[layout]
                _shard(codes, ids[-1], arrays, split=split, word=word, word_type=kind,
                       font="fake", coverage_sum=size / 28)
                if split in plans:
                    plans[split].append({"group_id": ids[-1], "word": word, "word_type": kind,
                                         "text": word, "font": "fake", "font_size": size,
                                         "text_origin": (0, 0)})
                group_index += 1
    out = tmp_path / "report"
    # A missing group must fail even when every word stays represented.
    atomic_json(codes / "run.json", {"run_id": "synthetic",
                                     "spec": {"config": {"group_ids": ids + ["g999"]}}})
    with pytest.raises(ValueError, match="1 missing"):
        sc.readout(codes, out, n_boot=80)
    atomic_json(codes / "run.json", {"run_id": "synthetic",
                                     "spec": {"config": {"group_ids": ids, "dataset_seed": 123}}})
    # A duplicated shard (same group id and meta in another folder) must also fail: the id sets
    # match, only the multiplicity differs.
    duplicate = codes / "groups" / "zz_copy"
    shutil.copytree(codes / "groups" / ids[0], duplicate)
    with pytest.raises(ValueError, match="exactly once"):
        sc.readout(codes, out, n_boot=80)
    shutil.rmtree(duplicate)

    def plan_groups(split, seed, size, directory):
        assert seed in (123, 456) and size == 448
        return [dict(group, font_size=group["font_size"] + (2 if seed == 456 else 0))
                for group in reversed(plans[split])]

    def glyph_mask(text, font, font_size, origin, size):
        mask = Image.new("L", (size, size))
        mask.paste(255, (0, 0, font_size, 28))
        return mask

    monkeypatch.setattr(sc.dataset, "plan_groups", plan_groups)
    monkeypatch.setattr(sc.dataset, "glyph_mask", glyph_mask)
    group = plans["test_iid"].pop()
    with pytest.raises(ValueError, match=f"Cannot match test group {group['group_id']}"):
        sc.readout(codes, out, n_boot=80)
    plans["test_iid"].append(group)
    run = read_json(codes / "run.json")
    config = run["spec"]["config"]
    del config["dataset_seed"]
    atomic_json(codes / "run.json", run)
    first_test_group = plans["test_iid"][0]["group_id"]
    with pytest.raises(ValueError, match=f"Glyph coverage mismatch.*{first_test_group}.*seed 456"):
        sc.readout(codes, out, n_boot=80, seed=456)
    config["dataset_seed"] = 123
    atomic_json(codes / "run.json", run)
    sc.readout(codes, out, n_boot=80, seed=456)

    def invalid(value):
        raise ValueError(f"Invalid JSON number {value}")

    report = json.loads((out / "readout.json").read_text(), parse_constant=invalid)
    assert (out / "readout.md").read_text().count("## ") == 6
    assert report["conflict_metric"] == "within_group_contrast"
    assert report["dataset_seed"] == 123
    for split in sc.TEST_SPLITS:
        neutral_size = report["glyph_size"][split]["neutral"]
        assert neutral_size["n_groups"] == 4
        assert neutral_size["font_size"] == {"mean": 75, "range": [60, 90]}
        assert neutral_size["coverage"]["mean"] == pytest.approx(75 / 28)
    for seeds in report["sites"].values():
        for row in seeds.values():
            assert row["ink_selective_counts"][sc.COLOR_WORDS[peak]] == 1
            assert row["latents"]["eta_word"][1] == pytest.approx(1)
            assert row["latents"]["eta_ink"][4] is None
            absorption = row["absorption"]
            assert absorption["count"] == absorption["congruent_peak_fraction"] == 1
            assert row["absorption_uncalibrated"]["count"] == 1
            top = absorption["top10"][0]
            assert top["latent"] == 2 and top["congruent"]
            assert top["word"] == top["ink"] == sc.COLOR_WORDS[peak]
            assert top["peak_activation"] == 2 and top["neutral_same_ink"] == 0
            for split in sc.TEST_SPLITS:
                result = row["conflict"][split]
                assert result["skipped_nonpositive_by_ink"][sc.COLOR_WORDS[0]]["sae"] == 1
                assert result["n_sae_used"] == 1
                cell = result["incongruent"]
                assert cell["att_sae"]["estimate"] == pytest.approx(-0.5)
                assert cell["att_raw"]["estimate"] == pytest.approx(0, abs=1e-12)
                assert cell["difference"]["ci95"] == pytest.approx([-0.5, -0.5])
                assert cell["change_in_z"]
                assert result["congruent"]["att_sae"]["estimate"] == pytest.approx(0)
                matched = row["conflict_size_matched"][split]
                assert matched["n_neutral"] == 4 and matched["n_color"] == 12
                assert set(matched["retained_counts"]["incongruent"].values()) == {10}
                assert set(matched["retained_counts"]["congruent"].values()) == {2}
                assert matched["incongruent"]["att_sae"]["estimate"] == pytest.approx(-0.5)
                assert matched["congruent"] is None
                assert "Fewer than 6" in matched["reasons"]["congruent"]
