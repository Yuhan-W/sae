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


def test_readout_paired_attenuation_and_absorption(tmp_path):
    codes = tmp_path / "codes"
    peak = 2
    ids = []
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
                _shard(codes, ids[-1], arrays, split=split, word=word, word_type=kind)
                group_index += 1
    out = tmp_path / "report"
    # A missing group must fail even when every word stays represented.
    atomic_json(codes / "run.json", {"run_id": "synthetic",
                                     "spec": {"config": {"group_ids": ids + ["g999"]}}})
    with pytest.raises(ValueError, match="1 missing"):
        sc.readout(codes, out, n_boot=80)
    atomic_json(codes / "run.json", {"run_id": "synthetic", "spec": {"config": {"group_ids": ids}}})
    # A duplicated shard (same group id and meta in another folder) must also fail: the id sets
    # match, only the multiplicity differs.
    duplicate = codes / "groups" / "zz_copy"
    shutil.copytree(codes / "groups" / ids[0], duplicate)
    with pytest.raises(ValueError, match="exactly once"):
        sc.readout(codes, out, n_boot=80)
    shutil.rmtree(duplicate)
    sc.readout(codes, out, n_boot=80)

    def invalid(value):
        raise ValueError(f"Invalid JSON number {value}")

    report = json.loads((out / "readout.json").read_text(), parse_constant=invalid)
    assert (out / "readout.md").read_text().count("## ") == 3
    for seeds in report["sites"].values():
        for row in seeds.values():
            assert row["ink_selective_counts"][sc.COLOR_WORDS[peak]] == 1
            assert row["latents"]["eta_word"][1] == pytest.approx(1)
            assert row["latents"]["eta_ink"][4] is None
            absorption = row["absorption"]
            assert absorption["count"] == absorption["congruent_peak_fraction"] == 1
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
