"""Split discipline, derivative, projection and real tiny-model circuit tests."""

from collections import Counter

import numpy as np
import pytest
import torch
from PIL import Image

from experiments.sae_analysis.sae import TopKSAE, save_checkpoint
from experiments.stroop import circuit as c, dataset
from experiments.stroop.tests.test_attention_hooks import tiny_backend
from experiments.visual_binding.common import atomic_json, atomic_npz, digest, file_hash, read_json


def toy_data(path, splits=dataset.DEFAULT_SPLITS):
    path.mkdir()
    Image.new("RGB", (28, 28), "white").save(path / "toy.png")
    sha = file_hash(path / "toy.png")
    groups = []
    for split in splits:
        for word in ("red", "garden"):
            kind = dataset.word_type(word)
            variants = []
            for ink in dataset.VARIANTS:
                condition = ("black" if ink == "black" else "neutral" if kind == "neutral" else
                             "congruent" if ink == word else "incongruent")
                variants.append(dict(variant=ink, ink=ink, condition=condition, image="toy.png",
                                     image_sha256=sha, ink_answer=None if ink == "black" else ink,
                                     word_answer=word))
            groups.append(dict(group_id=f"{split}-{word}", pair_id=word, font="toy",
                               text=word, word=word, word_type=kind, variants=variants,
                               split=split, mask="toy.png", mask_sha256=sha))
    manifest = dict(groups=groups, config=dict(questions=dataset.QUESTIONS, splits=splits, size=28,
                                              candidates=dataset.CANDIDATES))
    manifest["dataset_id"] = digest(manifest)
    atomic_json(path / "manifest.json", manifest)
    return manifest["dataset_id"]


def toy_saes(root, dataset_id):
    hashes, arrays = {}, {}
    for s in c.SEEDS:
        torch.manual_seed(s)
        sae = TopKSAE(64, 80, 24, scale=.05)
        path = root / f"c24_s{s}" / "sae.pt"
        path.parent.mkdir(parents=True)
        save_checkpoint(sae, path, {})
        hashes[f"c24_s{s}"] = file_hash(path)
        for t in (0, 1):
            arrays[f"rank_c24_t{t}_s{s}"] = np.tile(np.arange(64), (len(c.PAIRS), 1))
    atomic_json(root / "prepared.json", dict(dataset_id=dataset_id, inks=c.COLOR_WORDS,
                                             pairs=c.PAIRS, sae_sha256=hashes, n_dev_neutral=1))
    atomic_npz(root / "prepared.npz", **arrays)


def toy_backend(new=False):
    b = tiny_backend(new)
    b.stroop_spec = dict(model="tiny25" if new else "tiny2", dtype="float32")
    # Fix the two baseline choices without bypassing the attention layers.
    with torch.no_grad():
        image = Image.new("RGB", (28, 28), "white")
        prompts = [b.prepare(image, [q]) for q in dataset.QUESTIONS["ink"]]
        ends = torch.cat([b.model.model(**x, use_cache=False).last_hidden_state[:, -1]
                          for x in prompts])
        b.model.lm_head.weight.zero_()
        b.model.lm_head.weight[[20, 22]] = 5 * torch.linalg.pinv(ends).T
    return b


@pytest.fixture
def fast_cpu():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_nomination_and_leakage():
    row = dict(group_id="dev-a", split="dev", word="red", t0={"prediction": "red"},
               condition="incongruent", dla=np.arange(3 * 3 * 12).reshape(3, 3, 12).tolist())
    selected = c.nominate([row], [15, 16, 17])
    assert selected["word_heads"]["4"][0] == [17, 11]
    assert selected["ink_heads"]["4"][0] == [15, 0]
    for k, draws in selected["random_matched"].items():
        assert len(draws) == 5
        for draw in draws:
            assert Counter(l for l, _ in draw) == Counter(l for l, _ in selected["word_heads"][k])
            assert len(set(map(tuple, draw))) == int(k)
    assert c.nominate([row], [15, 16, 17]) == selected
    with pytest.raises(ValueError, match="leakage"):
        c.nominate([dict(row, split="test_iid")], [15, 16, 17])
    with pytest.raises(ValueError, match="leakage"):
        c.check_split([row], False)
    with pytest.raises(ValueError, match="Self"):
        c.check_self(torch.ones(4), torch.ones(4) + .01)
    # Candidate log-probs remain strictly checked (< 1e-3) even when BF16 full-vocab tolerance allows 1 ULP on an irrelevant token.
    ref = torch.tensor([-10.0, 2.0, 2.0, 1.0])
    ulp = torch.tensor([-10.0625, 2.0, 2.0, 1.0])
    assert c.check_self(ref, ulp, candidate_ids=[1, 2], vocab_tol=0.13) == pytest.approx(0.0625)
    with pytest.raises(ValueError, match="candidate"):
        c.check_self(ref, torch.tensor([-10.0, 2.01, 2.0, 1.0]), candidate_ids=[1, 2], vocab_tol=0.13)


@torch.inference_mode()
def test_site_bounded_selection_and_writes(fast_cpu):
    layers = [22, 24, 26, 27]
    dla = np.zeros((3, len(layers), 4))
    dla[2] = [[-4, -3, -2, -1], [1, 2, 3, 4], [-9, -8, -7, -6], [6, 7, 8, 9]]
    row = dict(group_id="dev-a", split="dev", word="red", t0={"prediction": "red"},
               condition="incongruent", dla=dla.tolist())
    frozen = c.nominate([row], layers, site=24, budgets=(2, 6))
    assert frozen["word_heads"]["2"] == [[27, 3], [27, 2]]
    assert frozen["ink_heads"]["2"] == [[26, 0], [26, 1]]
    assert frozen["site_word_heads"]["2"] == [[24, 3], [24, 2]]
    assert frozen["site_ink_heads"]["2"] == [[22, 0], [22, 1]]
    for kind, controls in (("word_heads", "random_matched"), ("ink_heads", "random_ink_matched")):
        assert frozen["counts_at_site"][kind] == {"2": 0, "6": 2}
        for k, heads in frozen["site_" + kind].items():
            assert len(heads) == int(k) and all(l <= 24 for l, _ in heads)
            draws = frozen["site_" + controls][k]
            assert len(draws) == 5
            for sample in draws:
                assert Counter(l for l, _ in sample) == Counter(l for l, _ in heads)
                assert len(set(map(tuple, sample))) == int(k)
    with pytest.raises(ValueError, match="through L24"):
        c.nominate([row], layers, site=24, budgets=(9,))

    b = tiny_backend(depth=28)
    blocks = b.model.model.language_model.layers
    for l in layers:
        blocks[l].self_attn.o_proj = torch.nn.Linear(64, 48, bias=False)
    z = torch.randn(2, len(layers), 4, 16)
    writes = c.sum_writes(b, frozen, z, site=24)
    assert not writes["word_2"].any() and not writes["ink_2"].any()
    for key, heads in c.head_sets(frozen, bounded=True):
        expected = sum(c.head_residual_write(blocks[l].self_attn, z[:, layers.index(l), h], h)
                       for l, h in heads)
        np.testing.assert_allclose(writes[key], expected.numpy(), atol=1e-6)
    assert writes["site_word_2"].shape == writes["site_ink_2"].shape == (2, 48)
    assert "site_random4_2" in writes and "site_random_ink4_2" in writes


def test_zero_intrusion_cannot_nominate(tmp_path):
    folder = tmp_path / "groups/dev-a"
    atomic_json(tmp_path / "run.json", dict(run_id="dev", spec=dict(config=dict(groups=["dev-a"]))))
    atomic_json(folder / "rows.json", [dict(group_id="dev-a", split="dev", condition="incongruent")])
    atomic_npz(folder / "writes.npz", c24=np.ones((1, 8), np.float32),
               site_word_4=np.zeros((1, 8), np.float32))
    c.finish_shard(folder, "dev", ["rows.json", "writes.npz"])
    with pytest.raises(ValueError, match="all-zero.*site_word_4.*seed 1"):
        c._nominate_intrusion(tmp_path, {1: TopKSAE(8, 16, 4)}, "site_word_4")


def test_behavior_interference_primary_and_sensitivity():
    rows = []
    for t in (0, 1):
        for condition, word, blue, red in (("incongruent", "red", .3, .6), ("neutral", "garden", .2, .2)):
            rows.append(dict(group_id=word, split="test_iid", question="ink", word=word, font="toy",
                             condition=condition, template=t, ink="blue", answer="blue", correct=blue >= red,
                             prediction="blue" if blue >= red else "red",
                             log_probs={"blue": np.log(blue), "red": np.log(red)}))
    summary = c.behavior_summary(rows, n_boot=10)
    for t in (0, 1):
        cell = summary[f"test_iid/T{t}"]
        assert cell["interference"]["estimate"] == pytest.approx(np.log(.3 / .2))
        assert cell["interference_normalized"]["estimate"] == pytest.approx(np.log((.3 / .9) / (.2 / .4)))


def test_replay_scopes_and_tensor_block_output(fast_cpu):
    b = toy_backend()
    x = b.prepare(Image.new("RGB", (28, 28), "white"), [dataset.QUESTIONS["ink"][0]])
    layers = [0, 1]
    rec = c.capture_prompt(b, x, layers, (1,), replay=True)
    plans = c.edit_plans(layers, rec["trace"], None, None, compact=True)
    for mode in ("v_vis", "k_vis"):
        assert all(edit.scope == "post" for edit in plans[mode].values())
        assert all(edit.scope == "last" for edit in plans[f"{mode}_last"].values())
    def tensor_only(_module, args, out):
        return out[0] if isinstance(out, tuple) else out

    handles = [block.register_forward_hook(tensor_only) for block in b.model.model.language_model.layers]
    try:
        scores, error = c.replay(b, rec, plans)
    finally:
        for handle in handles:
            handle.remove()
    assert error < 1e-5
    for score in scores.values():
        assert score["log_probs"] == pytest.approx(rec["score"]["log_probs"], abs=1e-5)


def test_projection_and_derivative(fast_cpu):
    m = c.projection_metrics([[3, 4, 0], [0, 0, 0]], np.eye(3)[:, [0, 0]])
    np.testing.assert_allclose(m["cosine"], [.6, 0])
    np.testing.assert_allclose(m["latent_cosines"][0], [.6, .6])
    np.testing.assert_allclose(m["fractional_projection"], [.36, 0])
    b = toy_backend()
    x = torch.randn(64, requires_grad=True)
    logits = b.model.lm_head(b.model.model.language_model.norm(x))
    contrast = logits[20:22].logsumexp(0) - logits[22:24].logsumexp(0)
    exact, = torch.autograd.grad(contrast, x)
    torch.testing.assert_close(c.rms_contrast(b, dict(logits=logits, final=x), "red", "blue"), exact)


def test_locked_pipeline_and_bridge(tmp_path, fast_cpu):
    b = toy_backend()
    data, out = tmp_path / "data", tmp_path / "run"
    dataset_id = toy_data(data)
    kwargs = dict(layers=[0, 1], budgets=(2,), site=1)
    frozen = c.run_circuit(data, out, b, "discover", **kwargs)
    assert frozen["n_errors"] == 5
    assert all(g.startswith("dev") for g in frozen["groups"])
    with pytest.raises(ValueError, match="leakage"):
        c.run_circuit(data, out, b, "test", splits=["dev"], **kwargs)
    c.run_circuit(data, out, b, "test", **kwargs)
    shard = out / "test/groups/test_font-red/writes.npz"
    stamp = shard.stat().st_mtime_ns
    with np.load(shard) as f:
        assert f["word_2"].shape == f["ink_2"].shape == f["random4_2"].shape == (6, 64)
        assert f["site_word_2"].shape == f["site_ink_2"].shape == (6, 64)
    c.run_circuit(data, out, b, "test", **kwargs)
    assert stamp == shard.stat().st_mtime_ns
    sae = tmp_path / "sae"
    toy_saes(sae, dataset_id)
    cfg = c.sae_bridge(data, out, sae, sae, backend=b, k=2)
    assert cfg["nomination_split"] == "dev" and len(cfg["word_intrusion"]) == 3
    assert cfg["site_bounded"]
    for r in c.load_rows(out / "bridge_causal"):
        assert r["split"] in c.TEST_SPLITS
        assert r["norm"] == pytest.approx(r["random_norm"], abs=1e-6)
        assert set(r["projections"]) == {name for name, _ in c.head_sets(frozen, bounded=True)}
    summary = c.summarize(out)
    assert summary["n_boot"] == 1000 and summary["max_self_abs"] < 1e-3
    assert summary["bridge"]["causal"]
    assert "test_font/neutral/zero/word_2/total" in summary["effects"]
    assert "test_iid/incongruent/rescue/q_vis" in summary["effects"]
    for mode in ("v_vis", "k_vis", "v_vis_last", "k_vis_last",
                 "zero/random4_2/total", "replace/word_2/vis_only"):
        effect = summary["effects"][f"test_iid/incongruent/{mode}"]
        assert effect["baseline_errors"] == 5
        assert effect["rescue"]["estimate"] == effect["flips"] / 5
        assert len(effect["delta_margin"]["ci95"]) == 2
    path = out / "head_selection.json"
    atomic_json(path, dict(read_json(path), n_errors=123))
    with pytest.raises(ValueError, match="digest"):
        c.run_circuit(data, out, b, "test", **kwargs)


def test_legacy_bridge_uses_unprefixed_writes(tmp_path, fast_cpu, monkeypatch):
    data, out, sae = tmp_path / "data", tmp_path / "legacy", tmp_path / "sae"
    toy_saes(sae, toy_data(data))
    b = toy_backend()
    nominate = c.nominate

    def legacy_selection(*args, **kwargs):
        frozen = nominate(*args, **kwargs)
        return {k: v for k, v in frozen.items() if not k.startswith("site_") and k != "counts_at_site"}

    monkeypatch.setattr(c, "nominate", legacy_selection)
    for mode in ("discover", "test"):
        c.run_circuit(data, out, b, mode, layers=[0, 1], site=1, budgets=(2,), max_groups=1, compact=True)
    config = c.sae_bridge(data, out, sae, sae, k=2)
    assert not config["site_bounded"]
    for row in c.load_rows(out / "bridge", require_all=True):
        assert "word_2" in row["projections"] and "site_word_2" not in row["projections"]
