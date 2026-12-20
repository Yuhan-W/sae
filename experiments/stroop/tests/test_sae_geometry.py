"""Planted CPU checks for the c24 geometry analysis."""

import numpy as np
import pytest
import torch

from experiments.sae_analysis.sae import TopKSAE, save_checkpoint
from experiments.stroop import sae_geometry as geo
from experiments.visual_binding.common import atomic_json, atomic_npz, file_hash, finish_shard, read_json


def test_transfer_arithmetic():
    sae = TopKSAE(8, 16, 4, scale=2.)
    a, b = torch.randn(2, 3, 16)
    indices = torch.tensor([0, 2, 3, 7])
    expected = ((b - a)[:, indices] @ sae.W_dec[:, indices].T) * sae.scale
    assert torch.equal(geo.sae_budget_write(a, b, sae, indices), expected)
    rng = np.random.default_rng(7)
    delta, p = rng.normal(size=(3, 8)), rng.normal(size=(8, 4))
    np.testing.assert_array_equal(geo.pca_write(delta, p), (delta @ p) @ p.T)


def test_ink_indexing_and_joint_permutation():
    profile = np.eye(6)
    local = np.array([[i, j, *[a for a in range(6) if a not in (i, j)][:2]]
                      for i, j in geo.FORWARD_PAIRS])
    assert geo._indexed(profile, local).all()
    profile[:, 0] = 0
    profile[2, 1] = 1
    assert geo._preferences(profile)[0][:2].tolist() == [-1, -1]
    z = np.stack([np.eye(6)] * 3)
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(9):
        shuffled = np.stack([group[rng.permutation(6)] for group in z])
        draws.append(geo._indexed(shuffled.mean(axis=0), local)[0].mean())
    out = geo._profiles(z, {"pooled": slice(None)}, local, 9, np.random.default_rng(42))
    assert out["pooled"]["all"] == geo._null(1., np.array(draws), True)


def test_alignment_allows_a_fully_excluded_pair():
    rows = np.ones((len(geo.PAIRS), 2, 5))
    rows[:, :, 3:] = 0
    rows[[geo.FORWARD[0], geo.REVERSE[0]], :, 4] = 1
    primary = geo._aggregate(rows, rows[:, :, 4] == 0)
    result = {"A": [dict(split=split, word_type="neutral", comparison="sae4_pca1",
                        seed=s, template=t, primary=primary, matched=primary,
                        zero_sae_rate=0, zero_pca_rate=2 / len(geo.PAIRS))
                    for split in geo.TEST_SPLITS for s in geo.SEEDS for t in (0, 1)]}
    geo._summarize(result)
    assert primary["counts"].count(0) == 2
    assert result["aligned"]


def test_frequency_matched_samples():
    frequency = np.array([0, .1, .1, .1, .9, .9])
    active = np.flatnonzero(frequency)
    bins, pools = geo._frequency_deciles(frequency, active)
    rng = np.random.default_rng(42)
    samples = geo._matched_samples(np.array([0, 1, 4]), bins, pools, 8, rng, "the union null")
    assert np.isin(samples[:, :2], [1, 2, 3]).all()
    assert np.isin(samples[:, 2], [4, 5]).all()
    assert (samples[:, 0] != samples[:, 1]).all()
    with pytest.raises(ValueError, match="Insufficient active latents.*union null"):
        geo._matched_samples(np.array([0, 1, 2, 3]), bins, pools, 8, rng, "the union null")


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    monkeypatch.setattr(geo, "KMAX", 16)
    monkeypatch.setattr(geo, "load_dataset", lambda _: {"dataset_id": "tiny"})
    threads = torch.get_num_threads()
    torch.set_num_threads(1)

    def build(name, relative_diff=0, invalid_state=False):
        root = tmp_path / name
        prepared, codes, transfer = [root / p for p in ("prepared", "codes", "transfer")]
        atomic_json(codes / "run.json", {"run_id": "tiny-run"})
        hashes, arrays = {}, {}
        for s in geo.SEEDS:
            sae = TopKSAE(8, 16, 8, scale=1.)
            with torch.no_grad():
                sae.W_enc.zero_()
                sae.W_enc[:8, 7] = 1
                if name == "zero":
                    sae.W_enc[0, 7] = 0
                else:
                    sae.W_enc[0, 0] = 1
                sae.W_dec.copy_(torch.roll(torch.eye(8, 16), int(name == "orthogonal"), 0))
            path = root / f"c24_s{s}" / "sae.pt"
            path.parent.mkdir(parents=True)
            save_checkpoint(sae, path, {})
            hashes[path.parent.name] = file_hash(path)
            for t in (0, 1):
                arrays[f"rank_c24_t{t}_s{s}"] = np.tile(np.arange(16), (30, 1))
                arrays[f"pca_c24_t{t}"] = np.tile(np.eye(8, 16), (30, 1, 1))
                arrays[f"pcarank_c24_t{t}"] = np.full(30, 4)
        atomic_json(prepared / "prepared.json", dict(dataset_id="tiny", codes_run_id="tiny-run",
                                                     sae_sha256=hashes))
        atomic_npz(prepared / "prepared.npz", **arrays)
        for split in ("dev", *geo.TEST_SPLITS):
            for g in range(2):
                gid = f"{split}_{g}"
                folder = codes / "groups" / gid
                meta = dict(group_id=gid, split=split, word_type="neutral")
                atomic_json(folder / "meta.json", meta)
                h = np.ones((6, 8), dtype=np.float32)
                h[:, 0] += np.arange(6) + g
                h *= 1 + relative_diff
                h_t1 = h.copy()
                if invalid_state and gid == "dev_0":
                    h_t1[0, 0] = np.nan
                atomic_npz(folder / "codes.npz", c_h_t0_L24=h, c_h_t1_L24=h_t1)
                finish_shard(folder, "tiny-run", ["meta.json", "codes.npz"])
                if split != "dev":
                    rows = [dict(**meta, site="c", layer=24, question="ink", pair_type="neutral",
                                 template=t, excluded=t == 1, ink_from=geo.COLOR_WORDS[0],
                                 ink_to=geo.COLOR_WORDS[1]) for t in (0, 1)]
                    atomic_json(transfer / "groups" / gid / "rows.json", rows)
        return f"{name}=" + ",".join(map(str, (root, prepared, codes, transfer)))

    try:
        yield build
    finally:
        torch.set_num_threads(threads)


def test_cli_geometry(tmp_path, synthetic):
    output = tmp_path / "out"
    args = ["run", "--data", str(tmp_path), "--output", str(output), "--n-null", "3"]
    for name in ("aligned", "orthogonal", "zero"):
        args.extend(["--run", synthetic(name)])
    geo.main(args)
    assert read_json(output / "manifest.json")["runs"]["zero"]["index"] == 2
    assert "Alignment" in (output / "geometry.md").read_text(encoding="utf-8")
    path = output / "geometry.json"
    assert "NaN" not in path.read_text()
    report = read_json(path)
    for item in report["additive"]:
        assert item["rank"] == 1
        assert all(r["median"] == 0 for r in item["residual"].values())
    for name, expected in (("aligned", 1), ("orthogonal", 0), ("zero", 0)):
        result = report["runs"][name]
        assert result["aligned"] == bool(expected)
        for row in result["A"]:
            assert row["primary"]["ordered"]["cos_pca"] == expected
            assert row["matched"]["ordered"]["cos_pca"] is None
            assert row["zero_sae_rate"] == int(name == "zero")
        assert all(r["rows"] == 2 and r["cos_pca"] == expected for r in result["behavioral"])
        for d in result["dictionaries"]:
            assert d["static"][0]["observed"] == int(name != "orthogonal")
            assert d["B3"]["inactive"] == int(name == "zero")


@pytest.mark.parametrize("field", ["codes_run_id", "sae_sha256"])
def test_provenance(tmp_path, synthetic, field):
    specs = [synthetic("first")]
    path = tmp_path / "first/prepared/prepared.json"
    meta = read_json(path)
    meta[field] = "bad" if field == "codes_run_id" else {}
    atomic_json(path, meta)
    error = "codes_run_id" if field == "codes_run_id" else "Checkpoint hash"
    with pytest.raises(ValueError, match=error):
        geo.run(tmp_path / "out", tmp_path, specs, 2)


def test_capture_state_tolerance(tmp_path, synthetic):
    first = synthetic("first")
    near = synthetic("near", relative_diff=1e-6)
    output = tmp_path / "out"
    geo.run(output, tmp_path, [first, near], 2)
    runs = read_json(output / "manifest.json")["runs"]
    assert runs["first"]["max_relative_state_diff"] == 0
    assert runs["near"]["max_relative_state_diff"] == pytest.approx(1e-6, rel=.1)
    report = read_json(output / "geometry.json")["runs"]
    assert report["first"]["A"] == report["near"]["A"]

    far = synthetic("far", relative_diff=1e-2)
    with pytest.raises(ValueError, match="Capture mismatch.*dev_0"):
        geo.run(output, tmp_path, [first, far], 2)


@pytest.mark.parametrize("later_run", [False, True], ids=["reference", "later"])
def test_capture_rejects_nonfinite_states(tmp_path, synthetic, later_run):
    specs = [synthetic("first")] if later_run else []
    specs.append(synthetic("invalid", invalid_state=True))
    with pytest.raises(ValueError, match="Non-finite capture states for dev_0 c_h_t1_L24"):
        geo.run(tmp_path / "out", tmp_path, specs, 2)
