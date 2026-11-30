import numpy as np
import pytest
import torch

from experiments.sae_analysis.sae import TopKSAE, save_checkpoint
from experiments.visual_binding.common import atomic_json, read_json
from experiments.visual_binding.selection_decompose import decompose, edits_for, fit_selection, summarize
from experiments.visual_binding.selection_pairs import generate_pairs


@pytest.fixture
def tiny_saes():
    saes = []
    for seed in (0, 1):
        torch.manual_seed(seed)
        saes.append(TopKSAE(32, 16, 4, scale=2.0))
    return saes


@pytest.fixture
def run_args(tmp_path, tiny_backend, tiny_saes):
    data = tmp_path / "d"
    generate_pairs(data, 2, 1, seed=5, size=56)
    paths = []
    for i, sae in enumerate(tiny_saes):
        path = tmp_path / f"sae_{i}.pt"
        save_checkpoint(sae, path, {})
        paths.append(path)
    return {"data": data, "output": tmp_path / "out", "backend": tiny_backend,
            "model_spec": {"name": "tiny"}, "site": "final", "layer": 1, "split": "test",
            "select_split": "dev", "sae_paths": paths, "ks": (1, 4), "n_random": 2}


def _random_rows(n):
    generator = torch.Generator().manual_seed(5)
    return [{"h_r": torch.randn(1, 32, generator=generator),
             "h_d": torch.randn(1, 32, generator=generator)} for _ in range(n)]


def test_edit_algebra(tiny_saes):
    h_r, h_d = _random_rows(1)[0].values()
    dh = h_d - h_r
    ks, n_random, seed = (4, 16), 2, 5
    fit = fit_selection(_random_rows(40), tiny_saes, ks, n_random, seed)
    for meta, edit in edits_for(h_r, h_d, fit, tiny_saes, ks, n_random):
        family, k = meta["family"], meta["k"]
        if meta["norm_matched"]:
            torch.testing.assert_close(edit.norm(), dh.norm(), atol=0, rtol=1e-5)
        elif family == "raw":
            torch.testing.assert_close(edit, dh, atol=0, rtol=0)
        elif family == "sae_decoded":
            sae = tiny_saes[meta["sae"]]
            expected = sae.decode_raw(sae.encode_raw(h_d)) - sae.decode_raw(sae.encode_raw(h_r))
            torch.testing.assert_close(edit, expected, atol=1e-5, rtol=0)
        elif family == "pca":
            p = dh.new_tensor(fit["pca_components"][:k])
            torch.testing.assert_close(edit, (edit @ p.T) @ p, atol=1e-5, rtol=0)
            assert edit.norm() <= dh.norm()
        elif family == "random":
            rng = np.random.default_rng([seed, k, meta["random_seed"]])
            q, _ = np.linalg.qr(rng.standard_normal((32, k)))
            q = dh.new_tensor(q)
            torch.testing.assert_close(edit, (edit @ q) @ q.T, atol=1e-5, rtol=0)

    identity_fit = {**fit, "ks": [16], "pca_components": np.eye(32)[:16].tolist(),
                    "pca_rank": 16, "sae": [{**entry, "ranking": list(range(16))}
                                            for entry in fit["sae"]]}
    edits = {meta["name"]: edit for meta, edit in
             edits_for(h_r, h_d, identity_fit, tiny_saes, (16,), n_random)}
    torch.testing.assert_close(edits["sae_topk_k16[s0]"], edits["sae_decoded[s0]"], atol=0, rtol=0)
    expected = dh.clone()
    expected[:, 16:] = 0
    torch.testing.assert_close(edits["pca_k16"], expected, atol=0, rtol=0)


def test_fit_selection_deterministic_and_frozen(run_args, tiny_saes, monkeypatch):
    rows = _random_rows(40)
    ks = run_args["ks"]
    first = fit_selection(rows, tiny_saes, ks, 2, 5)
    assert first == fit_selection(rows, tiny_saes, ks, 2, 5)
    assert all(len(sae["ranking"]) == max(ks) for sae in first["sae"])

    run_id = decompose(**run_args)
    path = run_args["output"] / "selection.json"
    saved = read_json(path)
    assert saved["select_split"] == "dev"
    assert saved["n_rows"] == 4
    assert saved["pca_rank"] == 4
    mtime = path.stat().st_mtime_ns

    def unexpected_refit(*args, **kwargs):
        pytest.fail("A frozen selection was refitted.")

    monkeypatch.setattr("experiments.visual_binding.selection_decompose.fit_selection", unexpected_refit)
    assert decompose(**run_args) == run_id
    assert read_json(path) == saved
    assert path.stat().st_mtime_ns == mtime
    with pytest.raises(ValueError, match="Existing selection"):
        decompose(**{**run_args, "ks": (1, 2)})


def test_decompose_rows_and_resume(run_args):
    run_id = decompose(**run_args)
    paths = list((run_args["output"] / "groups").glob("*.json"))
    assert len(paths) == 1
    path = paths[0]
    record = read_json(path)
    assert record["run_id"] == run_id
    assert record["split"] == "test"
    ks, n_random = len(run_args["ks"]), run_args["n_random"]
    n_saes = len(run_args["sae_paths"])
    expected = 1 + n_saes * (1 + 2 * ks) + 2 * ks + 2 * ks * n_random
    outcomes = {*record["candidates"], "other"}
    for template in (0, 1):
        rows = [row for row in record["rows"] if row["template"] == template]
        assert len({row["name"] for row in rows}) == len(rows) == expected
        assert all(np.isfinite(row["log_probs"]).all() for row in rows)
        assert all(row["outcome"] in outcomes for row in rows)
    mtime = path.stat().st_mtime_ns
    assert decompose(**run_args) == run_id
    assert path.stat().st_mtime_ns == mtime


def test_summarize(run_args):
    decompose(**run_args)
    output = run_args["output"]
    edit_names = set()
    for path in (output / "groups").glob("*.json"):
        record = read_json(path)
        for baseline in record["baselines"].values():
            for role in ("receiver", "donor"):
                baseline[role]["correct"] = True
        atomic_json(path, record)
        edit_names.update(row["name"] for row in record["rows"])

    summary = summarize(output, n_boot=20, seed=5)
    assert read_json(output / "summary.json") == summary
    assert summary["edits"].keys() == edit_names
    raw = summary["edits"]["raw"]
    raw_shifts = [row["d_sel"] for row in record["rows"] if row["name"] == "raw"]
    assert raw["median_d_sel"] == pytest.approx(np.mean(raw_shifts))
    assert raw["ci_d_sel"] == [raw["median_d_sel"]] * 2
    assert raw["n_groups"] == 1
    assert raw["fraction_of_raw"] == (1.0 if raw["median_d_sel"] else None)
    assert set(summary["per_sae"]) == {"0", "1"}
    for i in (0, 1):
        assert summary["per_sae"][str(i)].keys() == {
            row["name"] for row in record["rows"] if row["sae"] == i
        }

    foreign = dict(record)
    foreign["group_id"] = "foreign"
    foreign["run_id"] = "another-run"
    atomic_json(output / "groups" / "foreign.json", foreign)
    filtered = summarize(output, n_boot=20, seed=5)
    assert filtered["n_files_skipped"] == 1
    assert filtered["edits"] == summary["edits"]


def test_validation(run_args, tmp_path):
    path = tmp_path / "wrong_dimension.pt"
    save_checkpoint(TopKSAE(31, 16, 4, scale=2.0), path, {})
    with pytest.raises(ValueError, match="input dimension"):
        decompose(**{**run_args, "sae_paths": [path]})
    with pytest.raises(ValueError, match="Invalid patch site"):
        decompose(**{**run_args, "site": "invalid"})
    with pytest.raises(ValueError, match="ks must not exceed the hidden size 32"):
        decompose(**{**run_args, "ks": (64,)})
