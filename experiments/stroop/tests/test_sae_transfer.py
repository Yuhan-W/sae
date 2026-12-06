"""Exercise SAE transfer writes, provenance and paired group summaries on CPU."""

import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from experiments.sae_analysis.sae import TopKSAE, save_checkpoint
from experiments.stroop import dataset, sae_transfer as st
from experiments.stroop.tests.test_transfer import FAKE_SPEC, FakeBackend
from experiments.visual_binding.common import atomic_json, atomic_npz, complete_shard, read_json


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    monkeypatch.setitem(dataset.SPLITS, "test_iid", {
        "fonts": dataset.TRAIN_FONTS[:1], "words": ("garden", "green", dataset.LETTERS), "layouts": 1})
    data = tmp_path / "data"
    layers = {"a": (0,), "c": (2,)}
    root, codes, prepared = (tmp_path / name for name in ("saes", "codes", "prepared"))
    saes, arrays = {}, {}
    manifest = dataset.generate(data, splits=["test_iid"], size=224)
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(7)
        for name in ("a0", "c2"):
            for s in st.SEEDS:
                sae = TopKSAE(6, st.KMAX, 2, scale=2.)
                sae.W_enc.copy_(torch.eye(st.KMAX, 6))
                sae.W_dec.copy_(torch.eye(6, st.KMAX))
                if s == 2:
                    sae.W_dec.mul_(0.5)
                saes[name, s] = sae
                folder = root / f"{name}_s{s}"
                folder.mkdir(parents=True)
                save_checkpoint(sae, folder / "sae.pt", {})
    for key in ("a0", "c2_t0", "c2_t1"):
        basis = np.eye(6, st.KMAX, dtype=np.float32)
        arrays[f"pca_{key}"] = np.stack([basis] * len(st.PAIRS))
        arrays[f"pcarank_{key}"] = np.full(len(st.PAIRS), 6, dtype=np.int32)
        arrays[f"random_{key}"] = np.stack([
            np.pad(np.roll(basis[:, :6], r, axis=1), ((0, 0), (0, st.KMAX - 6)))
            for r in range(st.N_RANDOM)])
        for s in st.SEEDS:
            rows = [np.concatenate((np.roll(np.arange(6, dtype=np.int32), j + s),
                                    np.arange(6, st.KMAX, dtype=np.int32))) for _, j in st.PAIRS]
            arrays[f"rank_{key}_s{s}"] = np.stack(rows)
    spec = st._sae_spec(root, saes)
    hashes = {key: val["sha256"] for key, val in spec["checkpoints"].items()}
    meta = {"dataset_id": manifest["dataset_id"], "sae_sha256": hashes, "codes_run_id": "test-codes"}
    capture_spec = {**FAKE_SPEC, "processor": {"fake": True, "padding_side": "left"}}
    atomic_json(codes / "run.json", {"run_id": "test-codes", "spec": {"config": {"model_spec": capture_spec}}})
    atomic_json(prepared / "prepared.json", meta)
    atomic_npz(prepared / "prepared.npz", **arrays)
    backend = FakeBackend()
    output = tmp_path / "out"
    args = (data, root, prepared, codes, output, backend, FAKE_SPEC)
    kwargs = dict(splits=("test_iid",), layers_by_site=layers, device="cpu", saes=saes, max_batch=4)
    try:
        yield SimpleNamespace(args=args, kwargs=kwargs, backend=backend, output=output, data=data,
                              prepared=prepared, arrays=arrays, saes=saes, meta=meta, manifest=manifest)
    finally:
        torch.set_num_threads(threads)


def test_shards_and_questions(tiny):
    run_id = st.transfer_run(*tiny.args, **tiny.kwargs, max_groups=1)
    assert len(list((tiny.output / "groups").iterdir())) == 1
    assert st.transfer_run(*tiny.args, **tiny.kwargs) == run_id
    calls = tiny.backend.calls
    assert st.transfer_run(*tiny.args, **tiny.kwargs) == run_id
    assert tiny.backend.calls == calls
    for group in tiny.manifest["groups"]:
        folder = tiny.output / "groups" / group["group_id"]
        assert complete_shard(folder, run_id)
        rows = read_json(folder / "rows.json")
        assert len(rows) == (12 if group["word_type"] == "letters" else 24)
        for row in rows:
            ink = row["question"] == "ink"
            assert ink or group["word_type"] != "letters"
            assert row["excluded"] == (group["word_type"] != "color" and row["template"] == 1)
            assert ("geometry" in row) == (ink and (row["site"] == "c" or row["template"] == 0))
            if "geometry" in row:
                for scopes in row["geometry"].values():
                    assert scopes.keys() == ({"all", "glyph", "background"} if row["site"] == "a" else {"all"})
            effects = row["dM"]
            assert row["norm"].keys() == row["requested_norm"].keys() == effects.keys()
            assert row["clean_chunk_diff"] == 0
            assert effects["none"] == effects["self"] == 0
            for s in (0, 1):
                assert effects[f"dec_s{s}"] == effects["raw"]
            if ink and row["site"] == "c":
                assert effects["raw"] == row["natural"]
            if not ink:
                competitor = row["ink_from"] if row["ink_to"] == row["word"] else row["ink_to"]
                assert row["word_competitor"] == competitor
            if ink and row["pair_type"] == "neutral":
                for s in st.SEEDS:
                    assert effects[f"sae_s{s}_k{st.KMAX}"] == effects[f"dec_s{s}"]
                assert effects[f"pca_k{st.KMAX}"] == effects["raw"]
                matched = [v for name, v in row["requested_norm"].items() if name.endswith("_nm")]
                assert len(matched) == len(st.TOP_K) * (len(st.SEEDS) + 1 + st.N_RANDOM)
                assert row["zero_norm"] == matched.count(0)
                for value in matched:
                    if value:
                        assert value == pytest.approx(row["requested_norm"]["raw"])
            else:
                assert effects.keys() == {"none", "self", "raw", *(f"dec_s{s}" for s in st.SEEDS)}

    st._summarize(SimpleNamespace(runs=tiny.output, output=None, n_boot=20, seed=1))
    report = (tiny.output / "summary.md").read_text(encoding="utf-8")
    assert report.count("\n## ") == 3
    summary = read_json(tiny.output / "summary.json")
    assert summary["n_excluded"] == 18
    assert summary["completed_groups"] == summary["planned_groups"] == 3
    json.dumps(summary, allow_nan=False)


def test_budget_options(tiny):
    def run_rows(name, **options):
        output = tiny.output.with_name(name)
        data, root, prepared, codes, _, backend, spec = tiny.args
        st.transfer_run(data, root, prepared, codes, output, backend, spec, **tiny.kwargs, **options)
        rows = [row for group in tiny.manifest["groups"]
                for row in read_json(output / "groups" / group["group_id"] / "rows.json")]
        return output, rows

    _, full = run_rows("full", budget_pairs="all")
    output, limited = run_rows("limited", budget_pairs="all", top_k=(1, 4))
    config = read_json(output / "run.json")["spec"]["config"]
    assert config["budget_pairs"] == "all"
    assert config["top_k"] == [1, 4]
    assert config["questions"] == ["ink", "word"]

    base_keys = {"none", "self", "raw", *(f"dec_s{s}" for s in st.SEEDS)}
    budget_keys = {
        name for k in (1, 4) for name in (
            f"pca_k{k}", f"pca_k{k}_nm",
            *(f"sae_s{s}_k{k}{suffix}" for s in st.SEEDS for suffix in ("", "_nm")),
            *(f"rand{r}_k{k}_nm" for r in range(st.N_RANDOM)),
        )
    }
    assert {row["pair_type"] for row in limited if row["question"] == "ink"} == set(st.PAIR_TYPES)
    for row, baseline in zip(limited, full, strict=True):
        assert {key: row[key] for key in ("group_id", "ink_from", "ink_to", "template", "site", "question")} == {
            key: baseline[key] for key in ("group_id", "ink_from", "ink_to", "template", "site", "question")}
        expected = base_keys | budget_keys if row["question"] == "ink" else base_keys
        assert row["dM"].keys() == expected
        if row["question"] == "word":
            assert baseline["dM"].keys() == base_keys
        assert row["dM"] == {key: baseline["dM"][key] for key in expected}

    _, ink_only = run_rows("ink-only", budget_pairs="all", top_k=(1, 4), questions=("ink",))
    assert ink_only == [row for row in limited if row["question"] == "ink"]

    summary = st.summarize(limited, n_boot=20, seed=1)
    assert summary["top_k"] == [1, 4]
    assert set(summary["budget"]) == {"test_iid/a0", "test_iid/c2"}
    for key, verdict in summary["budget"].items():
        assert verdict == summary["budget_by_kind"][f"{key}/neutral"]
        assert {"sae_k1", "pca_k4_nm", "rand_k4_nm"} <= verdict.keys()
        assert "pca_k16" not in verdict
        assert f"{key}/conflict" in summary["budget_by_kind"]
    json.dumps(summary, allow_nan=False)

    st._summarize(SimpleNamespace(runs=output, output=None, n_boot=20, seed=1))
    report = (output / "summary.md").read_text(encoding="utf-8").split("## Budget fractions")[1]
    assert "| Site | Pairs | Method | k |" in report
    assert report.index("| c2 | neutral |") < report.index("| a0 | conflict |")
    assert "| a0 | conflict | PCA | 4 |" in report
    assert "| PCA | 16 |" not in report


@pytest.mark.parametrize("options", [
    {"budget_pairs": "x"},
    {"top_k": (4, 1)},
    {"top_k": (0,)},
    {"top_k": (st.KMAX + 1,)},
    {"top_k": ()},
    {"top_k": (1, 1)},
    {"top_k": (1.0,)},
    {"top_k": (True,)},
    {"questions": ("word",)},
    {"questions": ()},
    {"questions": ("ink", "other")},
])
def test_invalid_options(tiny, options):
    with pytest.raises(ValueError, match=next(iter(options))):
        st.transfer_run(*tiny.args, **tiny.kwargs, **options)
    assert tiny.backend.calls == 0
    assert not tiny.output.exists()


def test_written_values_and_chunking(tiny, monkeypatch):
    pair = (1, 2)
    row = {"question": "ink", "template": 0, "group_id": "g", "word_type": "neutral",
           "pair_type": "neutral"}
    images = [Image.new("RGB", (56, 56), dataset.INKS[dataset.COLOR_WORDS[i]]) for i in pair]
    args = (tiny.backend, images, row, pair, {"a": (0,), "c": (2,)}, np.array([0., 1., 0., 1.]),
            tiny.saes, tiny.arrays, "cpu")
    original = st.run_conditions
    clean, chunks = [], []
    writes = {}
    drift = 0.
    seen_layers = set()

    def inspect(backend, inputs, layer, positions, conditions, sequences, capture=None):
        scores, saved = original(backend, inputs, layer, positions, conditions, sequences, capture)
        if layer is None:
            clean.append(saved)
        else:
            chunks.append((layer, conditions))
            writes.update({(layer, name): (kind, value) for name, kind, value in conditions})
            if layer in seen_layers:
                # Shift the target ink's two surface scores, including the clean reference.
                scores[:, 2 * pair[1]:2 * pair[1] + 2] += drift
            seen_layers.add(layer)
        return scores, saved

    monkeypatch.setattr(st, "run_conditions", inspect)
    top_k = (1, 4, 6)
    single, _ = st.measure_prompt(*args, max_batch=100, top_k=top_k)
    assert len(chunks) == 2
    chunks.clear()
    seen_layers.clear()
    chunked, _ = st.measure_prompt(*args, max_batch=4, top_k=top_k)
    assert single == chunked
    for layer in (0, 2):
        batches = [conditions for index, conditions in chunks if index == layer]
        assert all(batch[0] == st.CLEAN[0] and len(batch) == 4 for batch in batches)
        assert batches[-1][-1] == ("_pad0", "self", None)
        assert all("_pad0" not in result["dM"] for result in chunked)
        delta = clean[1][layer] - clean[0][layer]
        assert writes[layer, "raw"][0] == "replace"
        np.testing.assert_array_equal(writes[layer, "raw"][1], clean[1][layer])
        for s in st.SEEDS:
            kind, value = writes[layer, f"dec_s{s}"]
            assert kind == "add"
            expected = delta * (0.5 if s == 2 else 1.)
            np.testing.assert_array_equal(value, expected)
            key = "a0" if layer == 0 else "c2_t0"
            first = tiny.arrays[f"rank_{key}_s{s}"][st.PAIRS.index(pair), 0]
            restricted = np.zeros_like(delta)
            restricted[:, first] = expected[:, first]
            np.testing.assert_array_equal(writes[layer, f"sae_s{s}_k1"][1], restricted)
        np.testing.assert_array_equal(writes[layer, "pca_k6"][1], delta)
        np.testing.assert_array_equal(writes[layer, "pca_k1_nm"][1], np.zeros_like(delta))
    assert all(r["zero_norm"] > 0 and r["norm"]["raw"] > 0 for r in single)

    seen_layers.clear()
    drift = 1e-6
    shifted, _ = st.measure_prompt(*args, max_batch=4, top_k=top_k)
    for baseline, result in zip(single, shifted):
        assert result["clean_chunk_diff"] == pytest.approx(drift, abs=1e-12)
        assert result["dM"] == pytest.approx(baseline["dM"], abs=1e-12)
    seen_layers.clear()
    drift = 1e-2
    with pytest.raises(ValueError, match="Clean margin changed across chunks"):
        st.measure_prompt(*args, max_batch=4, top_k=top_k)

    # At full latent width the restricted decoder equals the two raw-unit reconstructions' difference.
    width = st.KMAX
    for s in st.SEEDS:
        tiny.arrays[f"rank_a0_s{s}"] = np.tile(np.arange(width), (len(st.PAIRS), 1))
    edits, *_ = st._site_edits(clean[0][0], clean[1][0], tiny.saes, "a0", tiny.arrays, "a0",
                               st.PAIRS.index(pair), {}, True, "cpu", torch.float64, top_k=(width,))
    by_name = {name: value for name, _, value in edits}
    for s in st.SEEDS:
        np.testing.assert_array_equal(by_name[f"sae_s{s}_k{width}"], by_name[f"dec_s{s}"])


def test_bfloat16_written_norm(tiny):
    h_i = np.array([[1., 0., 0., 0., 0., 0.]], dtype=np.float32)
    h_j = h_i.copy()
    h_j[0, 0] += 2 ** -7
    with torch.no_grad():
        tiny.saes["a0", 2].W_dec.mul_(0.5)
    _, norms, requested_norms, zero_norm, _ = st._site_edits(
        h_i, h_j, tiny.saes, "a0", {}, "a0", 0, {}, False, "cpu", torch.bfloat16, top_k=st.TOP_K)
    assert norms["raw"] == requested_norms["raw"] == 2 ** -7
    assert norms["dec_s2"] == 0
    assert requested_norms["dec_s2"] == 2 ** -9
    assert zero_norm == 0


def test_provenance_and_dimensions(tiny):
    path = tiny.prepared / "prepared.json"
    for field, wrong, message in (("codes_run_id", "different", "codes run ID"),
                                  ("sae_sha256", {}, "SAE hashes")):
        atomic_json(path, {**tiny.meta, field: wrong})
        with pytest.raises(ValueError, match=message):
            st.transfer_run(*tiny.args, **tiny.kwargs)
    atomic_json(path, tiny.meta)
    with pytest.raises(ValueError, match="capture model"):
        st.transfer_run(*tiny.args[:-1], {**FAKE_SPEC, "revision": "different"}, **tiny.kwargs)
    for key, wrong in (("pca_a0", tiny.arrays["pca_a0"][:, :-1]),
                       ("rank_c2_t1_s1", tiny.arrays["rank_c2_t1_s1"] + st.KMAX)):
        atomic_npz(tiny.prepared / "prepared.npz", **{**tiny.arrays, key: wrong})
        with pytest.raises(ValueError, match="prepared array|latent ranking"):
            st.transfer_run(*tiny.args, **tiny.kwargs)
    assert tiny.backend.calls == 0
    assert not tiny.output.exists()


def test_paired_summary():
    def row(gid, raw, metric, excluded=False, template=0, kind="neutral"):
        effects = {"raw": raw, "self": 0, "none": 0}
        for s, share in enumerate((0.9, 0.8, 0.75)):
            effects.update({f"dec_s{s}": raw / 2, f"sae_s{s}_k1": share * raw,
                            f"sae_s{s}_k1_nm": 0.8 * raw})
        effects.update(pca_k1=raw / 4, pca_k1_nm=raw)
        effects.update({f"rand{r}_k1_nm": raw * r / 4 for r in range(3)})
        return {"group_id": gid, "split": "test_iid", "site": "a", "layer": 0, "question": "ink",
                "template": template, "pair_type": kind, "natural": raw * 2, "dM": effects,
                "geometry": {"0": {"all": {"delta_norm": metric, "cos_recon": None}}},
                "excluded": excluded}

    rows = [row("a", 2, 4), row("a", 6, 8), row("b", 8, 10), row("x", 900, 900, True)]
    report = st.summarize(rows, n_boot=300)
    assert (report["n_rows"], report["n_excluded"]) == (4, 1)
    cell = report["results"]["test_iid/ink/pooled/a0/neutral"]
    assert cell["n_groups"] == 2
    assert cell["dM"]["raw"] == {"median": 6, "ci95": [4, 8]}
    assert cell["natural"]["median"] == 12
    assert cell["decoded_fraction"]["0"] == {"median": 0.5, "ci95": [0.5, 0.5]}
    assert cell["fraction"]["rand_k1_nm"] == {"median": 0.25, "ci95": [0.25, 0.25]}
    verdict = report["budget"]["test_iid/a0"]
    assert not verdict["sae_k1"]["carries"]
    assert verdict["sae_k1_nm"]["carries"]
    assert not verdict["pca_k1"]["ge_0.80"]
    assert verdict["pca_k1_nm"]["ge_0.80"]
    geometry = report["geometry"]["test_iid/a0/0/all"]
    assert geometry["delta_norm"] == {"median": 8, "ci95": [6, 10], "n_groups": 2}
    assert geometry["cos_recon"] == {"median": None, "ci95": None, "n_groups": 0}
    mixed = st.summarize([row("a", 0, 0), row("b", 2, 1)], n_boot=300)
    mixed_cell = mixed["results"]["test_iid/ink/pooled/a0/neutral"]
    assert 0 < mixed_cell["n_valid_ratio_boot"] < 300
    assert mixed_cell["decoded_fraction"]["0"]["ci95"] == [0.5, 0.5]
    zero = st.summarize([row("a", 0, 0, kind=k) for k in st.PAIR_TYPES[2:]])
    conflict = zero["results"]["test_iid/ink/pooled/a0/conflict"]
    assert conflict["fraction"]["raw"] is None and conflict["n_rows"] == 3
    json.dumps([zero, mixed, report], allow_nan=False)
