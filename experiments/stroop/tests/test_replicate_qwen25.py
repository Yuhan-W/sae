"""Cross-model and no-refit OOD tests using offline tiny Qwen vision towers."""

import numpy as np
import pytest
import torch

from experiments.stroop import circuit as c, ood_stylized as ood, replicate_qwen25 as rep
from experiments.stroop.tests.test_circuit import toy_backend, toy_data, toy_saes
from experiments.visual_binding.common import atomic_json, atomic_npz, file_hash, read_json


@pytest.fixture
def fast_cpu():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def vision_backend(new):
    b = toy_backend(new)
    prepare = b.prepare
    def pixels(image, prompts):
        x = prepare(image, prompts)
        return dict(x, image_grid_thw=torch.tensor([[1, 2, 4]]), pixel_values=torch.zeros(8, 1176))
    b.prepare = pixels
    return b


def test_prefetch(monkeypatch):
    calls = []
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda **kw: calls.append(kw))
    for revision in ("main", "x" * 40, "1" * 40):
        with pytest.raises(ValueError, match="SHA"):
            rep.prefetch(revision)
    rep.prefetch()
    assert calls == [dict(repo_id=rep.QWEN25_MODEL, revision=rep.QWEN25_REVISION)]


def test_qwen25_and_ood(tmp_path, fast_cpu, monkeypatch):
    clean = tmp_path / "clean"
    dataset_id = toy_data(clean)
    out = tmp_path / "run"
    rep.qwen25(clean, out, vision_backend(True), sites=(0, 1), layers=(0, 1), budgets=(2,))
    geo25 = read_json(out / "qwen25/geometry/directions.json")
    assert geo25["calibration_groups"] == ["dev-garden"]
    assert geo25["layers"] == [0, 1]
    # Freeze a separate clean Qwen2 discovery and Phase 1 archive.
    b = vision_backend(False)
    discovery = tmp_path / "phase3a"
    c.run_circuit(clean, discovery, b, "discover", layers=(0, 1), site=1, budgets=(2,))
    frozen = discovery / "head_selection.json"
    before = file_hash(frozen)
    geometry = tmp_path / "geometry"
    atomic_json(geometry / "directions.json", dict(dataset_id=dataset_id, inks=c.COLOR_WORDS,
                                                  n_neutral_dev_groups=1, layers=[1]))
    atomic_npz(geometry / "directions.npz", **{
        f"c_ink_t{t}_L1_{c.COLOR_WORDS[i]}_{c.COLOR_WORDS[j]}": np.full(64, .01 * (j - i))
        for i, j in c.PAIRS for t in (0, 1)})
    data = tmp_path / "paired"
    ood.generate(data, max_groups=2)
    monkeypatch.setattr(rep, "fit_directions", lambda *a: pytest.fail("Refit on OOD"))
    monkeypatch.setattr(c, "nominate", lambda *a: pytest.fail("Head selection on OOD"))
    sae = tmp_path / "sae"
    toy_saes(sae, dataset_id)
    rep.ood_transfer(data, out, b, geometry, frozen, sae_root=sae, prepared=sae, max_groups=2)
    assert file_hash(frozen) == before
    summary = rep.summarize(out, n_boot=35)
    q = summary["qwen25"]
    assert "word/black" in q["behavior"]["test_iid/T1"]["accuracy"]
    for mode in ("k_vis", "v_vis", "k_vis_last", "v_vis_last"):
        assert f"test_font/incongruent/{mode}" in q["effects"]
    assert "test_font/incongruent/zero/word_2/total" in q["effects"]
    o = summary["ood-transfer"]
    for split in ood.SPLITS:
        for metric in ("interference", "interference_normalized"):
            assert o["behavior"][f"{split}/T0"][metric]["estimate"] is not None
    assert "ood_clean/incongruent/zero/word_2/total" in o["effects"]
    assert o["stylized_minus_clean"]["T0/accuracy"]["ci95"] == [0., 0.]
    assert o["sae"] and "transfer/sae4_s2" in o["stylized_minus_clean"]
    assert "ood_stylized/ink/pooled/c/1/conflict" in o["transfer"]["results"]
    rep.ood_transfer(data, tmp_path / "optional", b, geometry, frozen, max_groups=1)
    smoke = rep.summarize(tmp_path / "optional", n_boot=10)["ood-transfer"]
    assert smoke["sae"] is None and smoke["n_test_groups"] == 2
    assert smoke["behavior"]["ood_clean/T0"]["interference"]["estimate"] is None
