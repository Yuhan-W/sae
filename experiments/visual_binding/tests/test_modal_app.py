"""Exercise the Modal entry points locally without running cloud jobs."""
from types import SimpleNamespace

import pytest
import torch

from experiments.visual_binding import collect, dataset
from experiments.visual_binding.common import complete_shard, read_json


def test_local_modal_workflow(tmp_path, monkeypatch, tiny_backend):
    pytest.importorskip("modal")
    from experiments.visual_binding import modal_app

    def generate_small(output, groups, seed):
        return original_generate(output, groups=groups, seed=seed, size=56)

    original_generate = dataset.generate
    commits = []

    def record_commit():
        commits.append(set(tmp_path.glob("pilot/*/*/*/complete.json")))

    monkeypatch.setattr(modal_app, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(modal_app, "runs", SimpleNamespace(commit=record_commit))
    monkeypatch.setattr(dataset, "generate", generate_small)
    monkeypatch.setattr(collect, "backend_from_args", lambda args, size: tiny_backend)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "local fixture")
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 0)

    with pytest.raises(ValueError, match="letters"):
        modal_app.prepare.local("../outside")

    modal_app.prepare.local("pilot", seed=6)
    modal_app.collect_gpu.local("pilot")
    directory = tmp_path / "pilot"
    collection = directory / "collection"
    assert len(commits[-1]) == 1
    assert complete_shard(next(iter(commits[-1])).parent, read_json(collection / "run.json")["run_id"])
    assert read_json(directory / "collection-latest.json")["gpu"] == "local fixture"

    with pytest.raises(ValueError, match="Complete collection"):
        modal_app.patch_gpu.local("pilot", per_split=1)
    modal_app.analyze_cpu.local("pilot", allow_partial=True)
    assert read_json(directory / "analysis-partial" / "analysis.json")["partial"]

    modal_app.collect_gpu.local("pilot", max_groups=20)
    assert sorted(len(snapshot) for snapshot in commits) == [len(snapshot) for snapshot in commits]
    assert set(range(21)).issubset({len(snapshot) for snapshot in commits})
    modal_app.patch_gpu.local("pilot", per_split=1, max_pairs=1)
    assert len(commits[-1]) == 21
    modal_app.analyze_cpu.local("pilot", include_patches=True, allow_partial=True)
    result = read_json(directory / "analysis-with-patches-partial" / "analysis.json")
    assert result["patching"]["metrics"]
    assert len(result["included_groups"]) == 20
