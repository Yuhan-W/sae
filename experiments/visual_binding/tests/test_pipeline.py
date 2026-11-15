import numpy as np
import pytest
from experiments.visual_binding.dataset import generate
from experiments.visual_binding.collect import collect
from experiments.visual_binding.patch import patch_run
from experiments.visual_binding.analyze import analyze, grouped_interval, fit_probe
from experiments.visual_binding.common import read_json, complete_shard


def test_real_model_end_to_end_and_resume(tmp_path, tiny_backend):
    data, collection, patches, report = [tmp_path/name for name in ("data", "collection", "patches", "report")]
    manifest = generate(data, groups=20, size=56, seed=6)
    spec = {"name": "local-random-test-fixture", "revision": "none", "dtype": "float32", "device": "cpu", "seed": 7}
    run_id = collect(data, collection, tiny_backend, spec, prompt_batch=3, max_groups=1)
    group = manifest["groups"][0]
    artifact = collection / "groups" / group["group_id"] / "base.npz"
    before = artifact.stat().st_mtime_ns
    assert complete_shard(artifact.parent, run_id)
    with pytest.raises(ValueError, match="incomplete"):
        analyze(data, collection, report, bootstrap=20)
    partial = analyze(data, collection, report, allow_partial=True, bootstrap=20)
    assert partial["partial"]
    assert len(partial["missing_groups"]) == 19
    collect(data, collection, tiny_backend, spec, prompt_batch=3)
    assert artifact.stat().st_mtime_ns == before
    # Resume is idempotent and respects JSON-normalized model config.
    collect(data, collection, tiny_backend, spec, prompt_batch=3)
    with pytest.raises(ValueError, match="configuration/source changed"):
        collect(data, collection, tiny_backend, spec, prompt_batch=2)
    patch_run(data, collection, patches, tiny_backend, spec, per_split=1)
    patch_run(data, collection, patches, tiny_backend, spec, per_split=1)
    result = analyze(data, collection, report, patches=patches, bootstrap=40)
    assert not result["partial"]
    assert len(result["included_groups"]) == 20
    assert result["probes"]["layer_1/position_shape/target_shape"]["status"] == "ok"
    assert result["behavior"] and result["paired_changes"] and result["descriptive_alignment"]
    assert result["patching"]["metrics"]
    for file in patches.glob("pairs/*/results.json"):
        for row in read_json(file)["rows"]:
            if row["control"] == "identity":
                assert row["max_score_change"] < 1e-5
            if row["control"] == "cross_scene_opposite_role":
                assert len(set(row["labels"].values())) == 3
    # Refuse corrupted completed output; do not silently trust or overwrite it.
    artifact.write_bytes(b"broken")
    with pytest.raises(ValueError, match="Corrupt completed shard"):
        collect(data, collection, tiny_backend, spec, prompt_batch=3)


def test_atomic_incomplete_group_is_recomputed(tmp_path, tiny_backend):
    data, collection = tmp_path/"data", tmp_path/"collection"
    manifest = generate(data, groups=20, size=56)
    group = manifest["groups"][0]["group_id"]
    incomplete = collection / "groups" / group
    incomplete.mkdir(parents=True)
    (incomplete / "base.npz").write_bytes(b"interrupted write")
    run_id = collect(data, collection, tiny_backend, {"fixture": True}, prompt_batch=8, max_groups=1)
    assert complete_shard(incomplete, run_id)
    with np.load(incomplete / "base.npz", allow_pickle=False) as values:
        assert values["last_0"].shape == (8,32)
        assert values["visual_0"].shape == (4,32)


def test_group_bootstrap_weights_groups_not_repeated_queries():
    result = grouped_interval([1,1,1,0], ["a","a","a","b"], repeats=100)
    assert result["mean"] == .5
    assert result["groups"] == 2
    assert grouped_interval([None], ["a"])["mean"] is None


def test_linear_probe_holds_out_test_and_scales_train_only():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(120, 4))
    labels = (x[:,0] > 0).astype(str)
    splits = np.array(["train"]*60+["validation"]*20+["test_iid"]*20+["test_composition"]*20)
    first = fit_probe(x, labels, splits)
    changed = x.copy(); changed[80:] *= 10000
    second = fit_probe(changed, labels, splits)
    assert first["C"] == second["C"]
    assert first["validation_accuracy_by_C"] == second["validation_accuracy_by_C"]
    assert first["splits"]["test_iid"]["accuracy"] > .8


def test_patch_uncertainty_accounts_for_reused_donors():
    from experiments.visual_binding.analyze import dependency_clusters, dependent_interval
    pairs = [{"receiver":"a","donor":"b","random_donor":"c"},
             {"receiver":"d","donor":"b","random_donor":"d"},
             {"receiver":"e","donor":"f","random_donor":"e"}]
    clusters = dependency_clusters(pairs)
    assert clusters["a"] == clusters["d"]
    assert clusters["a"] != clusters["e"]
    result = dependent_interval([1,1,0], ["a","d","e"], clusters, seed=1, repeats=100)
    assert result["mean"] == pytest.approx(2/3)
    assert result["dependence_components"] == 2
    one = dependent_interval([1,0], ["a","d"], clusters, seed=1, repeats=100)
    assert one["ci95"] is None


def test_resume_rejects_changed_runtime(tmp_path, monkeypatch):
    from experiments.visual_binding import common
    common.initialize_run(tmp_path, {"purpose":"runtime-check"})
    environment = common.provenance()
    environment["packages"]["torch"] = "different-version"
    monkeypatch.setattr(common, "provenance", lambda: environment)
    with pytest.raises(ValueError, match="configuration/source changed"):
        common.initialize_run(tmp_path, {"purpose":"runtime-check"})
