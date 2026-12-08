"""Local checks for the phase 2b Modal adapter."""

import sys

import pytest

pytest.importorskip("modal")

from experiments.stroop import modal_app, modal_submit


@pytest.mark.parametrize(
    "stage, env, expected",
    [
        ("collect", {"GENERIC_LAYERS": "21,24"}, ["bash", "experiments/stroop/sae_collect.sbatch"]),
        ("splice", {}, ["bash", "experiments/stroop/sae_splice.sbatch"]),
        ("train", {"SEEDS": "0 1 2"}, ["bash", "experiments/stroop/sae_train.sbatch"]),
        (
            "summary", {"SAE_ROOT": "runs/sae", "COLLECT": "runs/collect", "SPLICE": "runs/splice.json"},
            ["python", "-m", "experiments.stroop.sae_summary", "--sae-root", "runs/sae",
             "--collect-root", "runs/collect", "--output", "runs/sae", "--device", "cuda",
             "--splice", "runs/splice.json"],
        ),
        (
            "shape", {"SHAPE_DATA": "data/shape", "SHAPE_COLLECTION": "runs/shape"},
            ["python", "-m", "experiments.visual_binding.collect", "--data", "data/shape",
             "--output", "runs/shape", "--revision", modal_app.REVISION, "--layers", "6",
             "--candidate-batch", "4", "--prompt-batch", "4", "--seed", "20261115"],
        ),
    ],
)
def test_build_stage(stage, env, expected):
    argv, overrides = modal_app.build_stage(stage, env)
    assert argv == expected
    assert overrides.items() >= env.items()
    assert overrides["HF_HOME"] == "/model-cache"
    assert overrides["HF_HUB_OFFLINE"] == "1"
    assert overrides["PY"] == "python"


@pytest.mark.parametrize(
    "stage, env, error",
    [
        ("unknown", {}, "Unknown stage"),
        ("collect", {"EXTRA": "1"}, "EXTRA"),
        *[("train", {"SEEDS": value}, "SEEDS") for value in ("1;2", "$SEEDS", "`date`", "1\n")],
        *[("collect", {"DATA": value}, "DATA") for value in
          ("/data/x", "data/../x", "elsewhere/x", "data//x", "runs/x/", 123)],
        ("summary", {"COLLECT": "runs/collect"}, "SAE_ROOT"),
        ("summary", {"SAE_ROOT": "runs/sae"}, "COLLECT"),
        ("shape", {"SHAPE_COLLECTION": "runs/shape"}, "SHAPE_DATA"),
        ("shape", {"SHAPE_DATA": "data/shape"}, "SHAPE_COLLECTION"),
    ],
)
def test_build_stage_invalid(stage, env, error):
    with pytest.raises(ValueError, match=error):
        modal_app.build_stage(stage, env)


@pytest.fixture
def workspace(tmp_path):
    repo, work = tmp_path / "repo", tmp_path / "work"
    repo.mkdir()
    return repo, work


def _link_or_skip(repo, work):
    try:
        modal_app.link_workspace(repo, work)
    except OSError as error:
        if sys.platform != "win32":
            raise
        pytest.skip(f"Windows symlink creation is unavailable: {error}")


def test_link_workspace(workspace):
    repo, work = workspace
    _link_or_skip(repo, work)
    original_links = [(repo / name).lstat() for name in ("data", "runs")]
    modal_app.link_workspace(repo, work)
    for index, name in enumerate(("data", "runs")):
        link = repo / name
        assert link.is_symlink()
        assert link.resolve() == (work / name).resolve()
        assert (work / name).is_dir()
        assert link.lstat().st_mtime_ns == original_links[index].st_mtime_ns


def test_link_workspace_rejects_directory(workspace):
    repo, work = workspace
    (repo / "data").mkdir()
    with pytest.raises(RuntimeError, match="not a symlink"):
        modal_app.link_workspace(repo, work)


def test_compare_manifests():
    reference = {"dataset_id": "old", "config": {"seed": 42, "matplotlib_version": "3.8.0"},
                 "groups": [{"variants": [{"image_sha256": "original"}]}]}
    new = {**reference, "dataset_id": "new",
           "config": {"seed": 42, "matplotlib_version": "3.10.9"}}
    assert modal_app.compare_manifests(new, reference) == {
        "match": True, "same_dataset_id": False, "differences": [],
    }
    new.update(dataset_id="old", groups=[{"variants": [{"image_sha256": "changed"}]}])
    assert modal_app.compare_manifests(new, reference) == {
        "match": False, "same_dataset_id": True,
        "differences": ["groups[0].variants[0].image_sha256"],
    }


def test_compare_manifests_caps_differences():
    result = modal_app.compare_manifests({"groups": [0] * 30}, {"groups": [1] * 30})
    assert result["differences"] == [f"groups[{index}]" for index in range(20)]


@pytest.mark.parametrize("returncode", [0, 1])
def test_run_stage_local(workspace, monkeypatch, returncode):
    local = getattr(modal_app.run_stage, "local", None)
    if local is None:
        pytest.skip("Installed Modal version does not support local calls")
    repo, work = workspace
    _link_or_skip(repo, work)
    commits = []

    class Recorder:
        def commit(self):
            commits.append(True)

    monkeypatch.setattr(modal_app, "REPO_ROOT", repo)
    monkeypatch.setattr(modal_app, "WORK_ROOT", work)
    monkeypatch.setattr(modal_app, "work", Recorder())
    command = [sys.executable, "-c", "print('hi')" if returncode == 0 else "print('hi'); raise SystemExit(1)"]
    monkeypatch.setattr(modal_app, "build_stage", lambda stage, env: (command, {}))
    if returncode:
        with pytest.raises(RuntimeError, match="exited with status 1"):
            local("collect")
    else:
        result = local("collect")
        assert result["stage"] == "collect"
        assert result["returncode"] == 0
        assert result["seconds"] >= 0
    assert commits
    log, = (work / "logs").glob("collect-*.log")
    assert log.read_text(encoding="utf-8").splitlines()[-1] == "hi"
    if not returncode:
        assert result["log"] == str(log)


def test_parse_env():
    assert modal_submit.parse_env(["SEEDS=0 1", "MAX_GROUPS=", "SHAPE_LAYER=6"]) == {
        "SEEDS": "0 1", "MAX_GROUPS": "", "SHAPE_LAYER": "6",
    }


@pytest.mark.parametrize("entry", ["MISSING", "=value", "lower=1", "BAD-KEY=1", "KEY=a=b", " KEY=1"])
def test_parse_env_invalid(entry):
    with pytest.raises(ValueError, match="KEY=VALUE"):
        modal_submit.parse_env([entry])
