import pytest
import torch
from PIL import Image

from experiments.visual_binding.common import atomic_json, read_json
from experiments.visual_binding.dataset import SHAPES
from experiments.visual_binding.model import Patch
from experiments.visual_binding.selection_pairs import generate_pairs
from experiments.visual_binding.selection_sweep import CONDITIONS, SITES, locate_word, parse_list, sweep


MODEL_SPEC = {"name": "local-random-test-fixture", "revision": "none", "dtype": "float32",
              "device": "cpu", "seed": 7}
LAYERS = [0, 2]


@pytest.fixture
def pair_data(tmp_path):
    data = tmp_path / "data"
    generate_pairs(data, 2, 1, seed=4, size=56)
    return data


def test_locate_word(tiny_backend):
    image = Image.new("RGB", (56, 56))
    tokenizer = tiny_backend.processor.tokenizer
    templates = ("What shape is on the {}? Answer with one word.",
                 "Name the shape of the {} object. Answer with one word.")
    for template in templates:
        for word in ("left", "right"):
            inputs = tiny_backend.prepare(image, [template.format(word)])
            ids = inputs["input_ids"][0]
            position = locate_word(tokenizer, ids, word)
            assert ids[position].item() == tokenizer.encode(word, add_special_tokens=False)[0]
    for question, count in (("What shape?", 0), ("left left", 2)):
        inputs = tiny_backend.prepare(image, [question])
        with pytest.raises(ValueError, match=f"Position word 'left' found {count} times"):
            locate_word(tokenizer, inputs["input_ids"][0], "left")


def test_score_patch_position_backward_compatible(tiny_backend):
    backend = tiny_backend
    inputs = backend.prepare(Image.new("RGB", (56, 56)), ["What shape is on the left?"])
    ids = inputs["input_ids"]
    position = locate_word(backend.processor.tokenizer, ids[0], "left")
    patch = Patch(1, torch.linspace(-1, 1, 32).unsqueeze(0))
    final = ids.shape[1] - 1
    # Include a multi-token candidate to exercise both scoring passes.
    for candidates in (SHAPES, (*SHAPES, "dark blue")):
        baseline = backend.score(inputs, candidates)
        assert backend.score(inputs, candidates, patch=patch) == backend.score(
            inputs, candidates, patch=patch, patch_position=final)
        assert backend.score(inputs, candidates, patch=Patch(1, None), patch_position=position) == baseline
        patched = backend.score(inputs, candidates, patch=patch, patch_position=position)
        assert patched["log_probs"] != baseline["log_probs"]
    for invalid in (-1, final + 1):
        with pytest.raises(ValueError, match="patch_position"):
            backend.score(inputs, SHAPES, patch=patch, patch_position=invalid)


def test_sweep_rows_and_identity(tmp_path, pair_data, tiny_backend):
    output = tmp_path / "run"
    run_id = sweep(pair_data, output, tiny_backend, MODEL_SPEC, LAYERS, groups_limit=2)
    paths = sorted((output / "groups").glob("*.json"))
    assert [path.stem for path in paths] == ["g0000", "g0001"]
    for path in paths:
        record = read_json(path)
        assert record["run_id"] == run_id
        assert record["group_id"] == path.stem
        assert record["split"] == "dev"
        candidates = record["candidates"]
        assert set(candidates) == {"original", "transfer", "content", "donor_left"}
        baselines = record["baselines"]
        assert set(baselines) == {"0", "1"}
        roles = {"receiver", "donor", "donor_same_query"}
        answers = {"receiver": "original", "donor": "content", "donor_same_query": "donor_left"}
        for baseline in baselines.values():
            assert set(baseline) == roles | {"positions"}
            assert set(baseline["positions"]) == roles
            for role in roles:
                assert set(baseline["positions"][role]) == set(SITES)
                scored = baseline[role]
                assert set(scored) == {"log_probs", "prediction", "correct"}
                assert len(scored["log_probs"]) == 6
                assert scored["prediction"] in SHAPES
                assert scored["correct"] == (scored["prediction"] == candidates[answers[role]])

        rows = record["rows"]
        assert len(rows) == 40
        assert {(row["template"], row["site"], row["layer"], row["condition"]) for row in rows} == {
            (template, site, layer, condition) for template in (0, 1) for site in SITES
            for layer in LAYERS for condition in CONDITIONS
        }
        for row in rows:
            assert set(row) == {"group_id", "split", "template", "condition", "site", "layer", "position",
                                "logp", "log_probs", "prediction", "outcome", "max_score_change"}
            assert row["group_id"] == record["group_id"]
            assert row["split"] == record["split"]
            baseline = baselines[str(row["template"])]
            assert row["position"] == baseline["positions"]["receiver"][row["site"]]
            assert len(row["log_probs"]) == 6
            assert row["logp"] == {label: row["log_probs"][SHAPES.index(shape)]
                                   for label, shape in candidates.items()}
            assert row["prediction"] in SHAPES
            assert row["outcome"] == next(
                (label for label, shape in candidates.items() if shape == row["prediction"]), "other")
            if row["condition"] == "identity":
                assert row["max_score_change"] == 0.0
                assert row["log_probs"] == baseline["receiver"]["log_probs"]


def test_sweep_resume_and_split(tmp_path, pair_data, tiny_backend):
    output = tmp_path / "run"
    run_id = sweep(pair_data, output, tiny_backend, MODEL_SPEC, LAYERS)
    paths = [output / "run.json", *(output / "groups").glob("*.json")]
    mtimes = {path: path.stat().st_mtime_ns for path in paths}
    assert sweep(pair_data, output, tiny_backend, MODEL_SPEC, LAYERS) == run_id
    assert {path: path.stat().st_mtime_ns for path in paths} == mtimes
    with pytest.raises(ValueError, match="Run configuration/source changed"):
        sweep(pair_data, output, tiny_backend, MODEL_SPEC, [0])

    test_output = tmp_path / "test-run"
    sweep(pair_data, test_output, tiny_backend, MODEL_SPEC, LAYERS, split="test")
    paths = list((test_output / "groups").glob("*.json"))
    assert [path.stem for path in paths] == ["g0002"]
    assert read_json(paths[0])["split"] == "test"

    atomic_json(paths[0], {"group_id": "x"})
    with pytest.raises(ValueError, match="Mismatched group file"):
        sweep(pair_data, test_output, tiny_backend, MODEL_SPEC, LAYERS, split="test")


def test_parse_list_and_cli_validation(tmp_path, pair_data, tiny_backend):
    assert parse_list("6, 18", int) == [6, 18]
    with pytest.raises(ValueError):
        parse_list("")
    with pytest.raises(ValueError, match="language-model block index"):
        sweep(pair_data, tmp_path / "run", tiny_backend, MODEL_SPEC, [3])
