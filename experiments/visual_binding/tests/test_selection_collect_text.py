"""Verify question-token collection using the tiny Qwen2-VL backend."""

import numpy as np
from PIL import Image
import pytest
import torch

from experiments.visual_binding.dataset import SIDES, queries
from experiments.visual_binding.selection_collect_text import FIELDS, collect_text, question_span
from experiments.visual_binding.selection_pairs import generate_pairs


MODEL_SPEC = {"name": "tiny", "revision": "none", "dtype": "float32", "device": "cpu", "seed": 7}
LAYERS = [0, 2]


def test_question_span(tiny_backend):
    image = Image.new("RGB", (56, 56))
    inputs = tiny_backend.prepare(image, ["What shape is on the left? Answer with one word."])
    ids = inputs["input_ids"][0]
    vision_end_id = tiny_backend.model.config.vision_end_token_id
    start, end = question_span(ids, vision_end_id)
    assert start == ids.tolist().index(vision_end_id) + 1
    assert end == len(ids) - 1

    vision_end = ids[start - 1:start]
    for invalid in (ids[ids != vision_end_id], torch.cat((ids, vision_end))):
        with pytest.raises(ValueError, match="Expected exactly one vision-end token"):
            question_span(invalid, vision_end_id)
    with pytest.raises(ValueError, match="after the vision-end token"):
        question_span(vision_end, vision_end_id)


@pytest.fixture
def collection(tmp_path, tiny_backend):
    data, output = tmp_path / "d", tmp_path / "out"
    # The generator requires at least one test group. Collection selects the three dev groups.
    manifest = generate_pairs(data, 3, 1, seed=2, size=56)
    run_id = collect_text(data, output, tiny_backend, MODEL_SPEC, LAYERS, shard_size=2, split="dev")
    return data, output, manifest, run_id


def test_shard_metadata(collection, tiny_backend):
    _, output, _, _ = collection
    shards = sorted((output / "shards").iterdir())
    assert [shard.name for shard in shards] == ["s00000", "s00001"]
    tokenizer = tiny_backend.processor.tokenizer
    side_ids = np.array([tokenizer.convert_tokens_to_ids(word) for word in SIDES])
    dtypes = (np.int32, np.int8, np.int8, np.int8, np.int16, np.bool_, np.bool_, np.int32)
    for shard, groups in zip(shards, ([0, 1], [2])):
        assert (shard / "complete.json").is_file()
        for layer in LAYERS:
            with np.load(shard / f"layer_{layer}.npz", allow_pickle=False) as archive:
                h = archive["h"]
                assert h.dtype == np.float16
                assert h.shape == (len(h), 32)
                for field, dtype in zip(FIELDS, dtypes):
                    assert archive[field].shape == (len(h),)
                    assert archive[field].dtype == dtype
                group_index = archive["group_index"]
                np.testing.assert_array_equal(np.unique(group_index), groups)
                final, position = archive["is_final"], archive["is_position_word"]
                for group in groups:
                    group_rows = group_index == group
                    assert (final & group_rows).sum() == 8
                    assert (position & group_rows).sum() == 8
                np.testing.assert_array_equal(archive["offset_from_end"] == 0, final)
                np.testing.assert_array_equal(archive["token_id"][position],
                                              side_ids[archive["side"][position]])


def test_final_token_matches_backend_capture(collection, tiny_backend):
    data, output, manifest, _ = collection
    donor = manifest["groups"][0]["donor"]
    question = next(
        row["question"] for row in queries(donor["objects"], 0)
        if row["family"] == "position_shape" and row["target_side"] == 0
    )
    with Image.open(data / donor["image"]) as source:
        inputs = tiny_backend.prepare(source.convert("RGB"), [question])
    _, captured = tiny_backend.forward(inputs, capture=True)
    with np.load(output / "shards" / "s00000" / "layer_2.npz", allow_pickle=False) as archive:
        first_prompt_final = archive["is_final"].copy()
        for field in ("group_index", "image_role", "side", "template"):
            first_prompt_final &= archive[field] == 0
        np.testing.assert_allclose(archive["h"][first_prompt_final], captured["last_2"], atol=1e-2)


def test_collect_text_resume(collection, tiny_backend):
    data, output, _, run_id = collection
    mtimes = {path: path.stat().st_mtime_ns for path in (output / "shards").glob("s*/*")}
    assert collect_text(data, output, tiny_backend, MODEL_SPEC, LAYERS,
                        shard_size=2, split="dev") == run_id
    assert {path: path.stat().st_mtime_ns for path in mtimes} == mtimes
    with pytest.raises(ValueError, match="configuration/source changed"):
        collect_text(data, output, tiny_backend, MODEL_SPEC, LAYERS, shard_size=1, split="dev")
