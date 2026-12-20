import numpy as np
import pytest
import torch
import json

import experiments.visual_binding.binding.collect_generic_text as collector
from experiments.visual_binding.binding.collect_generic_text import collect_generic


def test_collect_shapes_determinism_and_overwrite(tiny_backend, tmp_path):
    text = "What shape is on the left? Name of object Answer with one word. " * 16
    kwargs = dict(layers=[0, 2], chunk_tokens=8, skip_first=2, max_tokens=31, batch=2, seed=19)
    first = collect_generic(tiny_backend, [text], tmp_path / "first", **kwargs)
    second = collect_generic(tiny_backend, [text], tmp_path / "second", **kwargs)
    for layer in kwargs["layers"]:
        saved = np.load(tmp_path / "first" / f"layer_{layer}.npy")
        assert saved.shape[1] == 32
        assert saved.dtype == np.float16
        assert len(saved) <= kwargs["max_tokens"]
        np.testing.assert_array_equal(saved, second[layer])
        np.testing.assert_array_equal(saved, first[layer])
    with pytest.raises(FileExistsError):
        collect_generic(tiny_backend, [text], tmp_path / "first", **kwargs)


def test_collect_kept_row_count(tiny_backend, tmp_path):
    text = "What shape is on the left? Name of object Answer with one word. " * 16
    chunk_tokens, skip_first = 8, 2
    arrays = collect_generic(tiny_backend, [text], tmp_path, [1], chunk_tokens,
                             skip_first, 10_000, 2, 0)
    n_chunks = len(tiny_backend.processor.tokenizer.encode(text, add_special_tokens=False)) // chunk_tokens
    assert len(arrays[1]) == n_chunks * (chunk_tokens - skip_first)


def test_chunk_accounting_when_max_tokens_truncates_chunk(tiny_backend, tmp_path):
    text = "What shape is on the left? Name of object Answer with one word. " * 16
    chunk_tokens, skip_first = 8, 2
    partial_output = tmp_path / "partial"
    arrays = collect_generic(tiny_backend, [text], partial_output, [1], chunk_tokens,
                             skip_first, 15, 2, 0)
    manifest = json.loads((partial_output / "run.json").read_text(encoding="utf-8"))
    assert len(arrays[1]) == 15
    assert manifest["n_chunks_full"] == 2
    assert manifest["n_chunks_partial"] == 1
    assert manifest["n_chunks"] == 3
    assert manifest["n_tokens"] == 15

    full_output = tmp_path / "full"
    arrays = collect_generic(tiny_backend, [text], full_output, [1], chunk_tokens,
                             skip_first, 12, 2, 0)
    manifest = json.loads((full_output / "run.json").read_text(encoding="utf-8"))
    assert len(arrays[1]) == 12
    assert manifest["n_chunks_full"] == 2
    assert manifest["n_chunks_partial"] == 0
    assert manifest["n_chunks"] == 2
    assert manifest["n_tokens"] == 12


def test_gutenberg_header_footer_removed(tiny_backend, tmp_path):
    body = "What shape is on the left? Name of object Answer with one word. " * 3
    wrapped = "Header words ignored\n*** START OF THE PROJECT GUTENBERG EBOOK ***\n" + body
    wrapped += "\n*** END OF THE PROJECT GUTENBERG EBOOK ***\nFooter words ignored"
    plain = collect_generic(tiny_backend, [body], tmp_path / "plain", [0], 8, 0, 10_000, 2, 5)[0]
    stripped = collect_generic(tiny_backend, [wrapped], tmp_path / "stripped", [0], 8, 0, 10_000, 2, 5)[0]
    np.testing.assert_array_equal(plain, stripped)


def test_capture_matches_direct_block_hook(tiny_backend, tmp_path):
    text = "What shape is on the left? Name of object Answer with one word. " * 4
    layer, chunk_tokens, skip_first = 1, 8, 2
    values = collect_generic(tiny_backend, [text], tmp_path, [layer], chunk_tokens,
                             skip_first, 10_000, 1, 0)[layer]
    all_ids = tiny_backend.processor.tokenizer.encode(text, add_special_tokens=False)
    n_chunks = len(all_ids) // chunk_tokens
    first_index = np.random.default_rng(0).permutation(n_chunks)[0]
    ids = all_ids[first_index * chunk_tokens:(first_index + 1) * chunk_tokens]
    input_ids = torch.tensor([ids], device=tiny_backend.device)
    captured = {}
    def hook(module, inputs, output):
        captured["state"] = output[0].detach().float().cpu().numpy()

    handle = tiny_backend.model.model.language_model.layers[layer].register_forward_hook(hook)
    try:
        tiny_backend.model.model.rope_deltas = None
        with torch.inference_mode():
            tiny_backend.model.model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), use_cache=False)
    finally:
        handle.remove()
    np.testing.assert_allclose(values[:chunk_tokens - skip_first],
                               captured["state"][0, skip_first:].astype(np.float16), atol=1e-6)


def test_main_writes_json_safe_manifest(tiny_backend, tmp_path, monkeypatch):
    text_path = tmp_path / "input.txt"
    text_path.write_text("What shape is on the left? Name of object Answer with one word. " * 4,
                         encoding="utf-8")
    monkeypatch.setattr(collector, "backend_from_args", lambda args, size: tiny_backend)
    output = tmp_path / "cli_output"
    collector.main(["--text", str(text_path), "--output", str(output), "--layers", "1,2",
                    "--chunk-tokens", "8", "--skip-first", "2", "--revision", "tiny",
                    "--device", "cpu", "--dtype", "float32"])
    manifest = json.loads((output / "run.json").read_text(encoding="utf-8"))
    assert manifest["n_tokens"] > 0
    assert isinstance(manifest["args"]["output"], str)
