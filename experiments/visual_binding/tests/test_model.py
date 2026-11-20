import numpy as np
import pytest
import torch
from PIL import Image
from experiments.visual_binding.model import Patch, last_positions


def test_real_model_capture_padding_and_identity(tiny_backend):
    backend = tiny_backend
    image = Image.new("RGB", (56, 56), "red")
    questions = ["What shape is on the left?", "What color is the object on the right? Answer with one word."]
    inputs = backend.prepare(image, questions)
    logits, states = backend.forward(inputs, capture=True)
    assert states["vision_premerge"].shape == (32, 32)
    assert states["vision_merged"].shape == (8, 32)
    for layer in backend.layers:
        assert states[f"last_{layer}"].shape == (2, 32)
        assert states[f"visual_{layer}"].shape == (2, 4, 32)
        np.testing.assert_allclose(states[f"visual_{layer}"][0], states[f"visual_{layer}"][1], atol=1e-6, rtol=1e-4)
        changed, captured = backend.forward(inputs, capture=True, patch=Patch(layer, torch.from_numpy(states[f"last_{layer}"])))
        torch.testing.assert_close(changed, logits, atol=1e-6, rtol=1e-5)
    for i, question in enumerate(questions):
        single = backend.prepare(image, [question])
        single_logits, single_states = backend.forward(single, capture=True)
        torch.testing.assert_close(single_logits[0, -1], logits[i, -1], atol=1e-5, rtol=1e-4)
        for layer in backend.layers:
            np.testing.assert_allclose(single_states[f"last_{layer}"][0], states[f"last_{layer}"][i], atol=1e-6, rtol=1e-4)
    assert last_positions(torch.tensor([[0,1,1], [1,1,0]])).tolist() == [2,1]


def test_multitoken_scoring_and_patch_position(tiny_backend):
    backend = tiny_backend
    inputs = backend.prepare(Image.new("RGB", (56, 56), "blue"), ["What shape is on the left?"])
    _, states = backend.forward(inputs, capture=True)
    # Non-identity vector makes patching the wrong final token detectable.
    patch = Patch(1, torch.from_numpy(states["last_1"]).flip(-1)*2)
    candidates = ["circle", "dark blue", "red square star"]
    scored = backend.score(inputs, candidates, patch=patch)
    length = inputs["input_ids"].shape[1]
    for candidate, actual in zip(candidates, scored["log_probs"]):
        seq = backend.processor.tokenizer.encode(candidate, add_special_tokens=False)
        combined = dict(inputs)
        combined["input_ids"] = torch.cat([inputs["input_ids"], torch.tensor([seq[:-1]])], dim=1).long()
        combined["attention_mask"] = torch.ones_like(combined["input_ids"])
        logits, _ = backend.forward(combined, patch=patch, patch_positions=torch.tensor([length-1]))
        logp = logits.float().log_softmax(-1)
        expected = sum(float(logp[0, length-1+k, token]) for k, token in enumerate(seq))
        assert actual == pytest.approx(expected, abs=2e-6)
    unpatched = backend.score(inputs, candidates)
    assert backend.score(inputs, candidates, patch=Patch(1, None)) == unpatched
    assert not np.allclose(scored["log_probs"], unpatched["log_probs"])


def test_hooks_cleaned_up_on_failure(tiny_backend):
    backend = tiny_backend
    inputs = backend.prepare(Image.new("RGB", (56,56)), ["left"])
    with pytest.raises(ValueError, match="one residual"):
        backend.forward(inputs, capture=True, patch=Patch(0, torch.zeros(2, 32)))
    for block in backend.model.model.language_model.layers:
        assert not block._forward_hooks
    assert not backend.model.model.visual.merger._forward_hooks
    assert not backend.model.model.visual.merger._forward_pre_hooks


def test_selective_lm_head_equals_full_logits(tiny_backend):
    backend = tiny_backend
    inputs = backend.prepare(Image.new("RGB", (56,56), "green"), ["left", "What shape is on the right?"])
    full, states = backend.forward(inputs, capture=True)
    last, selected_states = backend.forward(inputs, capture=True, logit_start=-1)
    torch.testing.assert_close(last, full[:, -1:], atol=1e-7, rtol=1e-5)
    for layer in backend.layers:
        np.testing.assert_array_equal(states[f"last_{layer}"], selected_states[f"last_{layer}"])
