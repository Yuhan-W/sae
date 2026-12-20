"""Offline SDPA tests against real, randomly initialized Qwen decoder blocks."""

from types import SimpleNamespace

import pytest
import torch
from transformers import (
    Qwen2VLConfig, Qwen2VLForConditionalGeneration,
    Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration,
)

from experiments.stroop.attention_hooks import (
    Intervention, attention_session, head_residual_write, score_stroop_candidates,
)
from experiments.stroop.behavior import surface_forms
from experiments.stroop.dataset import CANDIDATES, QUESTIONS
from experiments.visual_binding.model import Backend


class Tokenizer:
    pad_token_id = 0
    forms = [s for c in CANDIDATES["word"] for s in surface_forms(c)]

    def encode(self, text, add_special_tokens=False):
        if text == "garden":
            return [56, 57]
        return [20 + self.forms.index(text)]


def tiny_backend(new=False, depth=2):
    torch.manual_seed(190)
    config, model = ((Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration) if new else
                     (Qwen2VLConfig, Qwen2VLForConditionalGeneration))
    vision = dict(depth=1, num_heads=4, hidden_size=64, intermediate_size=96,
                  embed_dim=64, out_hidden_size=64, fullatt_block_indexes=[0])
    cfg = config(vision_config=vision, image_token_id=3, video_token_id=4,
                 vision_start_token_id=5, vision_end_token_id=6, attn_implementation="sdpa",
                 text_config=dict(hidden_size=64, intermediate_size=96, num_hidden_layers=depth,
                                  num_attention_heads=4, num_key_value_heads=2, vocab_size=80,
                                  rope_scaling={"rope_type": "default", "mrope_section": [2, 3, 3]}))
    backend = Backend(model(cfg), SimpleNamespace(tokenizer=Tokenizer()))

    def prepare(image, questions):
        question, = questions
        prompt = [q for prompts in QUESTIONS.values() for q in prompts].index(question)
        ids = torch.tensor([[5, 3, 3, 6, 7 + sum(image.getpixel((0, 0))) % 9, 10 + prompt]])
        return dict(input_ids=ids, attention_mask=torch.ones_like(ids))

    backend.prepare = prepare
    return backend


@pytest.fixture(params=[False, True], ids=["Qwen2", "Qwen2.5"])
def backend(request):
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield tiny_backend(request.param)
    finally:
        torch.set_num_threads(old)


def inputs(last=12):
    ids = torch.tensor([[0, 5, 3, 3, 6, last], [5, 3, 3, 6, 9, last]])
    return dict(input_ids=ids, attention_mask=ids.ne(0).long())


def run(backend, x, edits=()):
    seen = []
    attn = backend.model.model.language_model.layers[1].self_attn
    with attention_session(backend, [0, 1], None, capture=True, glyph_mask=[0, .1],
                           interventions={1: edits} if edits else None) as trace:
        handle = attn.o_proj.register_forward_pre_hook(lambda m, a: seen.append(a[0].clone()))
        try:
            logits = backend.forward(x)[0]
        finally:
            handle.remove()
    return logits, trace[1], seen[0]


def close(a, b):
    torch.testing.assert_close(a, b, rtol=0, atol=1e-5)


@torch.inference_mode()
def test_native_and_self(backend):
    x = inputs()
    base = backend.forward(x)[0]
    logits, t, native = run(backend, x)
    close(base, logits)
    close(run(backend, x, Intervention("self"))[0], base)
    assert t["q"].shape == t["q_raw"].shape == (2, 4, 1, 16)
    assert t["k_vis"].shape == t["v_vis"].shape == (2, 4, 2, 16)
    assert t["vis_weights"].shape == (2, 4, 2)
    assert t["vis_weights"].dtype == torch.float32
    assert torch.equal(t["vis_weights"].sum(-1), t["vis_mass"])
    assert (t["vis_mass"] > t["glyph_mass"]).all() and (t["glyph_mass"] > 0).all()
    z = t["head_out"]
    close(t["vis_ov"] + t["text_ov"], z)
    close(z.flatten(1), native[:, -1])
    attn = backend.model.model.language_model.layers[1].self_attn
    attn.o_proj.bias = torch.nn.Parameter(torch.randn(64))
    writes = head_residual_write(attn, z)
    close(writes[:, 2], head_residual_write(attn, z[:, 2], 2))
    close(writes.sum(1) + attn.o_proj.bias, attn.o_proj(native[:, -1]))
    # Remove the first row's left padding and specify the unpadded visual span.
    with attention_session(backend, [1], (1, 3), capture=True) as one:
        backend.forward({key: value[:1, 1:] for key, value in x.items()})
    for key in one[1]:
        close(one[1][key], t[key][:1])


@torch.inference_mode()
def test_slices_and_composition(backend):
    x = inputs()
    _, t, native = run(backend, x)
    _, donor, _ = run(backend, inputs(11))

    def edited(*plan):
        _, _, write = run(backend, x, plan)
        close(write[:, :-1], native[:, :-1])
        return write[:, -1].view(2, 4, 16)

    close(edited(Intervention("vis_ov", donor)), donor["vis_ov"] + t["text_ov"])
    close(edited(Intervention("text_ov", donor)), t["vis_ov"] + donor["text_ov"])
    both = edited(Intervention("vis_ov", donor), Intervention("text_ov", donor))
    close(both, edited(Intervention("all_attn", donor)))
    close(both, donor["head_out"])
    zero = edited(Intervention("head_zero"))
    assert zero.count_nonzero() == 0
    for part, key in (("vis_only", "vis_ov"), ("text_only", "text_ov"), ("total", "head_out")):
        for mode in ("head_replace", "head_zero"):
            expected = t["head_out"].clone()
            expected[:, 1] -= t[key][:, 1]
            if mode == "head_replace":
                expected[:, 1] += donor[key][:, 1]
            close(edited(Intervention(mode, donor, [1], part)), expected)
    # Independently patch after the output projection and compare downstream logits.
    attn = backend.model.model.language_model.layers[1].self_attn
    def swap(module, args, out):
        out[:, -1] = torch.nn.functional.linear(donor["head_out"].flatten(1), module.weight)
    handle = attn.o_proj.register_forward_hook(swap)
    try:
        expected = backend.forward(x)[0]
    finally:
        handle.remove()
    close(run(backend, x, Intervention("all_attn", donor))[0], expected)


@torch.inference_mode()
def test_scores_and_values(backend):
    x = inputs()
    _, t, _ = run(backend, x)
    _, d, _ = run(backend, inputs(15))
    # Changing the last prompt token alone leaves the visual prefix unchanged.
    d["v_vis"] = d["v_vis"] + .25
    d["k_vis"] = d["k_vis"] - .75
    # Recover the normalizer from native visual mass. Text scores and V stay live.
    def unnormalized(q, k):
        return ((q @ k.mT) / 4).exp().squeeze(2)

    weights = unnormalized(t["q"], t["k_vis"])
    normalizer = weights.sum(-1) / t["vis_mass"]
    for mode in ("q_vis", "v_vis", "k_vis"):
        edit = Intervention(mode, d, token_mask=[1, 0] if mode != "q_vis" else None)
        keys, values = t["k_vis"].clone(), t["v_vis"].clone()
        if mode == "k_vis":
            keys[:, :, 0] = d["k_vis"][:, :, 0]
        if mode == "v_vis":
            values[:, :, 0] = d["v_vis"][:, :, 0]
        new = unnormalized(d["q"] if mode == "q_vis" else t["q"], keys)
        expected = ((new[..., None] * values).sum(2) + normalizer[..., None] * t["text_ov"])
        expected /= (normalizer + (new - weights).sum(-1))[..., None]
        close(run(backend, x, edit)[2][:, -1], expected.flatten(1))
        if mode == "q_vis":
            close(run(backend, x, Intervention(mode, d, raw_query=True))[2][:, -1],
                  expected.flatten(1))


@torch.inference_mode()
def test_visual_bilinear_decomposition(backend):
    x = inputs()
    base, rec, native = run(backend, x)
    # Change context before the visual span as well as the final prompt token,
    # so layer 1 sees genuinely different visual values and attention weights.
    y = inputs(15)
    y["input_ids"][y["input_ids"] == 5] = 14
    _, don, _ = run(backend, y)
    heads = [1, 3]
    p, v = rec["vis_weights"][:, heads], rec["v_vis"][:, heads]
    pd, vd = don["vis_weights"][:, heads], don["v_vis"][:, heads]
    interaction = ((pd - p).unsqueeze(2) @ (vd - v)).squeeze(2)
    assert interaction.abs().max() > 1e-5
    changes = []
    for mode, expected in (("vis_v_fixed_w", p.unsqueeze(2) @ vd),
                           ("vis_w_fixed_v", pd.unsqueeze(2) @ v)):
        same, _, write = run(backend, x, Intervention(mode, rec, heads))
        assert torch.equal(write, native) and torch.equal(same, base)
        _, trace, write = run(backend, x, Intervention(mode, don, heads))
        assert torch.equal(write[:, :-1], native[:, :-1])
        assert torch.equal(trace["text_ov"], rec["text_ov"])
        actual = write[:, -1].reshape(2, 4, 16)
        assert torch.equal(actual[:, [0, 2]], rec["native_head"][:, [0, 2]])
        z = trace["vis_ov"][:, heads]
        close(z, expected.squeeze(2))
        close(actual[:, heads], z + rec["text_ov"][:, heads])
        changes.append(z - rec["vis_ov"][:, heads])
    residual = sum(changes) + interaction - (don["vis_ov"] - rec["vis_ov"])[:, heads]
    assert residual.abs().max() < 1e-5


@pytest.mark.parametrize("mode", ["k_vis", "v_vis"])
@torch.inference_mode()
def test_post_image_scope(backend, mode):
    x = inputs()
    base, own, native = run(backend, x)
    close(run(backend, x, Intervention("self"))[0], base)
    same, _, identical = run(backend, x, Intervention(mode, own, scope="post"))
    assert torch.equal(identical, native) and torch.equal(same, base)

    # Independent reference from native SDPA with a changed projection at one
    # visual token. The first row is left padded and the second is unpadded.
    attn = backend.model.model.language_model.layers[1].self_attn
    projection = attn.k_proj if mode == "k_vis" else attn.v_proj
    def perturb(_module, args, output):
        new = output.clone()
        new[[0, 1], [2, 1]] += torch.linspace(-2, 2, output.size(-1))
        return new

    handle = projection.register_forward_hook(perturb)
    try:
        _, donor, reference = run(backend, x)
    finally:
        handle.remove()
    _, _, swapped = run(backend, x, Intervention(mode, donor, scope="post"))
    masked = Intervention(mode, donor, scope="post", token_mask=[0, 1])
    assert torch.equal(run(backend, x, masked)[2], native)
    _, _, last = run(backend, x, Intervention(mode, donor))
    close(last[:, :-1], native[:, :-1])
    close(last[:, -1], swapped[:, -1])
    for row, start in enumerate((4, 3)):
        assert torch.equal(swapped[row, :start], native[row, :start])
        close(swapped[row, start:], reference[row, start:])
        assert ((swapped[row, start:] - native[row, start:]).abs().amax(-1) > 1e-5).all()

    # Earlier positions must not inherit another head's last-only edit, even
    # when the two conditions share a forward pass and a singleton donor.
    source = {mode: donor[mode][1:]}
    mixed = [Intervention(mode, source, heads=[2], row=1, scope="post", token_mask=[1, 0]),
             Intervention(mode, source, heads=[1], row=1)]
    _, _, actual = run(backend, x, mixed)
    expected = native.clone().view(2, 6, 4, 16)
    reference = reference.view_as(expected)
    expected[1, 3:, 2] = reference[1, 3:, 2]
    expected[1, -1, 1] = reference[1, -1, 1]
    close(actual, expected.flatten(2))


def test_scope_validation():
    with pytest.raises(ValueError, match="scope"):
        Intervention("v_vis", scope="all")
    with pytest.raises(ValueError, match="post"):
        Intervention("q_vis", scope="post")


@torch.inference_mode()
def test_case_scoring_and_teacher_forcing(backend):
    x = {k: v[1:] for k, v in inputs().items()}
    assert len(score_stroop_candidates(backend, inputs(), ["red", "blue"])) == 2
    edit = {0: Intervention("head_zero")}
    cm = attention_session(backend, [0], (1, 3), interventions=edit)
    scored = score_stroop_candidates(backend, x, ["red", "garden"], hook_cm=cm)
    def manual(m, args):
        a = args[0].clone()
        a[:, 5] = 0
        return (a,)
    handle = backend.model.model.language_model.layers[0].self_attn.o_proj.register_forward_pre_hook(manual)
    try:
        ids = torch.cat((x["input_ids"], torch.tensor([[56]])), 1)
        out = backend.forward(dict(input_ids=ids, attention_mask=torch.ones_like(ids)))[0]
    finally:
        handle.remove()
    lp = out[0].log_softmax(-1)
    assert scored["surface_log_probs"]["garden"] == pytest.approx(float(lp[5, 56] + lp[6, 57]))
    assert scored["log_probs"]["red"] == pytest.approx(float(lp[5, 20:22].logsumexp(0)))
