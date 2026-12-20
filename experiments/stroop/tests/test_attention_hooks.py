"""Offline SDPA tests against randomly initialized Qwen and Idefics3 decoders."""

from types import SimpleNamespace

import pytest
import torch
from transformers import (
    Idefics3Config, Idefics3ForConditionalGeneration,
    Qwen2VLConfig, Qwen2VLForConditionalGeneration,
    Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration,
)

from experiments.stroop.attention_hooks import (
    Idefics3Backend, Intervention, attention_session, decoder, head_residual_write, score_stroop_candidates,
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


def tiny_backend(new=False, depth=2, heads=4):
    torch.manual_seed(190)
    config, model = ((Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration) if new else
                     (Qwen2VLConfig, Qwen2VLForConditionalGeneration))
    vision = dict(depth=1, num_heads=4, hidden_size=64, intermediate_size=96,
                  embed_dim=64, out_hidden_size=64, fullatt_block_indexes=[0])
    width = 64 if heads == 4 else 6 * heads
    section = [2, 3, 3] if heads == 4 else [1, 1, 1]
    cfg = config(vision_config=vision, image_token_id=3, video_token_id=4,
                 vision_start_token_id=5, vision_end_token_id=6, attn_implementation="sdpa",
                 text_config=dict(hidden_size=width, intermediate_size=96, num_hidden_layers=depth,
                                  num_attention_heads=heads, num_key_value_heads=2, vocab_size=80,
                                  rope_scaling={"rope_type": "default", "mrope_section": section}))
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


def tiny_idefics(depth=2, side=8, heads=4):
    torch.manual_seed(191)
    config = Idefics3Config(
        vision_config=dict(image_size=side, patch_size=2, num_hidden_layers=1, hidden_size=32,
                           intermediate_size=64, num_attention_heads=4),
        text_config=dict(hidden_size=64, intermediate_size=96, num_hidden_layers=depth,
                         num_attention_heads=heads, num_key_value_heads=2, vocab_size=96, pad_token_id=0),
        image_token_id=3, pad_token_id=0, attn_implementation="sdpa")
    return Idefics3Backend(Idefics3ForConditionalGeneration(config), SimpleNamespace(tokenizer=Tokenizer()))


@torch.inference_mode()
def test_idefics_native_sdpa_and_factors():
    backend = tiny_idefics(side=52)
    ids = torch.tensor([[1, 5] + [3] * 169 + [6, 10, 12]])
    x = dict(input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=torch.randn(1, 1, 3, 52, 52),
             pixel_attention_mask=torch.ones(1, 1, 52, 52, dtype=torch.bool))
    native = backend.model(**x, use_cache=False).logits
    final = backend.model(**x, use_cache=False, logits_to_keep=1).logits
    assert torch.equal(backend.forward(x, logit_start=-1)[0], final)
    with attention_session(backend, [0, 1], None, capture=True, capture_post=True) as trace:
        assert torch.equal(backend.forward(x)[0], native)
    t = trace[1]
    assert t["vis_weights"].shape == (1, 4, 169)
    close(t["native_head"], t["head_out"])
    attn = decoder(backend).layers[1].self_attn
    close(head_residual_write(attn, t["head_out"])[:, 1], head_residual_write(attn, t["head_out"][:, 1], 1))
    with attention_session(backend, [1], None, capture=True) as other:
        backend.forward(dict(x, pixel_values=-x["pixel_values"]))
    d = other[1]
    changes = []
    for mode, w, v in (("vis_v_fixed_w", t, d), ("vis_w_fixed_v", d, t)):
        with attention_session(backend, [1], None, capture=True,
                               interventions={1: Intervention(mode, d)}) as trial:
            backend.forward(x)
        close(trial[1]["vis_ov"], (w["vis_weights"].unsqueeze(2) @ v["v_vis"]).squeeze(2))
        close(trial[1]["text_ov"], t["text_ov"])
        changes.append(trial[1]["vis_ov"] - t["vis_ov"])
    cross = (d["vis_weights"] - t["vis_weights"]).unsqueeze(2) @ (d["v_vis"] - t["v_vis"])
    close(sum(changes) + cross.squeeze(2), d["vis_ov"] - t["vis_ov"])
    for mode in ("self", "vis_ov", "text_ov", "vis_v_fixed_w", "vis_w_fixed_v", "all_attn"):
        plan = {1: Intervention(mode, t, scope="post" if mode == "all_attn" else "last")}
        with attention_session(backend, [1], None, interventions=plan):
            assert torch.equal(backend.forward(x)[0], native)
        cm = attention_session(backend, [1], None, interventions=plan)
        score = score_stroop_candidates(backend, x, ["red", "blue"], hook_cm=cm)
        assert score == score_stroop_candidates(backend, x, ["red", "blue"])
        assert score["surface_log_probs"]["red"] == float(final[0, 0].log_softmax(-1)[20])


@pytest.mark.parametrize("factory", [tiny_backend, tiny_idefics])
@pytest.mark.parametrize("scope", ["last", "post"])
@torch.inference_mode()
def test_mlp_and_post_transplant(factory, scope):
    backend = factory()
    x, y = inputs(), inputs(14)
    y["input_ids"][y["input_ids"] == 6] = 13
    with attention_session(backend, [0], None, capture=True, capture_mlp=True) as rec:
        base = backend.forward(x)[0]
    with attention_session(backend, [0], None, capture=True, capture_mlp=True, capture_post=True) as don:
        backend.forward(y)
    assert torch.equal(don[0]["mlp_out"], don[0]["mlp_post"][:, -1])
    assert don[0]["post_valid"].sum(1).tolist() == [2, 3]
    for mode in ("mlp_replace", "mlp_zero"):
        def reference(module, args, output):
            output = output.clone()
            width = 3 if scope == "post" else 1
            output[1, -width:] = 0 if mode == "mlp_zero" else don[0]["mlp_post"][1, -width:]
            return output

        handle = decoder(backend).layers[0].mlp.register_forward_hook(reference)
        try:
            expected = backend.forward(x)[0]
        finally:
            handle.remove()
        with attention_session(backend, [0], None,
                               mlp_interventions={0: Intervention(mode, don[0], row=1, scope=scope)}):
            actual = backend.forward(x)[0]
        assert torch.equal(actual, expected) and not torch.equal(actual, base)
    with attention_session(backend, [0], None, interventions={0: Intervention("mlp_replace", rec[0], scope=scope)}):
        assert torch.equal(backend.forward(x)[0], base)
    with attention_session(backend, [0], None, capture=True, capture_post=True,
                           interventions={0: Intervention("all_attn", don[0], [1], scope="post")}) as edited:
        backend.forward(x)
    valid = don[0]["post_valid"]
    assert torch.equal(edited[0]["native_post"][:, :, 1][valid], don[0]["native_post"][:, :, 1][valid])


def test_idefics_processor_and_revision(monkeypatch):
    from PIL import Image
    from tokenizers import Tokenizer as FastTokenizer
    from tokenizers.models import WordLevel
    from transformers import AutoProcessor, Idefics3ImageProcessor, Idefics3Processor, PreTrainedTokenizerFast
    from experiments.stroop import attention_hooks as hooks

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=FastTokenizer(WordLevel({"<pad>": 0, "<unk>": 1, "red": 2, "<image>": 3},
                                                 unk_token="<unk>")),
        pad_token="<pad>", unk_token="<unk>")
    processor = Idefics3Processor(image_processor=Idefics3ImageProcessor(size={"longest_edge": 364}),
                                  tokenizer=tokenizer, chat_template="<image>{{ messages[0].content[1].text }}")
    model = tiny_idefics().model

    def load(name, **kwargs):
        assert name == hooks.IDEFICS3_MODEL and kwargs["revision"] == hooks.IDEFICS3_REVISION
        assert kwargs["attn_implementation"] == "sdpa"
        return model

    monkeypatch.setattr(AutoProcessor, "from_pretrained", lambda *args, **kwargs: processor)
    monkeypatch.setattr(Idefics3ForConditionalGeneration, "from_pretrained", load)
    b = hooks.load_stroop_backend(hooks.IDEFICS3_MODEL, "fddb4ff79181", "cpu", "float32")
    assert len(b.stroop_spec["revision"]) == 40 and not b.image_splitting
    for color in ("white", "brown"):
        x = b.encode(Image.new("RGB", (448, 448), color), "red")
        assert (x["input_ids"] == 3).sum() == 169
        assert x["attention_mask"].shape == x["input_ids"].shape
        assert x["pixel_values"].shape == (1, 1, 3, 364, 364)
        assert x["pixel_attention_mask"].shape == (1, 1, 364, 364)


@torch.inference_mode()
def test_split_idefics_bfloat16_paired_replay():
    from experiments.stroop import circuit

    backend = tiny_idefics()
    backend.model.bfloat16()
    backend.set_image_splitting(True)
    ids = torch.tensor([[1, 3, 3, 4, 3, 3, 6, 9]])
    x = dict(input_ids=ids, attention_mask=torch.ones_like(ids))
    record = circuit.capture_prompt(backend, x, [0, 1], (), replay=True)
    assert record["visual_indices"].tolist() == [1, 2, 4, 5]
    widths = []
    handle = backend.model.lm_head.register_forward_hook(lambda m, args, out: widths.append(len(out)))
    try:
        plans = {"self": circuit.plan_edit("self", layers=[0, 1])}
        for h in range(3):
            plans[h] = circuit.plan_edit("head_zero", heads=[[0, h]])
        scores, error = circuit.replay(backend, record, plans, batch_size=2, paired=True)
    finally:
        handle.remove()
    assert error == 0 and widths == [1, 4, 4]
    assert scores[0]["baseline"] == scores[2]["baseline"]
