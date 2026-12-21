"""Attention decomposition and prompt-boundary edits for Qwen VL and Idefics3."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from importlib import import_module
import math
from typing import Mapping, Sequence

import torch
from transformers import Qwen2VLForConditionalGeneration, Qwen2_5_VLForConditionalGeneration

from experiments.stroop.behavior import merge_surface_scores, surface_forms, surface_mass
from experiments.visual_binding.model import Backend, last_positions

QWEN2_MODEL = "Qwen/Qwen2-VL-7B-Instruct"
QWEN2_REVISION = "eed13092ef92e448dd6875b2a00151bd3f7db0ac"
QWEN25_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
QWEN25_REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
IDEFICS3_MODEL = "HuggingFaceM4/Idefics3-8B-Llama3"
IDEFICS3_REVISION = "fddb4ff79181e55a994674777e06cd5456ce3dc3"

# Appended answer tokens must never move an edit off the end of the prompt.
_prompt_width = ContextVar("stroop_prompt_width", default=None)


def decoder(backend):
    backbone = backend.model.model
    return backbone.text_model if hasattr(backbone, "text_model") else backbone.language_model


def head_count(attn):
    return attn.num_heads if hasattr(attn, "num_heads") else attn.config.num_attention_heads


class Idefics3Backend:
    """Use the checkpoint's own chat template, vision connector and Llama output head."""

    candidate_ids = Backend.candidate_ids
    include_leading_space = True

    def __init__(self, model, processor, *, image_splitting=False):
        self.model, self.processor = model.eval(), processor
        self.device = next(model.parameters()).device
        self.processor.tokenizer.padding_side = "left"
        self.set_image_splitting(image_splitting)

    def set_image_splitting(self, enabled):
        self.image_splitting = bool(enabled)
        if hasattr(self.processor, "image_processor"):
            self.processor.image_processor.do_image_splitting = self.image_splitting
        if hasattr(self, "stroop_spec"):
            self.stroop_spec = dict(self.stroop_spec, image_splitting=self.image_splitting,
                                    processor=self.processor_spec())

    def processor_spec(self):
        return Backend.describe_processor(self.processor)

    def prepare(self, image, questions):
        inputs = Backend.prepare(self, image, questions)
        counts = (inputs["input_ids"] == self.model.config.image_token_id).sum(1)
        if not self.image_splitting and not (counts == self.processor.image_seq_len).all():
            raise ValueError("Expected one fixed-length Idefics3 visual sequence per prompt.")
        return inputs

    def encode(self, image, question):
        return self.prepare(image, [question])

    @torch.inference_mode()
    def forward(self, inputs, logit_start=None):
        # The backbone already applied text_model.norm to the entire sequence.
        hidden = self.model.model(**inputs, use_cache=False, return_dict=True).last_hidden_state
        return self.model.lm_head(hidden[:, logit_start:]), {}


def load_stroop_backend(model_name, revision, device="cuda", dtype="bfloat16", layers=None,
                        candidate_batch=8, size=448, *, image_splitting=False):
    if "Idefics3" in model_name:
        from transformers import AutoProcessor, Idefics3ForConditionalGeneration

        if revision == IDEFICS3_REVISION[:12]:
            revision = IDEFICS3_REVISION
        if not revision or len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
            raise ValueError("Pass a 40-character Idefics3 revision.")
        processor = AutoProcessor.from_pretrained(model_name, revision=revision, use_fast=True)
        if processor.image_seq_len != 169:
            raise ValueError("Expected 169 visual tokens per Idefics3 tile.")
        model = Idefics3ForConditionalGeneration.from_pretrained(
            model_name, revision=revision, dtype=getattr(torch, dtype), attn_implementation="sdpa")
        backend = Idefics3Backend(model.to(device), processor, image_splitting=image_splitting)
        backend.stroop_spec = dict(model=model_name, revision=revision, dtype=dtype,
                                   processor=backend.processor_spec(), attention="sdpa",
                                   image_splitting=image_splitting)
        return backend
    processor = Backend.load_processor(model_name, revision, size)
    cls = (Qwen2_5_VLForConditionalGeneration if "Qwen2.5-VL" in model_name
           else Qwen2VLForConditionalGeneration)
    model = cls.from_pretrained(model_name, revision=revision, dtype=getattr(torch, dtype),
                                attn_implementation="sdpa")
    backend = Backend(model.to(device), processor, layers, candidate_batch)
    backend.stroop_spec = dict(model=model_name, revision=revision, dtype=dtype,
                               processor=backend.processor_spec(), attention="sdpa")
    return backend


@dataclass(frozen=True)
class Intervention:
    """Donor is one layer's capture. A singleton donor broadcasts over receiver rows."""

    mode: str
    donor: Mapping[str, torch.Tensor] | None = None
    heads: Sequence[int] | None = None
    part: str = "total"
    token_mask: torch.Tensor | None = None
    raw_query: bool = False
    row: int | None = None  # Optional independent condition in a batched forward.
    scope: str = "last"
    reference_row: int | None = None  # Live in-batch baseline for a visual clamp.
    suffix_width: int | None = None  # Optional exact shared-suffix cap for scope='post'.

    def __post_init__(self):
        if self.scope not in ("last", "post"):
            raise ValueError("Attention scope must be 'last' or 'post'.")
        if self.scope == "post" and self.mode not in (
                "k_vis", "v_vis", "all_attn", "mlp_replace", "mlp_zero", "self"):
            raise ValueError(f"{self.mode} does not support post-image scope.")
        if self.suffix_width is not None:
            if self.scope != "post" or self.suffix_width < 1:
                raise ValueError("suffix_width requires scope='post' and positive width.")


def head_residual_write(attn_module, head_slice, head_idx=None):
    """Compute W_{O,h} z_h without bias. With no index, map (..., H, d_h) to (..., H, d)."""
    dim = attn_module.head_dim
    weight = attn_module.o_proj.weight
    if head_idx is not None:
        if not 0 <= head_idx < head_count(attn_module):
            raise IndexError(head_idx)
        block = weight[:, head_idx * dim:(head_idx + 1) * dim]
        return torch.nn.functional.linear(head_slice.float(), block.float())
    blocks = weight.reshape(weight.size(0), -1, dim)
    return torch.einsum("dhm,...hm->...hd", blocks.float(), head_slice.float())


def _visual_indices(span, ids, mask, image_id):
    """Absolute half-open (start, end), a slice, per-row bounds or inferred image positions."""
    batch, length = mask.shape
    if span is None:
        visible = (ids == image_id) & mask.bool()
        counts = visible.sum(1)
        if not counts[0] or not (counts == counts[0]).all():
            raise ValueError("Expected equal positive visual-token counts.")
        return visible.nonzero()[:, 1].reshape(batch, -1)
    if isinstance(span, slice):
        span = span.start, span.stop
    bounds = torch.as_tensor(span, device=mask.device).reshape(-1, 2).expand(batch, 2)
    sizes = bounds[:, 1] - bounds[:, 0]
    if (sizes <= 0).any() or (sizes != sizes[0]).any() or (bounds < 0).any() or (bounds > length).any():
        raise ValueError("Invalid visual spans.")
    idx = bounds[:, :1] + torch.arange(int(sizes[0]), device=mask.device)
    if not mask.gather(1, idx).all():
        raise ValueError("Visual span includes padding.")
    return idx


def _region(mask, like):
    return torch.as_tensor(mask, device=like.device).reshape(-1, 1, like.shape[2], 1) > 0


def _attention_parts(q, image_q, k, v, kv, vv, visual, pos, data, scale):
    """Evaluate the given query positions with live text and the requested image Q/K/V."""
    b, nh, count, _ = q.shape
    length = k.size(2)
    scores = (q.float() @ k.float().mT) * scale
    idx = visual[:, None, None, :].expand(b, nh, count, -1)
    scores.scatter_(-1, idx, (image_q.float() @ kv.float().mT) * scale)
    valid = torch.arange(length, device=q.device) <= pos[:, :, None]
    valid = valid & data["padding"][:, None, :].bool()
    scores.masked_fill_(~valid[:, None], -torch.inf)
    mask = data.get("attention_mask")
    if mask is not None and mask.ndim == 4:
        indices = pos[:, None, :, None].expand(-1, mask.size(1), -1, length)
        mask = mask.expand(b, -1, length, -1).gather(2, indices)
        if mask.dtype == torch.bool:
            scores.masked_fill_(~mask, -torch.inf)
        else:
            scores += mask
    p = scores.softmax(-1)
    weights = p.gather(-1, idx)
    vis = weights @ vv.float()
    text = p.scatter(-1, idx, 0.) @ v.float()
    return vis, text, weights, p


def _swap_visual(edit, target, r, h):
    original = target[r, h]
    source = edit.donor[edit.mode].expand_as(target)[r, h].to(original.dtype)
    if edit.token_mask is not None:
        mask = _region(edit.token_mask, target).expand(len(target), -1, -1, -1)
        source = torch.where(mask[r], source, original)
    # Avoid replacing native SDPA rounding when a donor or masked swap is identical.
    modified = (original != source).any(dim=(-2, -1))
    target[r, h] = source
    return modified


def _rotate(attn, impl, q, k, tables):
    if hasattr(impl, "apply_multimodal_rotary_pos_emb"):
        return impl.apply_multimodal_rotary_pos_emb(q, k, *tables, attn.rope_scaling["mrope_section"])
    return impl.apply_rotary_pos_emb(q, k, *tables)


def _post_tokens(tensor, prompt):
    """Right-align post-image tokens at the final prompt position, excluding padding."""
    positions = prompt["positions"]
    width = prompt["post_width"]
    indices = positions[:, None] + torch.arange(1 - width, 1, device=tensor.device)
    rows = torch.arange(len(tensor), device=tensor.device)[:, None]
    valid = (indices > prompt["visual"][:, -1:]) & prompt["padding"][rows, indices].bool()
    return tensor[rows, indices], indices, valid


def _write_post(tensor, prompt, edit, key):
    """Transplant the shared suffix. Longer receivers retain their unmatched prefix."""
    _, indices, valid = _post_tokens(tensor, prompt)
    rows = torch.arange(len(tensor), device=tensor.device)
    if edit.row is not None:
        rows = rows[edit.row:edit.row + 1]
    if edit.mode == "mlp_zero":
        source = 0
    else:
        donor = edit.donor[key].expand(len(tensor), *edit.donor[key].shape[1:])
        width = min(indices.size(1), donor.size(1))
        if edit.suffix_width is not None:
            width = min(width, edit.suffix_width)
        if not width:
            return
        indices = indices[:, -width:]
        valid = valid[:, -width:] & edit.donor["post_valid"].expand(len(tensor), -1)[:, -width:]
        source = donor[rows, -width:].to(tensor.dtype)
    r, t = rows[:, None], indices[rows]
    previous = tensor[r, t]
    if edit.heads is not None:
        patched = previous.clone()
        patched[:, :, list(edit.heads)] = source[:, :, list(edit.heads)]
        source = patched
    mask = valid[rows].view(*t.shape, *([1] * (tensor.ndim - 2)))
    tensor[r, t] = torch.where(mask, source, previous)


def _decompose(attn, data, native, prompt, edits, glyph, verify):
    """Apply Q/K/V edits before a single softmax, then compose the output edits."""
    impl = import_module(type(attn).__module__)
    tables = data["position_embeddings"]
    positions, visual = prompt["positions"], prompt["visual"]
    b, length, _ = native.shape
    dim, nh = attn.head_dim, head_count(attn)
    rows = torch.arange(b, device=native.device)
    ref = native[rows, positions].reshape(b, nh, dim)
    q0, k0, v = (data[name].view(b, length, -1, dim).transpose(1, 2) for name in "qkv")
    queries, k = _rotate(attn, impl, q0, k0, tables)
    k0_rep, k, v = (impl.repeat_kv(x, attn.num_key_value_groups) for x in (k0, k, v))
    q, q0 = (x[rows, :, positions].unsqueeze(2) for x in (queries, q0))
    vi = visual[:, None, :, None].expand(-1, nh, -1, dim)
    kv_raw, kv, vv = (x.gather(2, vi) for x in (k0_rep, k, v))
    image_q = q.clone()
    changed = torch.zeros((b, nh), device=native.device, dtype=torch.bool)
    # Earlier queries get only post-scope edits. The final query composes both scopes.
    post = any(edit.scope == "post" and edit.mode in ("k_vis", "v_vis") for edit in edits)
    if post:
        post_k, post_v = kv.clone(), vv.clone()
        post_heads = torch.zeros_like(changed)
    selected = []
    for edit in edits:
        if edit.mode == "self":
            continue
        r = slice(None) if edit.row is None else slice(edit.row, edit.row + 1)
        h = slice(None) if edit.heads is None else list(edit.heads)
        if edit.row is not None and not 0 <= edit.row < b:
            raise IndexError("Invalid condition row")
        if edit.heads is not None and (not h or min(h) < 0 or max(h) >= nh):
            raise IndexError("Invalid head selection")
        if edit.mode in ("k_vis", "v_vis"):
            modified = _swap_visual(edit, kv if edit.mode == "k_vis" else vv, r, h)
            if edit.scope == "post":
                modified &= positions[r, None] > visual[r, -1:]
                post_heads[r, h] |= _swap_visual(edit, post_k if edit.mode == "k_vis" else post_v, r, h)
            changed[r, h] |= modified
            continue
        if edit.mode == "q_vis":
            changed[r, h] = True
            if edit.raw_query or "q" not in edit.donor:
                raw = edit.donor["q_raw"].expand(b, -1, -1, -1)
                final_tables = tuple(x.expand(*x.shape[:-3], b, -1, -1)[..., rows, positions, :]
                                     .unsqueeze(-2) for x in tables)
                source, _ = _rotate(attn, impl, raw, raw, final_tables)
            else:
                source = edit.donor["q"]
            image_q[r, h] = source.expand_as(q)[r, h]
        else:
            selected.append((edit, r, h))

    vis, text, weights, p = _attention_parts(q, image_q, k, v, kv, vv, visual,
                                              positions[:, None], data, attn.scaling)
    if verify:
        tol = (1e-5, 1e-6) if ref.dtype == torch.float32 else (.025, .06)
        torch.testing.assert_close((p @ v.float()).squeeze(2).to(ref.dtype), ref,
                                   rtol=tol[0], atol=tol[1])
    vis, text = vis.squeeze(2), text.squeeze(2)
    total = vis + text
    for edit, r, h in selected:
        if edit.mode in ("vis_v_fixed_w", "vis_w_fixed_v"):
            # Replace only one factor of the visual write. Neither the receiver
            # softmax nor its text contribution is renormalized by this edit.
            w, values = weights[r, h], vv[r, h]
            if edit.mode == "vis_v_fixed_w":
                source = edit.donor["v_vis"].expand_as(vv)[r, h]
                changed[r, h] |= (source != values).any(dim=(-2, -1))
                values = source
            else:
                source = edit.donor["vis_weights"].expand(b, nh, -1)[r, h]
                changed[r, h] |= (source != w.squeeze(2)).any(dim=-1)
                w = source.unsqueeze(2)
            vis[r, h] = (w @ values.float()).squeeze(2)
            total[r, h] = vis[r, h] + text[r, h]
            continue
        parts = {"all_attn": "total", "vis_ov": "vis_only", "text_ov": "text_only"}
        if edit.mode in ("head_zero", "head_replace"):
            part = edit.part
        elif edit.mode in parts:
            part = parts[edit.mode]
        else:
            raise ValueError(f"Unknown attention edit {edit.mode}")
        if part not in ("vis_only", "text_only", "total"):
            raise ValueError(f"Unknown attention part {part}")
        if part == "total" and edit.mode != "head_zero":
            # Use the actual donor SDPA output, including native rounding.
            changed[r, h] = True
            source = edit.donor.get("native_head", edit.donor["head_out"])
            total[r, h] = source.float().expand_as(total)[r, h]
            vis[r, h] = edit.donor["vis_ov"].expand_as(vis)[r, h]
            text[r, h] = edit.donor["text_ov"].expand_as(text)[r, h]
        else:
            for name, target, slice_name in (("vis_ov", vis, "vis_only"), ("text_ov", text, "text_only")):
                if part in ("total", slice_name):
                    if edit.mode == "head_zero":
                        source = 0
                    elif edit.reference_row is not None and b > 1:
                        source = target[edit.reference_row:edit.reference_row + 1, h]
                    else:
                        source = edit.donor[name].expand_as(target)[r, h]
                    changed[r, h] |= (target[r, h] != source).any(-1)
                    target[r, h] = source
            total[r, h] = vis[r, h] + text[r, h]
    # Unselected heads (including every self write) retain native SDPA rounding.
    updated = torch.where(changed[..., None], total.to(ref.dtype), ref)
    # Guard against post all_attn silently overwriting a live clamp on the same layer/head/row.
    clamp_edits = [e for e in edits if e.reference_row is not None]
    if clamp_edits:
        for post_edit in edits:
            if post_edit.mode == "all_attn" and post_edit.scope == "post":
                p_heads = set(range(nh)) if post_edit.heads is None else set(post_edit.heads)
                for ce in clamp_edits:
                    c_heads = set(range(nh)) if ce.heads is None else set(ce.heads)
                    row_overlap = post_edit.row is None or ce.row is None or post_edit.row == ce.row
                    if row_overlap and (p_heads & c_heads):
                        raise ValueError("Overlapping post all_attn and live clamp on the same layer/head.")
    result = dict(q=q, q_raw=q0, k_vis_raw=kv_raw, k_vis=kv, v_vis=vv, vis_ov=vis, text_ov=text,
                  head_out=vis + text, native_head=updated.float(),
                  vis_weights=weights.squeeze(2), vis_mass=weights.sum(-1).squeeze(2))
    if glyph is not None:
        result["glyph_mass"] = (weights * _region(glyph, vv).mT).sum(-1).squeeze(2)
    output = native.clone() if edits else native
    if edits:
        output[rows, positions] = updated.flatten(1)
    if post:
        # Restrict the extra attention matrix to the short post-image interval.
        # Rows can have different image ends and final prompt positions.
        start, stop = prompt["post_range"]
        if start < stop:
            indices = torch.arange(start, stop, device=native.device)
            active = (indices > visual[:, -1:]) & (indices < positions[:, None])
            active &= data["padding"][:, start:stop].bool()
            earlier = queries[:, :, start:stop]
            image_part, text_part, _, _ = _attention_parts(
                earlier, earlier, k, v, post_k, post_v, visual, indices.expand(b, -1), data, attn.scaling)
            target = output[:, start:stop].view(b, stop - start, nh, dim)
            write = active[:, :, None] & post_heads[:, None, :]
            edited = (image_part + text_part).transpose(1, 2).to(native.dtype)
            target.copy_(torch.where(write[..., None], edited, target))
    for edit in edits:
        if edit.mode == "all_attn" and edit.scope == "post":
            _write_post(output.view(b, length, nh, dim), prompt, edit, "native_post")
    if prompt["capture_post"]:
        tokens, _, valid = _post_tokens(output.view(b, length, nh, dim), prompt)
        result.update(native_post=tokens, post_valid=valid)
    return result, output if edits else None


@contextmanager
def attention_session(backend, layers, visual_span, *, capture=False, interventions=None,
                      glyph_mask=None, verify_native=True, capture_post=False,
                      capture_mlp=False, mlp_interventions=None, visual_indices=None,
                      capture_fields=None):
    """Yield layer-indexed captures. Spans use padded indices, or None infers from image IDs.

    A layer accepts one Intervention or a sequence. Q/K/V changes compose first,
    then output edits in list order. Captures stay at the final prompt token.
    Post-scope swaps also edit earlier queries after the image. Teacher-forced
    answer tokens never extend the edit interval in score_stroop_candidates.

    Set capture_post for native_post (batch, tokens, heads, head_dim).
    Set capture_mlp for mlp_out (batch, width) and mlp_post (batch, tokens, width).
    post_valid masks both right-aligned captures. Explicit indices support tiled images.
    """
    blocks = decoder(backend).layers
    layers = tuple(layers)
    plan, mlps = {}, {}
    for mapping in (interventions, mlp_interventions):
        for layer, edits in (mapping or {}).items():
            for edit in (edits,) if isinstance(edits, Intervention) else edits:
                is_mlp = mapping is mlp_interventions or edit.mode.startswith("mlp_")
                if is_mlp and (edit.mode not in ("self", "mlp_zero", "mlp_replace") or edit.heads is not None):
                    raise ValueError("MLP edits apply to whole blocks.")
                (mlps if is_mlp else plan).setdefault(layer, []).append(edit)
    has_post = capture_post or capture_mlp or bool(mlps) or any(
        edit.scope == "post" for edits in plan.values() for edit in edits)
    if ((set(plan) | set(mlps)) - set(layers) or len(set(layers)) != len(layers)
            or any(i < 0 or i >= len(blocks) for i in layers)):
        raise ValueError("Check layer indices and intervention keys.")
    traces, handles, prompt = {}, [], {}

    def begin(_module, args, kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        mask = kwargs.get("attention_mask")
        if mask is None:
            x = ids if ids is not None else kwargs["inputs_embeds"]
            mask = torch.ones(x.shape[:2], device=x.device, dtype=torch.long)
        width = _prompt_width.get()
        visual = (_visual_indices(visual_span, ids[:, :width] if ids is not None else None,
                                  mask[:, :width], backend.model.config.image_token_id)
                  if visual_indices is None else visual_indices.reshape(1, -1).expand(len(mask), -1))
        prompt.update(padding=mask, positions=last_positions(mask[:, :width]),
                      visual=visual, capture_post=capture_post,
                      suffix=width is not None and mask.size(1) > width)
        if has_post:
            prompt["post_range"] = (int(prompt["visual"][:, -1].min()) + 1, int(prompt["positions"].max()))
            prompt["post_width"] = max(0, int((prompt["positions"] - visual[:, -1]).max()))

    def bind(layer):
        attn = blocks[layer].self_attn
        data = {}
        edits = plan.get(layer, ())

        def before(_module, args, kwargs):
            data.update(position_embeddings=kwargs["position_embeddings"],
                        attention_mask=kwargs.get("attention_mask"))

        def save(name):
            def hook(_module, args, output):
                data[name] = output
            return hook

        def write(_module, args):
            native = args[0]
            # Direct block replay of a single unpadded prompt across conditions.
            if not prompt:
                mask = native.new_ones(native.shape[:2], dtype=torch.long)
                begin(None, (), {"attention_mask": mask})
            data["padding"] = prompt["padding"]
            trace, output = _decompose(attn, data, native, prompt, edits, glyph_mask, verify_native and not plan)
            data.clear()
            if capture and not prompt["suffix"]:
                traces[layer] = {k: v.detach() for k, v in trace.items()
                                 if capture_fields is None or k in capture_fields}
            if output is not None:
                return (output, *args[1:])

        def write_mlp(_module, args, output):
            items = mlps.get(layer, ())
            values = output.clone() if items else output
            rows = torch.arange(len(values), device=values.device)
            positions = prompt["positions"]
            for edit in items:
                if edit.mode == "self":
                    continue
                if edit.row is not None and not 0 <= edit.row < len(values):
                    raise IndexError("Invalid MLP condition row")
                if edit.scope == "post":
                    _write_post(values, prompt, edit, "mlp_post")
                else:
                    r = rows if edit.row is None else rows[edit.row:edit.row + 1]
                    values[r, positions[r]] = (0 if edit.mode == "mlp_zero" else
                                               edit.donor["mlp_out"].expand(len(values), -1)[r])
            if capture and not prompt["suffix"]:
                tokens, _, valid = _post_tokens(values, prompt)
                traces[layer].update(mlp_out=values[rows, positions].detach(),
                                     mlp_post=tokens.detach(), post_valid=valid)
            return values

        if capture_mlp or layer in mlps:
            handles.append(blocks[layer].mlp.register_forward_hook(write_mlp))
        handles.append(attn.register_forward_pre_hook(before, with_kwargs=True))
        for name in "qkv":
            handles.append(getattr(attn, f"{name}_proj").register_forward_hook(save(name)))
        handles.append(attn.o_proj.register_forward_pre_hook(write))

    try:
        handles.append(backend.model.model.register_forward_pre_hook(begin, with_kwargs=True))
        for layer in layers:
            bind(layer)
        yield traces
    finally:
        for handle in handles:
            handle.remove()


def backend_surface_forms(backend, candidate):
    return surface_forms(candidate, leading_space=getattr(backend, "include_leading_space", False))


def surface_sequences(backend, candidates):
    """Preserve aliases for audit. Backend.candidate_ids normally requires unique encodings."""
    forms = [s for c in candidates for s in backend_surface_forms(backend, c)]
    try:
        return forms, backend.candidate_ids(forms)
    except (ValueError, KeyError):
        sequences = []
        for form in forms:
            try:
                seq, = backend.candidate_ids([form])
            except (ValueError, KeyError):
                # Small closed-vocabulary tokenizers may only accept bare words.
                if not form.startswith(" "):
                    raise
                seq, = backend.candidate_ids([form.lstrip()])
            sequences.append(seq)
        return forms, sequences


def merge_logits(candidates, surfaces, scores, *, seqs=None, top1=None, backend=None):
    """Combine surface probabilities and retain the unrestricted next-token choice."""
    forms, merged = merge_surface_scores(candidates, surfaces, scores, seqs=seqs)
    keys = surfaces if seqs is None else seqs
    result = dict(log_probs=merged, surface_log_probs=forms, prediction=max(merged, key=merged.get),
                  candidate_mass=surface_mass(scores, keys))
    if any(s.startswith(" ") for s in surfaces):
        bare = [i for i, s in enumerate(surfaces) if not s.startswith(" ")]
        result["bare_candidate_mass"] = surface_mass([scores[i] for i in bare], [keys[i] for i in bare])
    if top1 is not None:
        index, logp = top1
        tokenizer = getattr(getattr(backend, "processor", None), "tokenizer", None)
        decode = getattr(tokenizer, "decode", None)
        result.update(top1_vocab_id=index, top1_vocab_prob=math.exp(logp),
                      top1_vocab_token=decode([index]) if decode else None)
    return result


def merge_batch(backend, candidates, surfaces, seqs, first, scores=None):
    """Reduce on device before transferring a batch of first-token log probabilities."""
    if scores is None:
        scores = first[:, [seq[0] for seq in seqs]]
    logp, indices = first.max(-1)
    return [merge_logits(candidates, surfaces, row, seqs=seqs, top1=(idx, lp), backend=backend)
            for row, idx, lp in zip(scores.tolist(), indices.tolist(), logp.tolist(), strict=True)]


@torch.inference_mode()
def score_stroop_candidates(backend, inputs, candidates, *, hook_cm=None, return_first_mass=False):
    """Sum answer-token log probabilities without EOS. Return one dict or a list for B > 1."""
    surfaces, seqs = surface_sequences(backend, candidates)
    ids = inputs["input_ids"]
    width = ids.size(1)
    mask = inputs.get("attention_mask", torch.ones_like(ids))
    pos = last_positions(mask)
    rows = torch.arange(len(ids), device=ids.device)
    start = int(pos.min())
    token = _prompt_width.set(width)
    try:
        with hook_cm if hook_cm is not None else nullcontext():
            logits, _ = backend.forward(inputs, logit_start=start)
            first = logits[rows, pos - start].float().log_softmax(-1)
            scores = first[:, [seq[0] for seq in seqs]].double()
            for index, seq in enumerate(seqs):
                if len(seq) == 1:
                    continue
                if not mask[:, -1].all():
                    raise ValueError("Teacher forcing requires unpadded or left-padded prompts.")
                tail = ids.new_tensor(seq[:-1]).expand(len(ids), -1)
                batch = dict(inputs, input_ids=torch.cat((ids, tail), 1),
                             attention_mask=torch.cat((mask, torch.ones_like(tail)), 1))
                forced, _ = backend.forward(batch, logit_start=width - 1)
                logp = forced.float().log_softmax(-1)
                scores[:, index] = logp[:, torch.arange(len(seq)), seq].double().sum(1)
    finally:
        _prompt_width.reset(token)
    result = merge_batch(backend, candidates, surfaces, seqs, first, scores)
    if return_first_mass:
        first_ids = sorted({seq[0] for seq in seqs})
        masses = first[:, first_ids].double().exp().sum(-1).clamp(max=1).tolist()
        for score, mass in zip(result, masses, strict=True):
            score["first_token_candidate_mass"] = mass
    return result[0] if len(result) == 1 else result


@torch.inference_mode()
def greedy_generate_stroop(backend, inputs, *, max_new_tokens=6, hook_cm=None):
    """Greedy full-prefix decoding of one prompt, with edits fixed at its original boundary."""
    ids = inputs["input_ids"]
    if len(ids) != 1 or max_new_tokens < 1:
        raise ValueError("Expected one prompt and a positive generation length.")
    tokenizer = backend.processor.tokenizer
    stops = set()
    for source in (tokenizer, backend.model.generation_config, backend.model.config):
        eos = getattr(source, "eos_token_id", None)
        if eos is not None:
            stops.update(eos if isinstance(eos, (list, tuple)) else [eos])
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        end = tokenizer.convert_tokens_to_ids("<end_of_utterance>")
        if end is not None and end != getattr(tokenizer, "unk_token_id", None):
            stops.add(end)
    width = ids.size(1)
    token = _prompt_width.set(width)
    try:
        with hook_cm if hook_cm is not None else nullcontext():
            generated = backend.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1, use_cache=False,
                eos_token_id=sorted(stops) or None, return_dict_in_generate=False)
    finally:
        _prompt_width.reset(token)
    answer = generated[0, width:].tolist()
    content = answer[:-1] if answer and answer[-1] in stops else answer
    decode = getattr(tokenizer, "decode", None)
    return dict(generated_ids=answer, generated_text=decode(content) if decode else "")
