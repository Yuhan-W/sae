"""Qwen2-VL hooks, exact candidate-token scoring, and residual interchange."""
from __future__ import annotations
from contextlib import contextmanager
import json
from dataclasses import dataclass
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration, Qwen2VLImageProcessor, Qwen2_5_VLForConditionalGeneration
from .dataset import object_mask
from .common import digest


@dataclass
class Patch:
    layer: int
    values: torch.Tensor | None  # None writes back each exact forward's own prompt residual.


def last_positions(attention_mask):
    positions = torch.arange(attention_mask.shape[1], device=attention_mask.device)
    return positions.expand_as(attention_mask).masked_fill(~attention_mask.bool(), -1).max(dim=1).values


def select_layers(depth):
    return sorted(set([max(0, depth//4-1), max(0, depth//2-1), depth-1]))


def visual_geometry(grid, merge, size, objects, radius):
    """Coordinates match Qwen2-VL's block-major raw order and raster merged order."""
    t, h, w = map(int, grid)
    if t != 1 or h % merge or w % merge:
        raise ValueError("Only single images with a divisible spatial grid are supported.")
    raw = np.array([(y+dy, x+dx) for y in range(0, h, merge)
                    for x in range(0, w, merge) for dy in range(merge) for dx in range(merge)])
    merged = np.array([(y, x) for y in range(h//merge) for x in range(w//merge)])
    result = {"raw_yx": raw, "merged_yx": merged}
    for name, coords, height, width in (("raw", raw, h, w), ("merged", merged, h//merge, w//merge)):
        coverage = []
        for side, obj in enumerate(objects):
            mask = object_mask(obj["shape"], side, size, radius)
            small = np.asarray(mask.resize((width, height), Image.Resampling.BOX), dtype=np.float32)/255
            coverage.append(small[coords[:, 0], coords[:, 1]])
        result[f"{name}_coverage"] = np.stack(coverage)
        centers = np.array([[height/2-0.5, width*0.25-0.5], [height/2-0.5, width*0.75-0.5]])
        result[f"{name}_centers"] = np.array([np.argmin(((coords-c)**2).sum(1)) for c in centers])
    return result


class Backend:
    def __init__(self, model, processor, layers=None, candidate_batch=8):
        self.model, self.processor = model.eval(), processor
        self.device = next(model.parameters()).device
        self.layers = select_layers(len(model.model.language_model.layers)) if layers is None else sorted(set(layers))
        if not self.layers or min(self.layers) < 0 or max(self.layers) >= len(model.model.language_model.layers):
            raise ValueError("Invalid zero-based language-model block index.")
        if candidate_batch < 1:
            raise ValueError("candidate_batch must be positive.")
        self.candidate_batch = candidate_batch

    def processor_spec(self):
        return self.describe_processor(self.processor)

    @staticmethod
    def describe_processor(processor):
        tokenization = json.loads(processor.tokenizer.backend_tokenizer.to_str())
        # Fast tokenizers mutate transient padding/truncation settings during encoding.
        tokenization.pop("padding", None)
        tokenization.pop("truncation", None)
        return {"image_config": processor.image_processor.to_dict(),
                "chat_template": processor.chat_template,
                "padding_side": processor.tokenizer.padding_side,
                "tokenizer_sha256": digest(tokenization)}

    @staticmethod
    def load_processor(model_name, revision, size):
        if not revision:
            raise ValueError("Pass an immutable model revision (40-character commit SHA).")
        if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision.lower()):
            raise ValueError("revision must be a 40-character Hugging Face commit SHA.")
        # Transformers 4.57 forwards use_fast to both image processing and tokenization.
        processor = AutoProcessor.from_pretrained(model_name, revision=revision, use_fast=True)
        processor.image_processor = Qwen2VLImageProcessor.from_pretrained(
            model_name, revision=revision, min_pixels=size*size, max_pixels=size*size)
        processor.tokenizer.padding_side = "left"
        return processor

    @classmethod
    def load(cls, model_name, revision, device="cuda", dtype="bfloat16", layers=None, candidate_batch=8, size=448):
        processor = cls.load_processor(model_name, revision, size)
        model_cls = Qwen2_5_VLForConditionalGeneration if model_name.startswith("Qwen/Qwen2.5-VL-") else Qwen2VLForConditionalGeneration
        model = model_cls.from_pretrained(
            model_name, revision=revision, dtype=getattr(torch, dtype), attn_implementation="sdpa")
        model.to(device)
        return cls(model, processor, layers, candidate_batch)

    def prepare(self, image, questions):
        texts = []
        for question in questions:
            messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
            texts.append(self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
        inputs = self.processor(text=texts, images=[image]*len(texts), padding=True, return_tensors="pt")
        return {k: v.to(self.device) for k, v in inputs.items()}

    @contextmanager
    def hooks(self, inputs, capture=False, patch=None, patch_positions=None):
        saved, handles = {}, []
        positions = last_positions(inputs["attention_mask"]) if patch_positions is None else patch_positions
        batch_indices = torch.arange(len(positions), device=self.device)
        image_masks = inputs["input_ids"] == self.model.config.image_token_id

        def block_hook(index):
            def callback(module, args, output):
                state = output[0] if isinstance(output, tuple) else output
                if patch is not None and patch.layer == index:
                    values = (state[batch_indices, positions] if patch.values is None else
                              patch.values.to(device=state.device, dtype=state.dtype))
                    if values.shape != (state.shape[0], state.shape[-1]):
                        raise ValueError("Patch must provide one residual vector per batch row.")
                    state = state.clone()
                    state[batch_indices, positions] = values
                    output = (state, *output[1:]) if isinstance(output, tuple) else state
                if capture and index in self.layers:
                    saved[f"last_{index}"] = state[batch_indices, positions].detach().float().cpu().numpy()
                    visual = [row[mask] for row, mask in zip(state, image_masks)]
                    if len(set(len(v) for v in visual)) != 1:
                        raise ValueError("Capture requires equal visual-token counts within a batch.")
                    saved[f"visual_{index}"] = torch.stack(visual).detach().float().cpu().numpy()
                return output
            return callback

        try:
            hook_layers = set(self.layers if capture else []) | ({patch.layer} if patch is not None else set())
            for index in hook_layers:
                handles.append(self.model.model.language_model.layers[index].register_forward_hook(block_hook(index)))
            if capture:
                def pre_merge(module, args):
                    saved["vision_premerge"] = args[0].detach().float().cpu().numpy()
                def post_merge(module, args, output):
                    saved["vision_merged"] = output.detach().float().cpu().numpy()
                handles.append(self.model.model.visual.merger.register_forward_pre_hook(pre_merge))
                handles.append(self.model.model.visual.merger.register_forward_hook(post_merge))
            yield saved
        finally:
            for handle in handles:
                handle.remove()

    @torch.inference_mode()
    def forward(self, inputs, capture=False, patch=None, patch_positions=None, logit_start=None):
        # Qwen maintains rope_deltas on the model; each independent full-prefix call recomputes it.
        self.model.model.rope_deltas = None
        with self.hooks(inputs, capture, patch, patch_positions) as saved:
            if logit_start is None:
                logits = self.model(**inputs, use_cache=False, return_dict=True).logits
            else:
                # Same backbone and lm_head as Qwen2VLForConditionalGeneration.forward;
                # avoid allocating vocabulary logits for hundreds of image/prompt tokens.
                hidden = self.model.model(**inputs, use_cache=False, return_dict=True).last_hidden_state
                logits = self.model.lm_head(hidden[:, logit_start:])
        return logits, saved

    def candidate_ids(self, candidates):
        ids = [self.processor.tokenizer.encode(c, add_special_tokens=False) for c in candidates]
        if any(not seq for seq in ids) or len(set(tuple(seq) for seq in ids)) != len(ids):
            raise ValueError("Empty or duplicate candidate token sequence.")
        return ids

    def score(self, inputs, candidates, prefix_logits=None, patch=None, *, patch_position: int | None = None):
        """One prompt. Sum token log-probabilities; no EOS or length normalization.

        Multi-token candidates are teacher-forced in bounded batches.
        The intervention defaults to the final prompt token unless patch_position selects another prompt token.
        """
        if inputs["input_ids"].shape[0] != 1 or not inputs["attention_mask"].all():
            raise ValueError("score expects one unpadded prompt.")
        prefix_len = inputs["input_ids"].shape[1]
        if patch_position is not None and not 0 <= patch_position < prefix_len:
            raise ValueError("patch_position must be an index within the prompt.")
        sequences = self.candidate_ids(candidates)
        if prefix_logits is None:
            if patch_position is None:
                prefix_logits, _ = self.forward(inputs, patch=patch, logit_start=-1)
            else:
                positions = torch.tensor([patch_position], device=self.device)
                prefix_logits, _ = self.forward(inputs, patch=patch, patch_positions=positions, logit_start=-1)
        prefix_logp = prefix_logits[0, -1].float().log_softmax(-1)
        scores = [float(prefix_logp[seq[0]]) for seq in sequences]
        multi = [i for i, seq in enumerate(sequences) if len(seq) > 1]
        for start in range(0, len(multi), self.candidate_batch):
            chosen = multi[start:start+self.candidate_batch]
            rows = [torch.cat([inputs["input_ids"][0], torch.tensor(sequences[i][:-1], device=self.device)]) for i in chosen]
            width = max(len(row) for row in rows)
            batch_ids = torch.full((len(rows), width), self.processor.tokenizer.pad_token_id, device=self.device, dtype=torch.long)
            mask = torch.zeros_like(batch_ids)
            for j, row in enumerate(rows):
                batch_ids[j, :len(row)] = row
                mask[j, :len(row)] = 1
            batch = {"input_ids": batch_ids, "attention_mask": mask,
                     "pixel_values": inputs["pixel_values"].repeat(len(rows), 1),
                     "image_grid_thw": inputs["image_grid_thw"].repeat(len(rows), 1)}
            expanded_patch = None if patch is None else Patch(patch.layer, None if patch.values is None else
                                       patch.values.expand(len(rows), -1))
            position = prefix_len-1 if patch_position is None else patch_position
            positions = torch.full((len(rows),), position, device=self.device, dtype=torch.long)
            logits, _ = self.forward(batch, patch=expanded_patch, patch_positions=positions, logit_start=prefix_len-1)
            logp = logits.float().log_softmax(-1)
            for j, index in enumerate(chosen):
                seq = sequences[index]
                # Score every token from this same full-prefix pass (also verifies patch consistency).
                scores[index] = sum(float(logp[j, k, token]) for k, token in enumerate(seq))
        return {"candidates": candidates, "token_ids": sequences, "log_probs": scores,
                "mean_token_log_probs": [s/len(seq) for s, seq in zip(scores, sequences)],
                "prediction": candidates[int(np.argmax(scores))]}
