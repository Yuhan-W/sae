"""A real, tiny Qwen2-VL with a local tokenizer: no weights or network needed."""
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import Qwen2TokenizerFast, Qwen2VLConfig, Qwen2VLForConditionalGeneration
from transformers import Qwen2VLProcessor, Qwen2VLImageProcessor, Qwen2VLVideoProcessor
from experiments.visual_binding.model import Backend


@pytest.fixture(scope="session")
def tiny_backend():
    torch.set_num_threads(1)
    torch.manual_seed(7)
    specials = ["[UNK]", "[PAD]", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"]
    words = "user assistant What shape is on the left right color object Is circle square triangle pentagon hexagon star red blue green yellow purple orange or Answer with one word Name of Give position : . ? dark".split()
    vocab = {s: i for i, s in enumerate(dict.fromkeys(specials+words))}
    raw = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    raw.pre_tokenizer = Whitespace()
    tokenizer = Qwen2TokenizerFast(tokenizer_object=raw, unk_token="[UNK]", pad_token="[PAD]", eos_token="<|im_end|>", additional_special_tokens=specials[2:])
    tokenizer.padding_side = "left"
    template = "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{% for item in message['content'] %}{% if item['type'] == 'image' %}<|vision_start|><|image_pad|><|vision_end|>{% else %}{{ item['text'] }}{% endif %}{% endfor %}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
    processor = Qwen2VLProcessor(image_processor=Qwen2VLImageProcessor(min_pixels=56*56, max_pixels=56*56), tokenizer=tokenizer, video_processor=Qwen2VLVideoProcessor(), chat_template=template)
    config = Qwen2VLConfig(text_config={"vocab_size": len(vocab), "hidden_size": 32, "intermediate_size": 64,
        "num_hidden_layers": 3, "num_attention_heads": 4, "num_key_value_heads": 2,
        "rope_scaling": {"type": "mrope", "mrope_section": [1, 1, 2]}, "pad_token_id": vocab["[PAD]"]},
        vision_config={"depth": 2, "embed_dim": 32, "hidden_size": 32, "num_heads": 4,
                       "patch_size": 14, "temporal_patch_size": 2, "spatial_merge_size": 2, "mlp_ratio": 2},
        image_token_id=vocab["<|image_pad|>"], video_token_id=vocab["<|video_pad|>"],
        vision_start_token_id=vocab["<|vision_start|>"], vision_end_token_id=vocab["<|vision_end|>"])
    config._attn_implementation = "eager"
    model = Qwen2VLForConditionalGeneration(config)
    return Backend(model, processor, layers=[0, 1, 2], candidate_batch=2)
