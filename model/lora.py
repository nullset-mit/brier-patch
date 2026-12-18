"""The base Qwen model and the LoRA layers adapted by both trainers."""

from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForImageTextToText, AutoTokenizer

BASE = "Qwen/Qwen3.5-2B"
# Adapt attention and MLP projections in the language tower only.
TARGETS = (r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|"
           r"linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate|up|down)_proj)")
# The same without the linear-attention projections, for a server that cannot load
# LoRA weights there (GRPO's vLLM rollouts fall back to it).
TARGETS_NO_LINEAR_ATTENTION = (r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|"
                               r"mlp\.(gate|up|down)_proj)")


def load(base: str, device: str, start_from: Path | None = None, targets: str = TARGETS,
         rank: int = 32):
    """The base with a new LoRA adapter, or with start_from's adapter to train further."""
    tokenizer = AutoTokenizer.from_pretrained(base)
    # float32 on a CPU, where bfloat16 has no fast kernels (a step of the tests' tiny
    # model took 17 s in bfloat16 and 0.13 s in float32).
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    model = AutoModelForImageTextToText.from_pretrained(base, dtype=dtype).to(device)
    if start_from is not None:
        return PeftModel.from_pretrained(model, start_from, is_trainable=True), tokenizer
    config = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05, target_modules=targets,
                        task_type="CAUSAL_LM")
    return get_peft_model(model, config), tokenizer
