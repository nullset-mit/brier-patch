"""Build a tiny random Qwen3.5 with the real tokenizer and chat template.

    python tests/make_tiny_model.py OUT
    JUDGE_TINY_MODEL=OUT python -m pytest tests
"""

import json
import shutil
import sys
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoModelForImageTextToText

QWEN_TEXT = dict(hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                 layer_types=["linear_attention", "linear_attention", "linear_attention",
                              "full_attention"],
                 head_dim=16, num_attention_heads=4, num_key_value_heads=2,
                 linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=4,
                 linear_num_value_heads=4, mtp_num_hidden_layers=0)
QWEN_VISION = dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64)


def main() -> int:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    source = Path(snapshot_download("Qwen/Qwen3.5-2B",
                                    allow_patterns=["*.json", "*.jinja", "*.txt", "*.model"]))
    config = json.loads((source / "config.json").read_text())
    config["text_config"].update(QWEN_TEXT)
    config["vision_config"].update(QWEN_VISION)
    (out / "config.json").write_text(json.dumps(config))
    torch.manual_seed(0)
    model = AutoModelForImageTextToText.from_config(AutoConfig.from_pretrained(out))
    model.save_pretrained(out)
    for file in source.iterdir():
        if file.name not in ("config.json", "model.safetensors.index.json"):
            shutil.copy(file, out)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
