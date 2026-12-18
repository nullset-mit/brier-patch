"""Merge a LoRA adapter into its base model and save the result for vLLM.

    python -m model.merge BASE ADAPTER OUT

BASE is a Hugging Face id or a local directory. The judge adapters were
trained on Qwen3.5-2B's full (image-text) model, so their module names start
with model.language_model; the processor and tokenizer are saved alongside.
"""

import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("adapter")
    parser.add_argument("out")
    args = parser.parse_args()
    model = AutoModelForImageTextToText.from_pretrained(args.base, dtype=torch.bfloat16, device_map="cuda")
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.save_pretrained(args.out)
    AutoProcessor.from_pretrained(args.base).save_pretrained(args.out)
    print(f"merged {args.adapter} into {args.base}: {args.out}")


if __name__ == "__main__":
    main()
