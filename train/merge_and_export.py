"""
Merges trained LoRA adapters back into the FP16 base model (W_0 + BA)
so it can be converted to GGUF for local Ollama inference.
"""

import argparse
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-Coder-3B-Instruct")
    parser.add_argument("--adapter_dir", required=True)
    parser.add_argument("--merged_dir", default="/content/merged_sql_model")
    args = parser.parse_args()

    out_dir = Path(args.merged_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading base model in FP16 (unquantized) for clean merging...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16,
        device_map="auto",
    )

    print(f"Merging LoRA adapter from {args.adapter_dir}...")
    model = PeftModel.from_pretrained(base_model, args.adapter_dir)
    merged_model = model.merge_and_unload()

    print(f"Saving merged FP16 model to {out_dir}...")
    merged_model.save_pretrained(out_dir, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)
    print("Merge complete!")


if __name__ == "__main__":
    main()