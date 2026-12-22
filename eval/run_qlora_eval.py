"""
Evaluates the QLoRA fine-tuned adapter on the held-out test set
and saves metrics + sample errors for failure analysis.
"""

import argparse
import json
import time
from pathlib import Path

import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from evaluate import clean_sql, evaluate_predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-Coder-3B-Instruct")
    parser.add_argument("--adapter_dir", required=True)
    parser.add_argument("--test_file", default="data/test.jsonl")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--out_file", default="eval/qlora_results.json")
    args = parser.parse_args()

    print(f"Loading 4-bit base model + LoRA adapter from: {args.adapter_dir}")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base_model, args.adapter_dir)
    model.eval()

    rows = [
        json.loads(line)
        for line in Path(args.test_file).read_text(encoding="utf-8").splitlines()
    ][: args.limit]

    predictions = []
    latencies = []

    for row in tqdm(rows, desc="Evaluating QLoRA"):
        messages = [
            {"role": "system", "content": row["system"]},
            {"role": "user", "content": row["user"]},
        ]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=150,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        latencies.append((time.perf_counter() - t0) * 1000)

        new_tokens = outputs[0][inputs["input_ids"].shape[1] :]
        pred_text = tokenizer.decode(new_tokens, skip_special_tokens=True)

        predictions.append(
            {
                "context": row["context"],
                "question": row["question"],
                "ground_truth": row["assistant"],
                "prediction": pred_text,
            }
        )

    metrics = evaluate_predictions(predictions)
    metrics["avg_latency_ms"] = round(sum(latencies) / len(latencies), 1)
    metrics["mode"] = "qlora_r16"
    metrics["base_model"] = args.base_model

    # Collect mismatched cases for error analysis
    errors = [
        {
            "question": p["question"],
            "ground_truth": clean_sql(p["ground_truth"]),
            "prediction": clean_sql(p["prediction"]),
        }
        for p in predictions
        if clean_sql(p["prediction"]).lower() != clean_sql(p["ground_truth"]).lower()
    ][:40]

    payload = {
        "metrics": metrics,
        "samples": predictions[:20],
        "errors_for_analysis": errors,
    }
    Path(args.out_file).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== QLORA RESULTS ===")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()