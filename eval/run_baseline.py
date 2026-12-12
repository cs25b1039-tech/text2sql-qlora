"""
Run Zero-Shot or 3-Shot baseline evaluation of Qwen2.5-Coder-3B-Instruct
on a Colab/Kaggle T4 GPU.
"""

import argparse
import json
import time
from pathlib import Path
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from evaluate import evaluate_predictions

FEW_SHOT_EXAMPLES = """Example 1:
Schema: CREATE TABLE employees (id INT, name TEXT, dept TEXT, salary INT);
Question: What is the average salary in Engineering?
SQL: SELECT AVG(salary) FROM employees WHERE dept = 'Engineering';

Example 2:
Schema: CREATE TABLE orders (order_id INT, customer_id INT, amount REAL);
Question: How many orders have amount greater than 100?
SQL: SELECT COUNT(*) FROM orders WHERE amount > 100;

Example 3:
Schema: CREATE TABLE students (id INT, name TEXT, grade INT);
Question: List the names of students ordered by grade descending.
SQL: SELECT name FROM students ORDER BY grade DESC;
"""


def build_messages(item: dict, mode: str) -> list[dict]:
    user_text = item["user"]
    if mode == "3shot":
        user_text = f"{FEW_SHOT_EXAMPLES}\nNow solve this:\n{item['user']}"
    return [
        {"role": "system", "content": item["system"]},
        {"role": "user", "content": user_text},
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-Coder-3B-Instruct")
    parser.add_argument("--test_file", default="data/test.jsonl")
    parser.add_argument("--mode", choices=["0shot", "3shot"], default="0shot")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--out_file", default="eval/baseline_0shot.json")
    args = parser.parse_args()

    print(f"Loading {args.model_id} in 4-bit...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model.eval()

    rows = [
        json.loads(line)
        for line in Path(args.test_file).read_text(encoding="utf-8").splitlines()
    ][: args.limit]

    predictions = []
    latencies = []

    for row in tqdm(rows, desc=f"Evaluating ({args.mode})"):
        messages = build_messages(row, args.mode)
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=150,
                do_sample=False,  # Greedy decoding for deterministic SQL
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
    metrics["mode"] = args.mode
    metrics["model_id"] = args.model_id

    output_payload = {"metrics": metrics, "samples": predictions[:20]}
    Path(args.out_file).write_text(json.dumps(output_payload, indent=2), encoding="utf-8")

    print("\n=== BASELINE RESULTS ===")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()