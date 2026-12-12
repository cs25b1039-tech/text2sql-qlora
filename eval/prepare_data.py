"""
Downloads b-mc2/sql-create-context, cleans duplicates, splits into
train / val / test JSONL files with zero overlap, and formats prompts.
"""

import json
import random
from pathlib import Path
from datasets import load_dataset

SYSTEM_PROMPT = (
    "You are a SQLite expert. Given the database schema and a question, "
    "write ONLY a valid SQLite SQL query. Do not include explanations or markdown."
)


def format_example(row: dict) -> dict:
    """Formats a raw dataset row into structured prompt/completion fields."""
    user_prompt = (
        f"Schema:\n{row['context'].strip()}\n\n"
        f"Question:\n{row['question'].strip()}"
    )
    return {
        "system": SYSTEM_PROMPT,
        "user": user_prompt,
        "assistant": row["answer"].strip(),
        "context": row["context"].strip(),
        "question": row["question"].strip(),
    }


def save_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in records:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def main():
    print("Downloading b-mc2/sql-create-context from Hugging Face...")
    ds = load_dataset("b-mc2/sql-create-context", split="train")

    # Deduplicate by (context, question) so test set has zero leakage
    seen = set()
    cleaned = []
    for row in ds:
        key = (row["context"].strip(), row["question"].strip().lower())
        if key not in seen and row["answer"].strip():
            seen.add(key)
            cleaned.append(format_example(row))

    print(f"Total unique examples: {len(cleaned)}")

    # Deterministic shuffle for reproducible splits
    rng = random.Random(42)
    rng.shuffle(cleaned)

    # Split: 6,000 train | 500 val | 500 test
    train_data = cleaned[:6000]
    val_data = cleaned[6000:6500]
    test_data = cleaned[6500:7000]

    out_dir = Path("data")
    save_jsonl(train_data, out_dir / "train.jsonl")
    save_jsonl(val_data, out_dir / "val.jsonl")
    save_jsonl(test_data, out_dir / "test.jsonl")

    print(f"Saved -> train: {len(train_data)}, val: {len(val_data)}, test: {len(test_data)}")
    print("\nSample formatted example:")
    print(json.dumps(test_data[0], indent=2))


if __name__ == "__main__":
    main()