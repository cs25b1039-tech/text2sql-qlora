"""
Fine-tunes Qwen2.5-Coder-3B-Instruct for Text-to-SQL using 4-bit QLoRA
with completion-only loss masking (-100 on prompt tokens).
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)


class CompletionPaddingCollator:
    """Pads variable-length sequences in a batch; pads labels with -100."""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        batch_input_ids, batch_mask, batch_labels = [], [], []

        for f in features:
            pad_len = max_len - len(f["input_ids"])
            batch_input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            batch_mask.append(f["attention_mask"] + [0] * pad_len)
            batch_labels.append(f["labels"] + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def tokenize_and_mask(example: dict, tokenizer, max_length: int = 768) -> dict:
    """
    Formats chat prompt + SQL completion and masks prompt tokens with -100
    so gradients only update weights on the SQL answer.
    """
    prompt_messages = [
        {"role": "system", "content": example["system"]},
        {"role": "user", "content": example["user"]},
    ]
    prompt_text = tokenizer.apply_chat_template(
        prompt_messages, tokenize=False, add_generation_prompt=True
    )
    full_text = prompt_text + example["assistant"] + tokenizer.eos_token

    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full = tokenizer(
        full_text,
        add_special_tokens=False,
        truncation=True,
        max_length=max_length,
    )

    input_ids = full["input_ids"]
    prompt_len = min(len(prompt_ids), len(input_ids))
    labels = [-100] * prompt_len + input_ids[prompt_len:]

    return {
        "input_ids": input_ids,
        "attention_mask": full["attention_mask"],
        "labels": labels,
    }


def save_loss_plot(log_history: list[dict], out_dir: Path) -> None:
    """Saves training/eval loss logs and a matplotlib curve."""
    train_steps, train_losses = [], []
    eval_steps, eval_losses = [], []

    for entry in log_history:
        if "loss" in entry and "step" in entry:
            train_steps.append(entry["step"])
            train_losses.append(entry["loss"])
        if "eval_loss" in entry and "step" in entry:
            eval_steps.append(entry["step"])
            eval_losses.append(entry["eval_loss"])

    (out_dir / "loss_history.json").write_text(
        json.dumps(log_history, indent=2), encoding="utf-8"
    )

    plt.figure(figsize=(8, 4.5))
    if train_steps:
        plt.plot(train_steps, train_losses, label="Train Loss", linewidth=2)
    if eval_steps:
        plt.plot(eval_steps, eval_losses, label="Validation Loss", marker="o", linewidth=2)
    plt.xlabel("Training Step")
    plt.ylabel("Cross-Entropy Loss")
    plt.title("QLoRA Training vs. Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "loss_curve.png", dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-Coder-3B-Instruct")
    parser.add_argument("--train_file", default="data/train.jsonl")
    parser.add_argument("--val_file", default="data/val.jsonl")
    parser.add_argument("--output_dir", default="outputs/qwen-sql-lora")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max_train_samples", type=int, default=3000)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading tokenizer & 4-bit NF4 base model: {args.model_id}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    # Inject LoRA adapters into all 7 Attention & SwiGLU MLP linear projections
    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    print("Loading & tokenizing datasets...")
    raw_train = load_dataset("json", data_files=args.train_file, split="train")
    if args.max_train_samples > 0:
        raw_train = raw_train.select(range(min(args.max_train_samples, len(raw_train))))
    raw_val = load_dataset("json", data_files=args.val_file, split="train")

    train_ds = raw_train.map(
        lambda x: tokenize_and_mask(x, tokenizer),
        remove_columns=raw_train.column_names,
    ).filter(lambda x: any(lbl != -100 for lbl in x["labels"]))

    val_ds = raw_val.map(
        lambda x: tokenize_and_mask(x, tokenizer),
        remove_columns=raw_val.column_names,
    ).filter(lambda x: any(lbl != -100 for lbl in x["labels"]))

    training_args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=4,  # Effective batch size = 16
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        fp16=True,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        logging_steps=20,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=50,
        save_total_limit=2,
        load_best_model_at_end=True,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=CompletionPaddingCollator(tokenizer.pad_token_id),
    )

    print("Starting QLoRA fine-tuning...")
    trainer.train()

    adapter_dir = out_dir / "final_adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    save_loss_plot(trainer.state.log_history, out_dir)
    print(f"Done! Saved LoRA adapter & loss curve to: {out_dir}")


if __name__ == "__main__":
    main()