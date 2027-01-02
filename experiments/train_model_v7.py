"""Fine-tune MY-QUILBOT v7 multi-mode T5 with mode control prefixes.

Designed for Google Colab (T4 GPU) or any local GPU machine. Writes
my_quilbot_meta.json into the output model folder so backend/main.py
automatically activates true multi-mode prefixes while staying 100%
compatible with legacy paraphraser-v6.

Usage:
  python experiments/train_model_v7.py
  python experiments/train_model_v7.py --base-model google/flan-t5-base --epochs 3 --batch-size 8 --grad-accum 4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from v7_utils import format_prefixed_input, write_model_meta  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MY-QUILBOT v7 multi-mode T5.")
    parser.add_argument("--base-model", type=str, default="google-t5/t5-small")
    parser.add_argument("--data-dir", type=str, default=str(REPO_ROOT / "training_data_v7_split"))
    parser.add_argument("--output-dir", type=str, default=str(REPO_ROOT / "models" / "paraphraser-v7"))
    parser.add_argument("--checkpoints-dir", type=str, default=str(REPO_ROOT / "models" / "paraphraser-v7-checkpoints"))
    parser.add_argument("--max-input-length", type=int, default=128)
    parser.add_argument("--max-target-length", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--version", type=int, default=7)
    parser.add_argument("--meta-base-model", type=str, default=None, help="Clean base model name recorded in my_quilbot_meta.json.")
    parser.add_argument("--label-smoothing", type=float, default=0.0, help="Label smoothing factor (e.g. 0.05 for v9).")
    parser.add_argument("--lr-scheduler", type=str, default="linear", help="LR scheduler type (linear, cosine, etc.).")
    parser.add_argument("--optim", type=str, default="adamw_torch", help="Optimizer (use adafactor to fit flan-t5-base in 4 GB VRAM).")
    parser.add_argument("--grad-checkpointing", action="store_true", help="Save VRAM when fine-tuning flan-t5-base on 4 GB GPUs.")
    parser.add_argument("--fp16", action="store_true", help="Force fp16 on non-bf16 GPUs (T5 can produce NaN loss in fp16).")
    args = parser.parse_args()

    import shutil
    import tempfile
    import torch
    from datasets import load_from_disk
    from transformers import (
        DataCollatorForSeq2Seq,
        EarlyStoppingCallback,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        T5ForConditionalGeneration,
        T5Tokenizer,
    )

    dataset = load_from_disk(args.data_dir)

    # Copy local models from non-ASCII Windows paths (e.g. "Tài liệu") so SentencePiece C++ loads cleanly.
    model_src = args.base_model
    temp_model_dir = None
    local_candidate = Path(args.base_model)
    if local_candidate.is_dir():
        try:
            str(local_candidate.resolve()).encode("ascii")
        except UnicodeEncodeError:
            temp_model_dir = tempfile.TemporaryDirectory(prefix="openquil_train_src_")
            dst = Path(temp_model_dir.name) / "model"
            shutil.copytree(local_candidate, dst)
            model_src = str(dst)
            print(f"Copied base model to ASCII temp path: {model_src}")

    tokenizer = T5Tokenizer.from_pretrained(model_src)
    model = T5ForConditionalGeneration.from_pretrained(model_src)
    if temp_model_dir is not None:
        temp_model_dir.cleanup()
    if args.grad_checkpointing:
        model.config.use_cache = False
        model.gradient_checkpointing_enable()

    def preprocess(examples):
        inputs = [format_prefixed_input(m, s) for m, s in zip(examples["mode"], examples["source"])]
        targets = examples["target"]
        model_inputs = tokenizer(inputs, max_length=args.max_input_length, truncation=True)
        labels = tokenizer(text_target=targets, max_length=args.max_target_length, truncation=True)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tokenized = dataset.map(
        preprocess,
        batched=True,
        remove_columns=dataset["train"].column_names,
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)
    # T5 activations often overflow fp16 (NaN loss), so default to bf16 when supported or fp32 otherwise.
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = bool(args.fp16 and torch.cuda.is_available() and not use_bf16)
    print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'} | bf16={use_bf16} | fp16={use_fp16}")

    training_args = Seq2SeqTrainingArguments(
        output_dir=args.checkpoints_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type=args.lr_scheduler,
        label_smoothing_factor=args.label_smoothing,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        optim=args.optim,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        predict_with_generate=False,
        fp16=use_fp16,
        bf16=use_bf16,
        logging_steps=200,
        save_total_limit=2,
        seed=args.seed,
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        data_collator=data_collator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    trainer.train()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    meta_base = args.meta_base_model or args.base_model
    meta_path = write_model_meta(out_dir, base_model=meta_base, version=args.version)

    print(f"\nSaved model + tokenizer to {out_dir}")
    print(f"Wrote mode-prefix metadata to {meta_path}")
    print(
        "\nNext:\n"
        f"  python experiments/run_eval_v7.py --models models/paraphraser-v6 {out_dir} --json-out eval_v7.json\n"
        f"  # Optional CPU quantization: python experiments/export_onnx.py --model-dir {out_dir}\n"
        f"  # Serve locally: set PARAPHRASER_MODEL_PATH={out_dir}"
    )


if __name__ == "__main__":
    main()
