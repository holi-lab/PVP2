"""Reasoning-SFT: LoRA fine-tuning of google/gemma-3-4b-it on two-turn rationale data.

Each training example is a two-turn conversation:
  user:      <image> Message: ... Consider whether this image persuasively conveys the message.
  assistant: <rationale>
  user:      Based on the image, the message, and your reasoning, determine ...
  assistant: Yes / No

The loss is computed on the assistant turns only (rationale + Yes/No, incl. <end_of_turn>).

The script has two modes, which train_reasoning_sft.sh runs in sequence:
  1. Epoch selection (--val_ratio > 0): hold out a fraction of the training *messages*
     as a validation split, train, and run two-turn inference on the validation split at
     the end of every epoch. Writes summary.tsv and best_epoch.json. No adapter is saved.
  2. Final training (--val_ratio 0): train on the full training split for the selected
     number of epochs and save the adapter to <output_dir>/adapter. With --test_file, the
     final adapter is also evaluated on the test split.

Run from the repository root; relative paths are resolved against the working directory.
"""
import argparse
import json
import math
import os
import random
import re

import torch
from PIL import Image
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import (AutoProcessor, Gemma3ForConditionalGeneration, Trainer,
                          TrainerCallback, TrainingArguments, set_seed)

from eval_metrics import compute_metrics, write_errors_csv
from inference import predict

START_OF_TURN, END_OF_TURN = 105, 106  # Gemma-3 special token ids
MODEL_TOKENS = (4368, 107)             # "model", "\n"


def clean_text(s: str) -> str:
    s = s.replace("<image>", "")
    s = re.sub(r"</?reasoning>", "", s)
    return s.strip()


def message_of(ex) -> str:
    """The persuasive message of an example (used to split train/val by message)."""
    m = re.search(r"Message:\s*(.+)", ex["conversations"][0]["value"])
    return m.group(1).strip() if m else os.path.dirname(ex["image"])


def split_by_message(data, val_ratio, seed):
    """Hold out ceil(val_ratio * #messages) messages, so no message is in both splits."""
    messages = sorted({message_of(ex) for ex in data})
    rng = random.Random(seed)
    rng.shuffle(messages)
    val_msgs = set(messages[:math.ceil(val_ratio * len(messages))])
    train = [ex for ex in data if message_of(ex) not in val_msgs]
    val = [ex for ex in data if message_of(ex) in val_msgs]
    return train, val


class PersuasionDataset(Dataset):
    def __init__(self, data, image_root):
        self.data = data
        self.image_root = image_root

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        ex = self.data[i]
        messages = []
        for j, turn in enumerate(ex["conversations"]):
            role = "user" if turn["from"] == "human" else "assistant"
            content = [{"type": "text", "text": clean_text(turn["value"])}]
            if j == 0:
                content.insert(0, {"type": "image"})
            messages.append({"role": role, "content": content})
        image = Image.open(os.path.join(self.image_root, ex["image"])).convert("RGB")
        return {"messages": messages, "image": image}


class Collator:
    def __init__(self, processor, max_length):
        self.processor = processor
        self.max_length = max_length

    def __call__(self, batch):
        texts = [self.processor.apply_chat_template(b["messages"], tokenize=False) for b in batch]
        images = [[b["image"]] for b in batch]
        enc = self.processor(text=texts, images=images, padding=True, return_tensors="pt")
        if enc["input_ids"].shape[1] > self.max_length:
            raise ValueError(f"sequence length {enc['input_ids'].shape[1]} > "
                             f"max_length {self.max_length}")
        # Supervise only the model turns: tokens after "<start_of_turn>model\n" up to and
        # including the matching <end_of_turn>.
        labels = torch.full_like(enc["input_ids"], -100)
        for r, ids in enumerate(enc["input_ids"].tolist()):
            k = 0
            while k < len(ids) - 2:
                if ids[k] == START_OF_TURN and tuple(ids[k + 1:k + 3]) == MODEL_TOKENS:
                    start = end = k + 3
                    while end < len(ids) and ids[end] != END_OF_TURN:
                        end += 1
                    labels[r, start:end + 1] = enc["input_ids"][r, start:end + 1]
                    k = end
                k += 1
        enc["labels"] = labels
        return enc


def run_eval(model, processor, data, image_root, out_dir, tag, infer_bs, max_new_tokens):
    """Two-turn inference on `data`, then score it. Writes <tag>_preds.jsonl,
    <tag>.metrics.json and <tag>.errors.csv under `out_dir`; returns the report."""
    pred_path = os.path.join(out_dir, f"{tag}_preds.jsonl")
    if os.path.exists(pred_path):
        os.remove(pred_path)
    was_training = model.training
    model.eval()
    preds = predict(model, processor, data, image_root, batch_size=infer_bs,
                    max_new_tokens=max_new_tokens, save_path=pred_path, log_every=False)
    if was_training:
        model.train()
    torch.cuda.empty_cache()

    report, errors = compute_metrics(preds, data)
    with open(os.path.join(out_dir, f"{tag}.metrics.json"), "w") as f:
        json.dump(report, f, indent=2)
    write_errors_csv(errors, os.path.join(out_dir, f"{tag}.errors.csv"))
    return report


def summarize(report):
    m = report["metrics"]
    return {"acc": report["overall_accuracy"], "bal_acc": m["balanced_accuracy"],
            "f1_yes": m["f1_yes"], "prec_yes": m["precision_yes"], "rec_yes": m["recall_yes"],
            "unparsed": report["total"] - report["parsed_pred"]}


class EpochSelectionCallback(TrainerCallback):
    """At each epoch end: two-turn inference on the validation split; track the best epoch."""

    def __init__(self, processor, val_data, image_root, out_dir, best_metric, infer_bs,
                 max_new_tokens):
        self.processor = processor
        self.val_data = val_data
        self.image_root = image_root
        self.out_dir = out_dir
        self.best_metric = best_metric
        self.infer_bs = infer_bs
        self.max_new_tokens = max_new_tokens
        self.best = None
        self.rows = []
        self.val_dir = os.path.join(out_dir, "val")
        os.makedirs(self.val_dir, exist_ok=True)

    def on_epoch_end(self, args, state, control, model=None, **kw):
        ep = int(round(state.epoch))
        report = run_eval(model, self.processor, self.val_data, self.image_root, self.val_dir,
                          f"epoch_{ep}", self.infer_bs, self.max_new_tokens)
        row = {"epoch": ep, "step": state.global_step, **summarize(report)}
        score = (report["overall_accuracy"] if self.best_metric == "acc"
                 else report["metrics"][self.best_metric])
        row["best_so_far"] = is_best = self.best is None or score > self.best["score"]
        self.rows.append(row)
        if is_best:
            self.best = {"epoch": ep, "step": state.global_step,
                         "metric": self.best_metric, "score": score}
            with open(os.path.join(self.out_dir, "best_epoch.json"), "w") as f:
                json.dump(self.best, f, indent=2)
        self._write_summary()
        print(f"[val] epoch {ep}: acc={row['acc']:.3f} bal_acc={row['bal_acc']:.3f} "
              f"f1_yes={row['f1_yes']:.3f} unparsed={row['unparsed']}"
              f"{'  <- best' if is_best else ''}", flush=True)
        try:
            import wandb
            if wandb.run is not None:
                wandb.log({f"val/{k}": v for k, v in row.items()
                           if k not in ("epoch", "step", "best_so_far")} | {"val/epoch": ep})
        except ImportError:
            pass

    def _write_summary(self):
        cols = ["epoch", "step", "acc", "bal_acc", "f1_yes", "prec_yes", "rec_yes", "unparsed",
                "best_so_far"]
        with open(os.path.join(self.out_dir, "summary.tsv"), "w") as f:
            f.write("\t".join(cols) + "\n")
            for r in self.rows:
                f.write("\t".join(f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c])
                                  for c in cols) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_id", default="google/gemma-3-4b-it")
    ap.add_argument("--train_file", default="data/reasoning_sft/train.json")
    ap.add_argument("--image_root", default="data/images")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--val_ratio", type=float, default=0.0,
                    help="> 0: epoch-selection mode (hold out this fraction of training "
                         "messages); 0: train on the full split and save the adapter")
    ap.add_argument("--best_metric", default="balanced_accuracy",
                    choices=["acc", "balanced_accuracy", "f1_yes"])
    ap.add_argument("--test_file", default=None,
                    help="final-training mode only: evaluate the saved adapter on this split")
    ap.add_argument("--infer_batch_size", type=int, default=16)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--lora_rank", type=int, default=32)
    ap.add_argument("--lora_alpha", type=int, default=64)
    ap.add_argument("--lora_dropout", type=float, default=0.01)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=float, default=10)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--warmup_ratio", type=float, default=0.03)
    ap.add_argument("--max_length", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--report_to", default="none", help="e.g. 'wandb'")
    ap.add_argument("--run_name", default=None)
    args = ap.parse_args()

    selecting = args.val_ratio > 0
    if selecting and args.test_file:
        ap.error("--test_file is only used in final-training mode (--val_ratio 0)")
    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)

    with open(args.train_file) as f:
        data = json.load(f)
    if selecting:
        train_data, val_data = split_by_message(data, args.val_ratio, args.seed)
        print(f"[data] train {len(train_data)} / val {len(val_data)} examples "
              f"(val_ratio={args.val_ratio} of messages)", flush=True)
    else:
        train_data, val_data = data, None
        print(f"[data] train {len(train_data)} examples (full split)", flush=True)

    processor = AutoProcessor.from_pretrained(args.model_id)
    processor.tokenizer.padding_side = "right"
    model = Gemma3ForConditionalGeneration.from_pretrained(
        args.model_id, torch_dtype=torch.bfloat16, attn_implementation="eager")
    model.config.use_cache = False

    # LoRA on the language model's linear layers; the vision tower and projector stay frozen.
    lora_cfg = LoraConfig(
        r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)",
        task_type="CAUSAL_LM")
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    targs = TrainingArguments(
        output_dir=args.output_dir,
        run_name=args.run_name,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        weight_decay=0.0,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1,
        save_strategy="no",  # the adapter is saved explicitly at the end (final mode)
        remove_unused_columns=False,
        dataloader_num_workers=4,
        report_to=args.report_to,
        seed=args.seed,
    )
    callbacks = []
    if selecting:
        cb = EpochSelectionCallback(processor, val_data, args.image_root, args.output_dir,
                                    args.best_metric, args.infer_batch_size,
                                    args.max_new_tokens)
        callbacks.append(cb)
    trainer = Trainer(model=model, args=targs,
                      train_dataset=PersuasionDataset(train_data, args.image_root),
                      data_collator=Collator(processor, args.max_length), callbacks=callbacks)
    # Gemma3ForConditionalGeneration computes its own mean CE and ignores num_items_in_batch,
    # so let Trainer divide the loss by grad_accum itself (otherwise loss/grad are x grad_accum).
    trainer.model_accepts_loss_kwargs = False
    trainer.train()

    if selecting:
        print(f"[done] best epoch: {cb.best} -> {os.path.join(args.output_dir, 'best_epoch.json')}",
              flush=True)
        return

    adapter_dir = os.path.join(args.output_dir, "adapter")
    model.save_pretrained(adapter_dir)
    processor.save_pretrained(adapter_dir)
    print(f"[done] adapter saved to {adapter_dir}", flush=True)

    if args.test_file:
        with open(args.test_file) as f:
            test_data = json.load(f)
        report = run_eval(model, processor, test_data, args.image_root, args.output_dir, "test",
                          args.infer_batch_size, args.max_new_tokens)
        print("[test] " + "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                                    for k, v in summarize(report).items()), flush=True)


if __name__ == "__main__":
    main()
