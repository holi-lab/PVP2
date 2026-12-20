# Reasoning-SFT for Gemma-3-4B-IT

LoRA fine-tuning of [`google/gemma-3-4b-it`](https://huggingface.co/google/gemma-3-4b-it) on two-turn rationale data. The model writes a rationale in turn 1 and answers Yes or No in turn 2. The loss covers both assistant turns.

> **Note.** The released [`holi-lab/gemma-reasoning-sft`](https://huggingface.co/holi-lab/gemma-reasoning-sft), [`holi-lab/gemma-grpo`](https://huggingface.co/holi-lab/gemma-grpo) and [`holi-lab/gemma-grpo-ans`](https://huggingface.co/holi-lab/gemma-grpo-ans) checkpoints were trained with a separate DeepSpeed-based codebase, which will be added later. This directory is a standalone single-GPU Hugging Face `Trainer` implementation of the same Reasoning-SFT recipe, so adapters trained with it will not exactly match the released checkpoints. GRPO training code is not included yet.

## Files

| File | Description |
|---|---|
| `train_reasoning_sft.sh` | End-to-end run: epoch selection on a validation split, then retraining on the full training split and evaluation on the test split |
| `train_reasoning_sft.py` | LoRA SFT with loss on the assistant turns only |
| `inference.py` | Two-turn inference for the base model or a LoRA adapter; also records P(Yes) / P(No) |
| `eval_metrics.py` | Accuracy, balanced accuracy, and precision / recall / F1 on the persuasive class |
| `requirements.txt` | Tested package versions |

## Setup

```bash
pip install -r training/gemma/requirements.txt
```

The base model is gated: accept the Gemma license on its Hugging Face page and run `huggingface-cli login`.

## Data format

All paths are relative to the repository root. By default the scripts read

```
data/
├── images/                     # PVP images, e.g. data/images/Get_enough_sleep_each_day/22.jpg
└── reasoning_sft/
    ├── train.json              # teacher rationales + labels
    └── test.json               # labels only
```

Each file is a JSON array of two-turn conversations. `image` is relative to `data/images`.

```json
{
  "id": 2,
  "image": "Get_enough_sleep_each_day/22.jpg",
  "conversations": [
    {"from": "human", "value": "<image>\nMessage: Get enough sleep each day\nConsider whether this image persuasively conveys the message."},
    {"from": "gpt",   "value": "<rationale from the teacher model>"},
    {"from": "human", "value": "Based on the image, the message, and your reasoning, determine whether the image persuasively conveys the message."},
    {"from": "gpt",   "value": "No"}
  ]
}
```

- The second turn (`conversations[1]`) holds the teacher rationale in the training file. In the test file it can be empty, because inference generates its own rationale.
- The last turn is the gold label, `Yes` or `No`.
- The message on the `Message:` line is used to build the validation split, so no message appears in both the training and validation splits.

## Training

```bash
bash training/gemma/train_reasoning_sft.sh
```

This runs two stages, following Appendix D of the paper:

1. **Epoch selection.** Hold out 10% of the training messages as a validation split, train for up to 10 epochs, and run two-turn inference on the validation split after each epoch. The epoch with the best validation balanced accuracy is written to `outputs/gemma_reasoning_sft/select/best_epoch.json`, and per-epoch scores to `select/summary.tsv`.
2. **Final training.** Retrain on the full training split for the selected number of epochs. The adapter is saved to `outputs/gemma_reasoning_sft/final/adapter`, and test predictions and metrics to `final/test_preds.jsonl` and `final/test.metrics.json`.

The test split is used only in stage 2.

To change a setting, set the matching environment variable (`TRAIN_FILE`, `TEST_FILE`, `IMAGE_ROOT`, `OUT`, `MAX_EPOCHS`, `VAL_RATIO`, `SEED`, `MODEL_ID`, `REPORT_TO`). For example, for one of the five seeds:

```bash
SEED=76 TRAIN_FILE=data/reasoning_sft/train_76.json TEST_FILE=data/reasoning_sft/test_76.json \
OUT=outputs/gemma_reasoning_sft_76 bash training/gemma/train_reasoning_sft.sh
```

| Hyperparameter | Value |
|---|---|
| LoRA | r = 32, α = 64, dropout 0.01, LM linear layers (`q/k/v/o_proj`, `gate/up/down_proj`) |
| Frozen | vision tower, multimodal projector, base LM weights |
| Optimizer | AdamW, peak LR 1e-4, cosine schedule, 3% warmup, weight decay 0 |
| Batch | 8 per device × 4 gradient-accumulation steps = 32 |
| Precision | bf16, gradient checkpointing |
| Max sequence length | 2,048 tokens |

## Inference and evaluation

```bash
# Two-turn inference with a trained adapter (use --model-path base for the base model)
python training/gemma/inference.py \
    --model-path outputs/gemma_reasoning_sft/final/adapter \
    --data-path data/reasoning_sft/test.json \
    --save-path outputs/gemma_reasoning_sft/final/test_preds.jsonl

# Metrics
python training/gemma/eval_metrics.py \
    --preds outputs/gemma_reasoning_sft/final/test_preds.jsonl \
    --data data/reasoning_sft/test.json
```

Each prediction line has `id`, `image`, `prompt`, `reason` (turn-1 rationale), `output` (turn-2 answer), `yes_probs` and `no_probs` (from the first token of turn 2). An output that does not contain `Yes` is counted as `No`.
