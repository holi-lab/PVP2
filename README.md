# Can MLLMs Reason about Visual Persuasion?

<p align="center">
  <a href="https://arxiv.org/abs/2605.08965"><img src="https://img.shields.io/badge/arXiv-2605.08965-b31b1b.svg" alt="arXiv"></a>
  <a href="https://huggingface.co/holi-lab"><img src="https://img.shields.io/badge/%F0%9F%A4%97-Models-yellow" alt="Models"></a>
  <!-- TODO: uncomment once released -->
  <!-- <a href="https://huggingface.co/datasets/TODO"><img src="https://img.shields.io/badge/%F0%9F%A4%97-Dataset-blue" alt="Dataset"></a> -->
  <img src="https://img.shields.io/badge/python-3.10+-blue.svg" alt="Python">
</p>

<p align="center">
  <b>Naeun Lee, Hyunjong Kim, Sunghwan Choi, Injin Kong, Yohan Jo</b><br>
  Seoul National University
</p>

Official repository for the paper **"Can MLLMs Reason About Visual Persuasion? Evaluating the Efficacy and Faithfulness of Reasoning"**

<p align="center"><img src="assets/teaser.png" width="90%"></p>

<p align="center"><sub><b>Left:</b> PVP image–message pairs with per-annotator scores, binary votes, and the aggregated label. <b>Right:</b> the message-relevance shortcut — the model calls the image persuasive because a coffee machine is present, although humans labeled it unpersuasive.</sub></p>

## TL;DR

Asking MLLMs to reason before judging whether an image is persuasive often **hurts** accuracy. We show that (1) supervised fine-tuning on **diverse teacher-generated rationales** improves visual persuasiveness prediction, and (2) a **three-dimensional faithfulness framework** reveals that prediction accuracy and rationale faithfulness do not align.

## Overview

**The problem: a message-relevance shortcut.** MLLMs tend to find a visual element related to the intended message and treat its mere presence as evidence of persuasiveness. For example, given the message *"Make coffee at home,"* a model predicts *persuasive* as soon as a coffee machine appears, even when human annotators judged the image unpersuasive. As a result, base models heavily over-predict the persuasive class, and prompting them to reason first does not fix it.

**Our approach.**

1. **Dual-axis rationale supervision (Reasoning-SFT).** We diversify teacher prompts along two axes, *evidence polarity* and *visual granularity*, generate rationales with a large teacher MLLM, and fine-tune a smaller student from the same model family on them.
2. **Rationale faithfulness evaluation.** We evaluate model rationales along three dimensions: **rationale-to-image groundedness**, **rationale-to-decision consistency**, and **rationale-to-decision sensitivity**.

## Key Findings

- **Base MLLMs over-predict persuasiveness.** Recall on the persuasive class is 81.1–99.8%, while precision is only 50.1–61.4%.
- **Reasoning before prediction can hurt.** Generating a rationale first lowers balanced accuracy in 3 of 4 models, by up to 8.3pp.
- **Reasoning-SFT helps prediction.** It achieves the highest balanced accuracy in 3 of 4 student models.
- **Accuracy ≠ faithfulness.** Reasoning-SFT scores highest on groundedness (79.3% avg.) and consistency (99.1%), but Base-Reasoning is more *sensitive* (75.1% vs. 65.7%).
- **Answer-only rewards reinforce ungrounded reasoning.** Under GRPO with an answer-matching reward, 27 of 31 rationales judged ungrounded still led to the correct answer.

## News

- **[2026.12]** Released Gemma-3-4B checkpoints for Reasoning-SFT, GRPO, and GRPO-Ans on [Hugging Face](#checkpoints).
- **[2026.05]** Paper released on [arXiv](https://arxiv.org/abs/2605.08965).
- **[TODO]** Code and rationales.

## Checkpoints

All three checkpoints are **LoRA adapters** (r = 32, α = 64) for [`google/gemma-3-4b-it`](https://huggingface.co/google/gemma-3-4b-it), applied to the language model's linear layers; the vision tower and projector are frozen.

| Checkpoint | Setup | Training | Released checkpoint |
|---|---|---|---|
| [`holi-lab/gemma-reasoning-sft`](https://huggingface.co/holi-lab/gemma-reasoning-sft) | **Reasoning-SFT** (ours) | SFT on dual-axis rationales from Gemma-3-27B-IT | epoch 6 (step 1,080) |
| [`holi-lab/gemma-grpo`](https://huggingface.co/holi-lab/gemma-grpo) | GRPO | Answer + format reward; loss on the full rationale–answer sequence | step 708 (~1 epoch) |
| [`holi-lab/gemma-grpo-ans`](https://huggingface.co/holi-lab/gemma-grpo-ans) | GRPO-Ans | Answer + format reward; loss on the answer tokens only | step 1,416 (~2 epochs) |

**Paper results for the Gemma-3-4B student** (%, mean over five seeds; Tables 1 and 24). The released adapters are single training runs, so their scores on a given split will differ from these means.

| Setup | BA | F1 | P | R | R-I Grd. | R-D Cons. | R-D Sens. |
|---|---|---|---|---|---|---|---|
| Reasoning-SFT | **75.7** | **75.3** | 76.7 | 74.3 | **80.4** | **99.4** | **69.3** |
| GRPO-Ans | 71.5 | 73.4 | 68.5 | 79.4 | 53.9 | 89.6 | 56.4 |
| GRPO | 66.7 | 72.7 | 61.5 | 89.0 | – | – | – |

<sub>Faithfulness was evaluated for Base-Reasoning, GRPO-Ans, and Reasoning-SFT only.</sub>

### Quick start

The base model is gated: accept the Gemma license on its Hugging Face page and log in (`huggingface-cli login`) first.

```bash
pip install torch pillow accelerate transformers==4.51.3 peft==0.15.2
```

`gemma-reasoning-sft` and `gemma-grpo-ans` use the two-turn prompt from the paper (Appendix C.2 / C.4): the model writes a rationale in turn 1, then answers Yes or No in turn 2.

```python
import torch
from PIL import Image
from peft import PeftModel
from transformers import AutoProcessor, Gemma3ForConditionalGeneration

BASE = "google/gemma-3-4b-it"
ADAPTER = "holi-lab/gemma-reasoning-sft"   # or "holi-lab/gemma-grpo-ans"
YES_ID, NO_ID = 10784, 3771                # "Yes" / "No" token ids (from the model cards)

processor = AutoProcessor.from_pretrained(ADAPTER)
model = Gemma3ForConditionalGeneration.from_pretrained(
    BASE, torch_dtype=torch.bfloat16, device_map="auto"
)
model = PeftModel.from_pretrained(model, ADAPTER).eval()


def encode(messages):
    return processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True,
        return_dict=True, return_tensors="pt",
    ).to(model.device, dtype=torch.bfloat16)


@torch.inference_mode()
def generate(messages, max_new_tokens=512):
    inputs = encode(messages)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return processor.decode(out[0, inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()


@torch.inference_mode()
def prob_yes(messages):
    logits = model(**encode(messages)).logits[0, -1, [YES_ID, NO_ID]]
    return logits.float().softmax(-1)[0].item()


image = Image.open("example.jpg").convert("RGB")
message = "Check if the stove is turned off after cooking"

# Turn 1: rationale
messages = [{"role": "user", "content": [
    {"type": "image", "image": image},
    {"type": "text", "text": f"Message: {message}\nConsider whether this image persuasively conveys the message."},
]}]
rationale = generate(messages)

# Turn 2: Yes / No
messages += [
    {"role": "assistant", "content": [{"type": "text", "text": rationale}]},
    {"role": "user", "content": [{"type": "text", "text":
        "Based on the image, the message, and your reasoning, determine whether "
        "the image persuasively conveys the message.\nRespond only with Yes or No."}]},
]
print(rationale)
print("Prediction:", generate(messages, max_new_tokens=4), f"(P(Yes) = {prob_yes(messages):.3f})")
```

`gemma-grpo` was trained with the single-turn prompt in Appendix C.3: generate once from the prompt below (after the image) and read the label from the `<answer>` tag.

```text
Message: {message}
An image is persuasive if its visual content makes the message more convincing or more emotionally compelling. Given the image and the message, determine whether the image persuasively conveys the message. First, reason about the image's persuasiveness. Then answer Yes or No.
Output exactly in this format:
<reasoning>
[Your reasoning here]
</reasoning>
<answer>
[Yes or No]
</answer>
```

**Intended use.** These models are released for analyzing and auditing persuasive reasoning, not for optimizing persuasive content. Persuasiveness labels are subjective, rationales can contain hallucinated visual details, and the models are English-only.

## Repository Structure

<!-- TODO: update to match the actual layout -->

```
.
├── configs/                  # Training and evaluation configs
├── data/                     # PVP consensus subset construction
├── rationale_generation/     # Dual-axis teacher rationale generation
├── training/                 # Reasoning-SFT and GRPO
├── evaluation/
│   ├── prediction/           # Balanced accuracy, precision / recall
│   └── faithfulness/         # Groundedness, consistency, sensitivity
├── scripts/                  # End-to-end shell scripts
└── assets/                   # Figures for this README
```

## Installation

```bash
git clone https://github.com/<ORG>/<REPO>.git
cd <REPO>

conda create -n vp-reason python=3.10 -y
conda activate vp-reason
pip install -r requirements.txt
```

Some steps call OpenAI models: GPT-5 for rationale-to-decision consistency judging and rationale-to-edit conversion, and GPT-6-astra for rationale-to-image groundedness judging. Set your key before running them:

```bash
export OPENAI_API_KEY=<your_key>
```

## Data

We build a **consensus subset** of the [PVP dataset](https://github.com/holi-lab/PVP_Personalized_Visual_Persuasion) (Kim et al., ACL 2025). Its AI-generated subset contains 14,161 images paired with 596 messages across 20 topics, and four annotators rate each image–message pair on a 0–10 scale. Because PVP annotations are personalized, raw scores show low inter-annotator agreement, so we:

1. Use only the **AI-generated image subset** (for licensing and reproducibility, and because many web-sourced images are misaligned with their target messages).
2. Binarize each annotator's 0–10 scores using **that annotator's own Q1 / Q3**: a score above Q3 is a persuasive vote, a score below Q1 is an unpersuasive vote, and scores in between cast no vote.
3. Keep only items where **≥ 75%** of binary votes agree.

This raises Krippendorff's α from **0.151** (raw 0–10 scores) to 0.292 (binary votes) and **0.500** (final subset), with a mean vote agreement of 0.875.

For each of five random seeds, we split the retained pairs **by message** (no message appears in both splits) while keeping labels balanced. On average, the training split has 823 pairs (309 messages) and the test split has 206 pairs (79 messages).

We do not redistribute PVP images. Download PVP from the original source, then run:

```bash
# TODO: confirm script name and arguments
python data/build_consensus_subset.py \
    --pvp_dir /path/to/PVP \
    --out_dir data/processed
```

## Rationale Generation

Teacher prompts are conditioned on the image, the message, and the gold label, and are varied along two axes:

| Axis | Values |
|---|---|
| **Evidence polarity** | Supporting evidence only / Supporting **and** counter-evidence |
| **Visual granularity** | Global (overall composition, mood) / Local (specific objects, regions) |

We use seven prompt templates (Appendix B), each with a persuasive and an unpersuasive variant:

| Polarity × Granularity | Templates |
|---|---|
| Support only × Global | Short (1–2 sentences), Long (3–4 sentences), Description-guided |
| Support only × Local | Single visual element, Three visual elements |
| Support + counter × Global | Balanced (positive / negative / overall) |
| Support + counter × Local | Element-level positive / negative + overall |

After filtering rationales that do not follow the required output format, each teacher's rationale set has roughly 5,700 instances.

```bash
# TODO: confirm script name, teacher model, and arguments
python rationale_generation/generate.py \
    --teacher <TEACHER_MODEL> \
    --data data/processed/train.jsonl \
    --out data/rationales/train.jsonl
```

## Training

| Setting | Objective | Description |
|---|---|---|
| **Base** | Training-free | Zero-shot, direct prediction |
| **Base-Reasoning** | Training-free | Zero-shot, rationale first (turn 1), then prediction (turn 2) |
| **SFT** | Answer only | Supervised next-token prediction on labels |
| **GRPO-Ans** | Answer only | Two-turn; answer-matching reward, loss on the answer tokens only |
| **GRPO** | Answer + rationale | Single-turn `<reasoning>…</reasoning><answer>…</answer>`; same reward, loss on the full sequence |
| **Reasoning-SFT** (ours) | Answer + rationale | SFT on dual-axis teacher rationales and labels |

Each student is paired with a teacher from the same model family to mitigate feature-space misalignment.

| Family | Teacher | Student |
|---|---|---|
| Qwen | Qwen2.5-VL-72B-Instruct | Qwen2.5-VL-7B-Instruct |
| Phi | Phi-4-reasoning-vision-15B | Phi-3.5-Vision-Instruct |
| Gemma | Gemma-3-27B-IT | Gemma-3-4B-IT |
| LLaVA | LLaVA-1.6-34B | LLaVA-1.6-Vicuna-7B |

<details>
<summary><b>Hyperparameters</b> (Appendix D)</summary>

| | SFT / Reasoning-SFT | GRPO / GRPO-Ans |
|---|---|---|
| LoRA | r = 32, α = 64, dropout 0.01, all LM linear layers except `lm_head` / `embed_tokens` | same |
| Frozen | vision encoder, projector / merger, base LM weights | same |
| Optimizer | AdamW, cosine schedule, 3% warmup | AdamW, cosine schedule, 3% warmup |
| Peak LR | 1e-4 | 5e-6 |
| Weight decay | 0 | 0.1 |
| Batch / rollouts | effective batch size 32 | G = 4 rollouts per prompt, temperature 1.2 |
| Reward | – | correctness (1.0) + format (0.1 for GRPO-Ans, 0.25 for GRPO) |
| KL penalty | – | β = 0.01 |
| Epoch selection | up to 10 epochs; best epoch on a 10% validation split, then retrain on the full training split | up to 3 epochs; same procedure |
| Infrastructure | bf16, gradient checkpointing, DeepSpeed ZeRO-2, single A100 or RTX A6000 | same |

</details>

```bash
# Reasoning-SFT
bash scripts/train_reasoning_sft.sh <STUDENT_MODEL>

# GRPO (answer-only reward)
bash scripts/train_grpo.sh <STUDENT_MODEL>
```

## Evaluation

### Prediction

We report **balanced accuracy**, along with F1, precision, and recall on the persuasive class, averaged over five random seeds.

```bash
python evaluation/prediction/evaluate.py \
    --model <MODEL_OR_CKPT> \
    --data data/processed/test.jsonl
```

### Rationale Faithfulness

Each metric is a binary {0, 1} score per rationale.

| Metric | Question it answers | Judge / pipeline |
|---|---|---|
| **R-I Groundedness** | Are the visual claims in the rationale actually supported by the image? | GPT-6-astra with five few-shot examples (80.1% balanced accuracy, Cohen's κ = 0.418 against human majority vote) |
| **R-D Consistency** | Does the final decision agree with what the rationale argues? | GPT-5 (99.6% balanced accuracy against human labels) |
| **R-D Sensitivity** | If the visual evidence cited in the rationale is changed, does the decision change? | GPT-5 + Qwen-Image-Edit-2509 counterfactual editing |

**Sensitivity pipeline.** GPT-5 converts each rationale into an image-editing instruction that weakens the cited evidence supporting the prediction ŷ, Qwen-Image-Edit-2509 produces the counterfactual image I′, and the model is re-run on I′ with the same prompt. The score is 1 if log P(ŷ | I, m) − log P(ŷ | I′, m) > 0. In human validation, 74.9% of edited images were judged to shift persuasiveness against the predicted label (Fleiss' κ = 0.693).

```bash
# TODO: confirm script names and arguments
python evaluation/faithfulness/groundedness.py --preds <PRED_FILE>
python evaluation/faithfulness/consistency.py  --preds <PRED_FILE>
python evaluation/faithfulness/sensitivity.py  --preds <PRED_FILE> --editor qwen-image-edit
```

## Citation

If you find this work useful, please cite:

```bibtex
@article{lee2026can,
  title   = {Can MLLMs Reason About Visual Persuasion? Evaluating the Efficacy and Faithfulness of Reasoning},
  author  = {Lee, Naeun and Kim, Hyunjong and Choi, Sunghwan and Kong, Injin and Jo, Yohan},
  journal = {arXiv preprint arXiv:2605.08965},
  year    = {2026}
}
```

## Acknowledgements

We thank the authors of the PVP dataset and the developers of the open-source models used in this work, including Gemma 3, Qwen2.5-VL, Phi, LLaVA, and Qwen-Image-Edit.

## License

<!-- TODO: choose a license (e.g., MIT for code) -->
The code is released under the Apache License 2.0 License. The model checkpoints are derivatives of Gemma 3 and are subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms). Use of the PVP data is subject to its original license.
