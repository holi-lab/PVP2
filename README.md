# Can MLLMs Reason about Visual Persuasion?

<p align="center">
  <a href="https://arxiv.org/abs/2605.08965"><img src="https://img.shields.io/badge/arXiv-2605.08965-b31b1b.svg" alt="arXiv"></a>
  <!-- TODO: uncomment once released -->
  <!-- <a href="https://huggingface.co/TODO"><img src="https://img.shields.io/badge/%F0%9F%A4%97-Models-yellow" alt="Models"></a> -->
  <!-- <a href="https://huggingface.co/datasets/TODO"><img src="https://img.shields.io/badge/%F0%9F%A4%97-Dataset-blue" alt="Dataset"></a> -->
  <img src="https://img.shields.io/badge/python-3.10+-blue.svg" alt="Python">
</p>

<p align="center">
  <b>Naeun Lee, Hyunjong Kim, Sunghwan Choi, Injin Kong, Yohan Jo</b><br>
  Seoul National University
</p>

Official repository for the paper **"Can MLLMs Reason about Visual Persuasion?"**

<!-- TODO: add teaser figure -->
<!-- <p align="center"><img src="assets/teaser.png" width="90%"></p> -->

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
- **Accuracy ≠ faithfulness.** Reasoning-SFT scores highest on groundedness (78.7% avg.) and consistency (99.1%), but Base-Reasoning is more *sensitive* (75.1% vs. 65.7%).
- **Answer-only rewards reinforce ungrounded reasoning.** Under GRPO with an answer-matching reward, 27 of 31 rationales judged ungrounded still led to the correct answer.

## News

- **[2026.05]** Paper released on [arXiv](https://arxiv.org/abs/2605.08965).
- **[TODO]** Code, rationales, and checkpoints.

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

Some steps call proprietary APIs (rationale-to-edit conversion with GPT-5). Set your key before running them:

```bash
export OPENAI_API_KEY=<your_key>
```

## Data

We build a **consensus subset** of the [PVP dataset](TODO-link). Because PVP annotations are personalized, raw scores show low inter-annotator agreement, so we:

1. Use only the **AI-generated image subset** (for licensing and reproducibility).
2. Binarize each annotator's 0–10 scores using **that annotator's own Q1 / Q3** as thresholds.
3. Keep only items where **≥ 75%** of binary votes agree.

This raises Krippendorff's α from **0.151** (raw 0–10 scores) to **0.500** (final subset).

We do not redistribute PVP images. Download PVP from the original source, then run:

```bash
# TODO: confirm script name and arguments
python data/build_consensus_subset.py \
    --pvp_dir /path/to/PVP \
    --out_dir data/processed
```

## Rationale Generation

Teacher prompts are varied along two axes:

| Axis | Values |
|---|---|
| **Evidence polarity** | Supporting evidence only / Supporting **and** counter-evidence |
| **Visual granularity** | Global (overall composition, mood) / Local (specific objects, regions) |

```bash
# TODO: confirm script name, teacher model, and arguments
python rationale_generation/generate.py \
    --teacher <TEACHER_MODEL> \
    --data data/processed/train.jsonl \
    --out data/rationales/train.jsonl
```

## Training

| Setting | Description |
|---|---|
| **Base** | Zero-shot, direct prediction |
| **Base-Reasoning** | Zero-shot, rationale first, then prediction |
| **Reasoning-SFT** (ours) | SFT on dual-axis teacher rationales |
| **GRPO** | RL with an answer-matching reward |

<!-- TODO: list teacher / student pairs -->
| Family | Teacher | Student |
|---|---|---|
| TODO | TODO | TODO |

```bash
# Reasoning-SFT
bash scripts/train_reasoning_sft.sh <STUDENT_MODEL>

# GRPO (answer-only reward)
bash scripts/train_grpo.sh <STUDENT_MODEL>
```

## Evaluation

### Prediction

We report **balanced accuracy**, along with precision and recall on the persuasive class.

```bash
python evaluation/prediction/evaluate.py \
    --model <MODEL_OR_CKPT> \
    --data data/processed/test.jsonl
```

### Rationale Faithfulness

| Metric | Question it answers |
|---|---|
| **R-I Groundedness** | Are the visual claims in the rationale actually supported by the image? |
| **R-D Consistency** | Does the final decision agree with what the rationale argues? |
| **R-D Sensitivity** | If the visual evidence cited in the rationale is changed, does the decision change? |

**Sensitivity pipeline.** GPT-5 converts each rationale into image-editing instructions targeting the cited evidence, Qwen-Image-Edit produces the counterfactual image, and we check whether the probability of the original prediction drops.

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
  title   = {Can MLLMs Reason about Visual Persuasion?},
  author  = {Lee, Naeun and Kim, Hyunjong and Choi, Sunghwan and Kong, Injin and Jo, Yohan},
  journal = {arXiv preprint arXiv:2605.08965},
  year    = {2026}
}
```

## Acknowledgements

We thank the authors of the PVP dataset and the developers of the open-source models used in this work, including Qwen-Image-Edit.

## License

<!-- TODO: choose a license (e.g., MIT for code) -->
The code is released under the TODO License. Use of the PVP data is subject to its original license.
