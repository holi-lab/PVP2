"""Two-turn inference for Gemma-3 (base model or a LoRA adapter).

Turn 1: image + conversations[0]              -> generated rationale
Turn 2: + rationale + conversations[2]         -> Yes / No
P(Yes) and P(No) are read from the first generated token of turn 2.

Output: one JSON line per example with fields
    id, image, prompt, reason, output, yes_probs, no_probs

`predict()` is also used by train_reasoning_sft.py for per-epoch validation.

Usage (from the repository root):
    python training/gemma/inference.py \
        --model-path outputs/gemma_reasoning_sft/final/adapter \
        --data-path data/reasoning_sft/test.json \
        --save-path outputs/gemma_reasoning_sft/final/test_preds.jsonl
"""
import argparse
import json
import os
import re

import torch
from PIL import Image
from transformers import (AutoProcessor, Gemma3ForConditionalGeneration, LogitsProcessor,
                          LogitsProcessorList)

YES_ID, NO_ID = 10784, 3771  # Gemma-3 token ids for "Yes" / "No"


def user_msg(text, with_image=False):
    content = [{"type": "text", "text": text}]
    if with_image:
        content.insert(0, {"type": "image"})
    return {"role": "user", "content": content}


class FirstStepYesNo(LogitsProcessor):
    """Record softmax probs of Yes/No at the first generated token (avoids output_scores,
    which keeps full-vocab float32 logits for every step)."""

    def __init__(self):
        self.probs = None

    def __call__(self, input_ids, scores):
        if self.probs is None:
            self.probs = scores.float().softmax(dim=-1)[:, [YES_ID, NO_ID]].cpu()
        return scores


def _generate(model, processor, msgs_list, images, max_new_tokens, temperature):
    texts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
             for m in msgs_list]
    enc = processor(text=texts, images=[[im] for im in images], padding=True,
                    return_tensors="pt").to(model.device)
    enc["pixel_values"] = enc["pixel_values"].to(torch.bfloat16)
    rec = FirstStepYesNo()
    with torch.inference_mode():
        seqs = model.generate(**enc, max_new_tokens=max_new_tokens, use_cache=True,
                              do_sample=temperature > 0,
                              temperature=temperature if temperature > 0 else None,
                              top_p=None, top_k=None, logits_processor=LogitsProcessorList([rec]))
    gen = seqs[:, enc["input_ids"].shape[1]:]
    texts = processor.batch_decode(gen, skip_special_tokens=True)
    return [t.strip() for t in texts], rec.probs  # probs: [B, 2] = (yes, no)


def predict(model, processor, data, image_folder, batch_size=16, max_new_tokens=512,
            temperature=0.0, save_path=None, log_every=True):
    """Run two-turn inference on `data`; returns a list of result dicts
    (also appended to `save_path` as JSON lines, if given)."""
    old_side = processor.tokenizer.padding_side
    processor.tokenizer.padding_side = "left"
    results = []
    try:
        for s in range(0, len(data), batch_size):
            batch = data[s:s + batch_size]
            images = [Image.open(os.path.join(image_folder, d["image"])).convert("RGB")
                      for d in batch]
            qs = [re.sub(r"^\s*<image>\s*\n?", "", d["conversations"][0]["value"]).strip()
                  for d in batch]

            msgs1 = [[user_msg(q, with_image=True)] for q in qs]
            reasons, _ = _generate(model, processor, msgs1, images, max_new_tokens, temperature)

            msgs2 = [[user_msg(q, with_image=True),
                      {"role": "assistant", "content": [{"type": "text", "text": r}]},
                      user_msg(d["conversations"][2]["value"])]
                     for q, r, d in zip(qs, reasons, batch)]
            answers, probs0 = _generate(model, processor, msgs2, images, max_new_tokens,
                                        temperature)

            recs = [{"id": d["id"], "image": d["image"], "prompt": qs[i],
                     "reason": reasons[i], "output": answers[i],
                     "yes_probs": probs0[i, 0].item(), "no_probs": probs0[i, 1].item()}
                    for i, d in enumerate(batch)]
            results.extend(recs)
            if save_path:
                with open(save_path, "a", encoding="utf-8") as wf:
                    for r in recs:
                        wf.write(json.dumps(r, ensure_ascii=False) + "\n")
            if log_every:
                print(f"[infer {s + len(batch)}/{len(data)}]", flush=True)
    finally:
        processor.tokenizer.padding_side = old_side
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True, help="LoRA adapter dir, or 'base'")
    ap.add_argument("--model-base", default="google/gemma-3-4b-it")
    ap.add_argument("--image-folder", default="data/images")
    ap.add_argument("--data-path", required=True)
    ap.add_argument("--save-path", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    args = ap.parse_args()

    processor = AutoProcessor.from_pretrained(args.model_base)
    model = Gemma3ForConditionalGeneration.from_pretrained(
        args.model_base, torch_dtype=torch.bfloat16, attn_implementation="eager").cuda()
    if args.model_path != "base":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.model_path).merge_and_unload()
    model.eval()

    with open(args.data_path) as f:
        data = json.load(f)
    done = set()
    if os.path.exists(args.save_path):  # resume
        with open(args.save_path) as f:
            done = {json.loads(l)["id"] for l in f if l.strip()}
    else:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_path)), exist_ok=True)
    data = [d for d in data if d["id"] not in done]
    predict(model, processor, data, args.image_folder, args.batch_size,
            args.max_new_tokens, args.temperature, save_path=args.save_path)


if __name__ == "__main__":
    main()
