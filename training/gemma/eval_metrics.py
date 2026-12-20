"""Prediction metrics for the Yes/No persuasiveness task.

Persuasive ("yes") is the positive class. Reports accuracy, balanced accuracy, and
precision / recall / F1 on the persuasive class.

Usage (from the repository root):
    python training/gemma/eval_metrics.py \
        --preds outputs/gemma_reasoning_sft/final/test_preds.jsonl \
        --data data/reasoning_sft/test.json
"""
import argparse
import csv
import json
import os
import re
from typing import Any, Dict, List, Tuple


def load_json_or_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        first = f.read(1)
        f.seek(0)
        if first == "[":
            return json.load(f)
        data = []
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # skip malformed lines
        return data


def clean_answer(text):
    """Map a raw model output (or gold answer) to "yes" / "no".

    Any output that does not contain "Yes" is counted as "no".
    """
    if not isinstance(text, str):
        return text
    text = text.replace("\n", " ").strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\bYou\b", "", text)
    text = re.sub(r"\b\d+\b", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return "yes" if "Yes" in text else "no"


def compute_metrics(preds: List[Dict[str, Any]],
                    data: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Score `preds` (records with `id` and `output`) against `data` (gold answer in the
    last conversation turn). Returns (report, errors)."""
    gt_by_key: Dict[str, Dict[str, Any]] = {}
    for ex in data:
        if "id" in ex:
            key = f"id:{ex['id']}"
        elif "image" in ex:
            key = f"img:{ex['image']}"
        else:
            continue
        gt_by_key[key] = {"id": ex.get("id"), "image": ex.get("image"),
                          "gt_label": clean_answer(ex["conversations"][-1]["value"])}

    pred_by_key: Dict[str, Dict[str, Any]] = {}
    for pr in preds:
        pred_by_key[f"id:{pr['id']}"] = {"id": pr.get("id"), "image": pr.get("image"),
                                         "pred_label": clean_answer(pr["output"]),
                                         "output": pr["output"]}

    total = correct_total = missing_pred = 0
    errors: List[Dict[str, Any]] = []
    confusion = {"yes": {"yes": 0, "no": 0, "unknown": 0},
                 "no": {"yes": 0, "no": 0, "unknown": 0}}
    tp = fp = tn = fn = 0

    for key, g in gt_by_key.items():
        gt_label = g["gt_label"]
        total += 1
        if key not in pred_by_key:
            missing_pred += 1
            errors.append({"id": g["id"], "image": g["image"], "gt_label": gt_label,
                           "pred_label": None, "match": False,
                           "reason": "missing_prediction", "output": None})
            continue

        p = pred_by_key[key]
        pred_label = p["pred_label"]
        gt_norm = gt_label if gt_label in {"yes", "no"} else "unknown"
        pred_norm = pred_label if pred_label in {"yes", "no"} else "unknown"
        if gt_norm in confusion:
            confusion[gt_norm][pred_norm] += 1

        if pred_label == gt_label:
            correct_total += 1
        else:
            errors.append({"id": g["id"], "image": g["image"], "gt_label": gt_label,
                           "pred_label": pred_label, "match": False, "output": p.get("output")})

        if gt_norm in {"yes", "no"} and pred_norm in {"yes", "no"}:
            if gt_norm == "yes":
                tp += pred_norm == "yes"
                fn += pred_norm == "no"
            else:
                fp += pred_norm == "yes"
                tn += pred_norm == "no"

    def safe_div(n, d):
        return n / d if d else 0.0

    parsed_total = tp + tn + fp + fn  # excludes unknown & missing
    precision_yes = safe_div(tp, tp + fp)
    recall_yes = safe_div(tp, tp + fn)
    f1_yes = safe_div(2 * precision_yes * recall_yes, precision_yes + recall_yes)
    specificity_no = safe_div(tn, tn + fp)

    report = {
        "total": total,
        "missing_predictions": missing_pred,
        "parsed_pred": parsed_total,
        "overall_accuracy": safe_div(correct_total, total),
        "parsed_accuracy": safe_div(tp + tn, parsed_total),
        "confusion": confusion,
        "metrics": {
            "precision_yes": precision_yes,
            "recall_yes": recall_yes,
            "f1_yes": f1_yes,
            "specificity_no": specificity_no,
            "balanced_accuracy": (recall_yes + specificity_no) / 2,
            "fp_rate": safe_div(fp, fp + tn),
            "fn_rate": safe_div(fn, fn + tp),
            "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        },
    }
    return report, errors


def write_errors_csv(errors: List[Dict[str, Any]], path: str) -> None:
    if not errors:
        return
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["id", "image", "gt_label", "pred_label", "match", "reason", "output"])
        writer.writeheader()
        writer.writerows(errors)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True, help="Predictions (.jsonl or .json) from inference.py")
    ap.add_argument("--data", required=True, help="Gold data (.json array or .jsonl)")
    ap.add_argument("--save-json", default=None, help="Metrics JSON (default: <preds>.metrics.json)")
    ap.add_argument("--save-csv", default=None, help="CSV of errors (default: <preds>.errors.csv)")
    args = ap.parse_args()

    report, errors = compute_metrics(load_json_or_jsonl(args.preds), load_json_or_jsonl(args.data))
    print(json.dumps(report, indent=2))

    base = os.path.splitext(args.preds)[0]
    with open(args.save_json or f"{base}.metrics.json", "w") as f:
        json.dump(report, f, indent=2)
    write_errors_csv(errors, args.save_csv or f"{base}.errors.csv")


if __name__ == "__main__":
    main()
