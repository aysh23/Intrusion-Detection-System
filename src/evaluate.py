"""
=============================================================
  Model Evaluation & Comparison Script
  File: evaluate.py
  Description: Compare pretrained YOLOv8 vs fine-tuned model.
               Computes Precision, Recall, mAP, False Positives,
               Missed Detections, and prints a results table.
=============================================================
"""

import os
import cv2
import numpy as np
from ultralytics import YOLO
import json
from datetime import datetime


# ─────────────────────────────────────────────
#  MODELS TO COMPARE
# ─────────────────────────────────────────────
MODELS = {
    "Pretrained YOLOv8n": "yolov8n.pt",
    # Un-comment after fine-tuning:
    "Fine-tuned YOLOv8n": "runs/detect/models/ids_finetune32/weights/best.pt",
}

DATA_YAML        = "dataset/data.yaml"
CONFIDENCE_THRES = 0.40
PERSON_CLASS_ID  = 0
OUTPUT_JSON      = "results/evaluation_results.json"


# ─────────────────────────────────────────────
#  EVALUATE one model on the dataset val split
# ─────────────────────────────────────────────
def evaluate_on_dataset(model_name: str, weights_path: str) -> dict:
    """
    Run YOLO .val() on the val split and return a metrics dict.
    """
    print(f"\n[EVAL] {model_name}")
    print(f"       weights : {weights_path}")

    model   = YOLO(weights_path)
    metrics = model.val(
        data    = DATA_YAML,
        conf    = CONFIDENCE_THRES,
        verbose = False
    )

    # Extract per-class stats for class 0 (person) if multi-class dataset
    precision = float(metrics.box.mp)   * 100
    recall    = float(metrics.box.mr)   * 100
    map50     = float(metrics.box.map50) * 100
    map_all   = float(metrics.box.map)   * 100

    # Derived metrics
    # F1 = harmonic mean of precision and recall
    f1 = (2 * precision * recall / (precision + recall + 1e-9))

    return {
        "model":     model_name,
        "weights":   weights_path,
        "precision": round(precision, 2),
        "recall":    round(recall, 2),
        "f1":        round(f1, 2),
        "mAP50":     round(map50, 2),
        "mAP_5095":  round(map_all, 2),
    }


# ─────────────────────────────────────────────
#  EVALUATE on a raw image folder (no labels)
#  → counts detections (useful for demo video)
# ─────────────────────────────────────────────
def evaluate_on_images(model_name: str, weights_path: str,
                       images_dir: str, ground_truth_count: int) -> dict:
    """
    For each image, count detected persons.
    Compare total detections vs ground-truth count to estimate:
      - True Positives (TP)
      - False Positives (FP)
      - Missed Detections / False Negatives (FN)
    """
    model = YOLO(weights_path)
    img_exts = {".jpg", ".jpeg", ".png", ".bmp"}

    image_files = [
        os.path.join(images_dir, f)
        for f in os.listdir(images_dir)
        if os.path.splitext(f)[1].lower() in img_exts
    ]

    if not image_files:
        print(f"[WARN] No images found in {images_dir}")
        return {}

    tp_total, fp_total, fn_total = 0, 0, 0

    for img_path in image_files:
        img = cv2.imread(img_path)
        if img is None:
            continue

        results = model(img, verbose=False)[0]
        persons = [
            b for b in results.boxes
            if int(b.cls[0]) == PERSON_CLASS_ID
            and float(b.conf[0]) >= CONFIDENCE_THRES
        ]
        detected = len(persons)

        # Per-image: assume each image has `ground_truth_count` persons
        tp = min(detected, ground_truth_count)
        fp = max(0, detected - ground_truth_count)
        fn = max(0, ground_truth_count - detected)

        tp_total += tp
        fp_total += fp
        fn_total += fn

    precision = tp_total / (tp_total + fp_total + 1e-9) * 100
    recall    = tp_total / (tp_total + fn_total + 1e-9) * 100
    f1        = 2 * precision * recall / (precision + recall + 1e-9)
    accuracy  = tp_total / (tp_total + fp_total + fn_total + 1e-9) * 100

    return {
        "model":              model_name,
        "total_images":       len(image_files),
        "TP":                 tp_total,
        "FP (false alarms)":  fp_total,
        "FN (missed)":        fn_total,
        "precision_%":        round(precision, 2),
        "recall_%":           round(recall, 2),
        "f1_%":               round(f1, 2),
        "accuracy_%":         round(accuracy, 2),
    }


# ─────────────────────────────────────────────
#  PRINT RESULTS TABLE (ASCII)
# ─────────────────────────────────────────────
def print_results_table(results: list[dict]):
    """Pretty-print a comparison table to the terminal."""
    if not results:
        return

    headers = list(results[0].keys())
    col_w = [max(len(str(r.get(h, ""))) for r in results + [{"":h}])
             for h in headers]
    col_w = [max(c, len(h)) + 2 for c, h in zip(col_w, headers)]

    def row_str(vals):
        return " | ".join(str(v).ljust(w) for v, w in zip(vals, col_w))

    sep = "-+-".join("-" * w for w in col_w)

    print("\n" + "="*70)
    print("  EVALUATION RESULTS TABLE")
    print("="*70)
    print(row_str(headers))
    print(sep)
    for r in results:
        print(row_str([r.get(h, "-") for h in headers]))
    print("="*70)


# ─────────────────────────────────────────────
#  ACCURACY IMPROVEMENT CALCULATION
# ─────────────────────────────────────────────
def compute_improvement(pretrained: dict, finetuned: dict):
    """
    Print how much the fine-tuned model improved over pretrained.
    Uses mAP50 as the primary metric (standard in object detection).
    """
    metrics = ["precision", "recall", "f1", "mAP50", "mAP_5095"]
    print("\n" + "="*55)
    print("  ACCURACY IMPROVEMENT ANALYSIS")
    print("="*55)
    print(f"  {'Metric':<16} {'Pretrained':>12} {'Fine-tuned':>12} {'Δ Gain':>10}")
    print("  " + "-"*50)
    for m in metrics:
        pre = pretrained.get(m, 0)
        ft  = finetuned.get(m, 0)
        delta = ft - pre
        arrow = "▲" if delta >= 0 else "▼"
        print(f"  {m:<16} {pre:>11.2f}% {ft:>11.2f}%  {arrow}{abs(delta):.2f}%")

    map_pre = pretrained.get("mAP50", 0)
    map_ft  = finetuned.get("mAP50", 0)
    if map_pre > 0:
        rel_gain = (map_ft - map_pre) / map_pre * 100
        print(f"\n  Relative mAP50 gain : {rel_gain:+.1f}%")
        print(f"\n  Interpretation:")
        if rel_gain >= 5:
            print(f"  ✓ Fine-tuning improved mAP50 by {rel_gain:.1f}% — "
                  f"domain adaptation was effective.")
        else:
            print(f"  ~ Improvement was {rel_gain:.1f}% — the pretrained model was "
                  f"already strong, or more epochs / data could help.")
    print("="*55)


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
def run_evaluation():
    os.makedirs("results", exist_ok=True)
    all_results = []

    for name, weights in MODELS.items():
        if not os.path.exists(weights):
            print(f"[SKIP] Weights not found: {weights}")
            continue

        if os.path.exists(DATA_YAML):
            # Full dataset evaluation
            res = evaluate_on_dataset(name, weights)
        else:
            # Fallback: image-folder evaluation
            print("[INFO] data.yaml not found — using image-folder fallback")
            res = evaluate_on_images(
                name, weights,
                images_dir="dataset/images/val",
                ground_truth_count=1      # assume 1 person per image
            )

        all_results.append(res)

    # Print table
    print_results_table(all_results)

    # Improvement analysis (if both models present)
    if len(all_results) == 2:
        compute_improvement(all_results[0], all_results[1])

    # Save JSON
    with open(OUTPUT_JSON, "w") as f:
        json.dump({
            "evaluated_at": datetime.now().isoformat(),
            "results": all_results
        }, f, indent=2)
    print(f"\n[INFO] Results saved to {OUTPUT_JSON}")


if __name__ == "__main__":
    run_evaluation()
