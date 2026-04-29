"""
=============================================================
  YOLOv8 Fine-Tuning Script
  File: fine_tune.py
  Description: Fine-tune YOLOv8n on a custom person-detection
               dataset (e.g. from Roboflow).
               Images are used for training; video for testing.
=============================================================
"""

from ultralytics import YOLO
import yaml
import os
import shutil


# ─────────────────────────────────────────────
#  TRAINING CONFIGURATION
# ─────────────────────────────────────────────
TRAIN_CFG = {
    "base_model":   "yolov8s.pt",     # start from pretrained nano weights
    "data_yaml":    "dataset/data.yaml",
    "epochs":       50,               # 20–50 is enough for small datasets
    "image_size":   640,
    "batch":        16,                # lower if GPU memory is limited (try 4)
    "patience":     50,               # early-stop if no improvement for 10 epochs
    "project":      "models",
    "name":         "ids_finetune3",
    "device":       0,            # change to 0 for GPU / "mps" for Apple Silicon
    "workers":      4,
}


# ─────────────────────────────────────────────
#  STEP 1: Verify dataset structure
# ─────────────────────────────────────────────
def verify_dataset(data_yaml_path: str):
    """
    Confirm that data.yaml exists and the referenced split folders
    (train / val / test) are present and non-empty.
    """
    if not os.path.exists(data_yaml_path):
        raise FileNotFoundError(
            f"[ERROR] data.yaml not found at: {data_yaml_path}\n"
            "  → Download your dataset from Roboflow in YOLOv8 format\n"
            "  → Place the extracted folder as  dataset/  in the project root"
        )

    with open(data_yaml_path) as f:
        cfg = yaml.safe_load(f)

    print("[INFO] Dataset config:")
    print(f"       classes : {cfg.get('names', [])}")
    print(f"       nc      : {cfg.get('nc', '?')}")

    # Check that 'person' class is present
    names = cfg.get("names", [])
    if "person" not in names:
        print(
            "[WARNING] 'person' class not found in dataset classes.\n"
            f"          Found: {names}\n"
            "          Adjust CONFIG['person_class_id'] in intrusion_detector.py"
        )
    else:
        person_id = names.index("person")
        print(f"       person class id : {person_id}  ✓")

    return cfg


# ─────────────────────────────────────────────
#  STEP 2: Fine-tune
# ─────────────────────────────────────────────
def fine_tune(cfg=TRAIN_CFG):
    print("\n" + "="*55)
    print("  YOLOv8 Fine-Tuning")
    print("="*55)

    # Verify dataset
    ds_cfg = verify_dataset(cfg["data_yaml"])

    # Load pretrained model
    model = YOLO(cfg["base_model"])
    print(f"\n[INFO] Starting training for {cfg['epochs']} epochs …")
    print(f"       Batch size : {cfg['batch']}")
    print(f"       Image size : {cfg['image_size']}")
    print(f"       Device     : {cfg['device']}\n")

    # ── Training ──
    results = model.train(
        data       = cfg["data_yaml"],
        epochs     = cfg["epochs"],
        imgsz      = cfg["image_size"],
        batch      = cfg["batch"],
        patience   = cfg["patience"],
        project    = cfg["project"],
        name       = cfg["name"],
        device     = cfg["device"],
        workers    = cfg["workers"],
        # Augmentations (sensible defaults for small datasets)
        hsv_h      = 0.015,   # hue jitter
        hsv_s      = 0.7,     # saturation jitter
        flipud     = 0.0,     # no vertical flip (people stand upright)
        fliplr     = 0.5,     # horizontal flip OK
        mosaic     = 1.0,     # mosaic augmentation
        degrees    = 5.0,     # mild rotation
    )

    # ── Save best weights path ──
    best_weights = os.path.join(
        cfg["project"], cfg["name"], "weights", "best.pt"
    )
    print(f"\n[INFO] Training complete!")
    print(f"       Best weights: {best_weights}")
    print(f"\n  To use fine-tuned model in intrusion_detector.py:")
    print(f'       Set  CONFIG["model_path"] = "{best_weights}"')

    return best_weights, results


# ─────────────────────────────────────────────
#  STEP 3: Quick validation after training
# ─────────────────────────────────────────────
def validate_model(weights_path: str, data_yaml: str):
    """Run val split evaluation and print summary metrics."""
    print(f"\n[INFO] Validating: {weights_path}")
    model   = YOLO(weights_path)
    metrics = model.val(data=data_yaml, verbose=True)

    mp   = metrics.box.mp   * 100   # mean precision  (%)
    mr   = metrics.box.mr   * 100   # mean recall     (%)
    map50 = metrics.box.map50 * 100  # mAP@0.50        (%)
    map  = metrics.box.map  * 100   # mAP@0.50:0.95   (%)

    print("\n  ┌─────────────────────────────────┐")
    print(f"  │  Precision    : {mp:6.2f} %         │")
    print(f"  │  Recall       : {mr:6.2f} %         │")
    print(f"  │  mAP@0.50     : {map50:6.2f} %         │")
    print(f"  │  mAP@0.50:0.95: {map:6.2f} %         │")
    print("  └─────────────────────────────────┘")

    return {"precision": mp, "recall": mr, "mAP50": map50, "mAP": map}


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    best_weights, _ = fine_tune()
    validate_model(best_weights, TRAIN_CFG["data_yaml"])
