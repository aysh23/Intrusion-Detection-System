"""
=============================================================
  Dataset Preparation Helper
  File: prepare_dataset.py
  Description: Helps you set up a Roboflow dataset for
               YOLOv8 fine-tuning. Creates data.yaml if missing.
=============================================================

QUICK START (Roboflow):
  1. Go to https://roboflow.com and create a free account
  2. Search for "person detection" or "pedestrian" in Universe
  3. Recommended datasets:
       • "Person Detection" by Joseph Redmon (≈3 000 images)
       • "People Detection" by OAK-D (≈1 500 images)
       • "Pedestrian Detection" (various — filter by YOLOv8 format)
  4. Click Export → Format: YOLOv8  → Download ZIP
  5. Extract into   project_root/dataset/
  6. Run this script to verify structure

FOLDER STRUCTURE EXPECTED:
  dataset/
  ├── data.yaml
  ├── train/
  │   ├── images/    (*.jpg / *.png)
  │   └── labels/    (*.txt — YOLO format)
  ├── valid/
  │   ├── images/
  │   └── labels/
  └── test/          (optional)
      ├── images/
      └── labels/
"""

import os
import yaml
import shutil
import random
from pathlib import Path


# ─────────────────────────────────────────────
#  GENERATE a minimal data.yaml
# ─────────────────────────────────────────────
def create_data_yaml(dataset_root: str = "dataset",
                     class_names: list = None):
    """
    Auto-generate data.yaml pointing to the correct split folders.
    Call this if Roboflow export didn't include data.yaml,
    or if paths need updating.
    """
    if class_names is None:
        class_names = ["person"]

    abs_root = str(Path(dataset_root).resolve())

    cfg = {
        "path":  abs_root,
        "train": "train/images",
        "val":   "valid/images",
        "test":  "test/images",
        "nc":    len(class_names),
        "names": class_names,
    }

    out_path = os.path.join(dataset_root, "data.yaml")
    with open(out_path, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)

    print(f"[INFO] data.yaml written to {out_path}")
    return out_path


# ─────────────────────────────────────────────
#  VERIFY dataset structure
# ─────────────────────────────────────────────
def verify_structure(dataset_root: str = "dataset"):
    """Count images + labels per split and report any issues."""
    splits = ["train", "valid", "test"]
    print("\n  Dataset Verification")
    print("  " + "-"*40)

    for split in splits:
        img_dir = os.path.join(dataset_root, split, "images")
        lbl_dir = os.path.join(dataset_root, split, "labels")

        if not os.path.isdir(img_dir):
            print(f"  [{split:6}] ✗  images folder not found: {img_dir}")
            continue

        imgs = [f for f in os.listdir(img_dir)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        lbls = [f for f in os.listdir(lbl_dir)
                if f.endswith(".txt")] if os.path.isdir(lbl_dir) else []

        status = "✓" if imgs else "✗"
        print(f"  [{split:6}] {status}  images: {len(imgs):4d}  |  labels: {len(lbls):4d}")


# ─────────────────────────────────────────────
#  SPLIT a flat folder of images+labels
#  into train / valid (80/20)
# ─────────────────────────────────────────────
def split_dataset(source_images: str, source_labels: str,
                  output_root: str = "dataset",
                  train_ratio: float = 0.80,
                  seed: int = 42):
    """
    If you collected your own images without a train/val split,
    this helper creates the standard folder layout automatically.
    """
    random.seed(seed)

    images = sorted([
        f for f in os.listdir(source_images)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])
    random.shuffle(images)

    split_idx = int(len(images) * train_ratio)
    splits = {
        "train": images[:split_idx],
        "valid": images[split_idx:],
    }

    for split_name, files in splits.items():
        for subdir in ("images", "labels"):
            os.makedirs(os.path.join(output_root, split_name, subdir),
                        exist_ok=True)

        for img_name in files:
            stem = Path(img_name).stem
            # Copy image
            shutil.copy(
                os.path.join(source_images, img_name),
                os.path.join(output_root, split_name, "images", img_name)
            )
            # Copy label if it exists
            lbl_name = stem + ".txt"
            lbl_src  = os.path.join(source_labels, lbl_name)
            if os.path.exists(lbl_src):
                shutil.copy(
                    lbl_src,
                    os.path.join(output_root, split_name, "labels", lbl_name)
                )

        print(f"  [{split_name}] {len(files)} samples copied")

    return create_data_yaml(output_root)


# ─────────────────────────────────────────────
#  PRINT Roboflow download instructions
# ─────────────────────────────────────────────
def print_roboflow_instructions():
    instructions = """
╔══════════════════════════════════════════════════════════╗
║      HOW TO GET A DATASET FROM ROBOFLOW                  ║
╠══════════════════════════════════════════════════════════╣
║  1.  Go to  https://universe.roboflow.com                ║
║                                                          ║
║  2.  Search: "person detection"  or  "pedestrian"        ║
║                                                          ║
║  3.  RECOMMENDED (free, small, high quality):            ║
║      • "Person Detection" — ~3000 images                 ║
║        roboflow.com/universe/projects/person-detection-9  ║
║      • "People Detection" — ~1200 images                 ║
║        roboflow.com/universe/projects/people-detection-o6mgj ║
║                                                          ║
║  4.  Click  "Download Dataset"                           ║
║      → Format: YOLOv8                                    ║
║      → Show download code → copy the pip install block   ║
║                                                          ║
║  5.  Run the Roboflow snippet in terminal OR             ║
║      manually extract ZIP into:  project_root/dataset/   ║
║                                                          ║
║  6.  Run:  python src/prepare_dataset.py                 ║
╚══════════════════════════════════════════════════════════╝
"""
    print(instructions)


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print_roboflow_instructions()

    if os.path.isdir("dataset"):
        # Fix data.yaml paths (Roboflow sometimes uses relative paths
        # that break when running from a different working directory)
        create_data_yaml("dataset", class_names=["person"])
        verify_structure("dataset")
    else:
        print("[INFO] No 'dataset' folder found yet.")
        print("       Download from Roboflow and extract here first.")
