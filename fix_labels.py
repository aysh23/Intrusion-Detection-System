"""
Fix label class names — rename 'pedestrian' to 'person'
Run this BEFORE copying the dataset into your main dataset folder
"""

import os
import yaml

DATASET_FOLDER = "peds"  # change this to your actual folder name

# ── Step 1: Fix data.yaml ──
yaml_path = os.path.join(DATASET_FOLDER, "data.yaml")
with open(yaml_path) as f:
    cfg = yaml.safe_load(f)

print(f"Before: {cfg['names']}")
cfg['names'] = ['person']  # rename to person
cfg['nc'] = 1

with open(yaml_path, 'w') as f:
    yaml.dump(cfg, f)
print(f"After:  {cfg['names']} ✓")

# ── Step 2: Fix all label .txt files ──
# YOLO label format: class_id x y w h
# If pedestrian was class 0, nothing changes
# If pedestrian was class 1 or higher, we fix it to 0

fixed = 0
for split in ['train', 'valid', 'test']:
    labels_dir = os.path.join(DATASET_FOLDER, split, 'labels')
    if not os.path.isdir(labels_dir):
        continue
    for fname in os.listdir(labels_dir):
        if not fname.endswith('.txt'):
            continue
        fpath = os.path.join(labels_dir, fname)
        with open(fpath) as f:
            lines = f.readlines()
        new_lines = []
        for line in lines:
            parts = line.strip().split()
            if not parts:
                continue
            parts[0] = '0'  # force class ID to 0 (person)
            new_lines.append(' '.join(parts))
        with open(fpath, 'w') as f:
            f.write('\n'.join(new_lines))
        fixed += 1

print(f"Fixed {fixed} label files ✓")
print("Done! Now copy this dataset into your main dataset folder.")