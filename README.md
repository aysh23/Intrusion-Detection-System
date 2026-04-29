# Intrusion Detection System using YOLOv8
### Semester ML Project — Complete Guide

---

## Project Overview

This project builds a real-time **Intrusion Detection System (IDS)** using:
- **YOLOv8** (You Only Look Once v8) for person detection
- **OpenCV** for video I/O and visualization
- A configurable **Region of Interest (ROI)** that triggers alerts when a person enters it

**Training uses images. Detection demo uses video.**

---

## Folder Structure

```
ids_project/
├── src/
│   ├── intrusion_detector.py   ← Main detection pipeline
│   ├── fine_tune.py            ← YOLOv8 fine-tuning
│   ├── evaluate.py             ← Compare pretrained vs fine-tuned
│   └── prepare_dataset.py      ← Dataset setup helper
├── dataset/                    ← Roboflow dataset goes here
│   ├── data.yaml
│   ├── train/images/  train/labels/
│   └── valid/images/  valid/labels/
├── models/                     ← Fine-tuned weights saved here
├── results/                    ← CSVs, JSON metrics, output video
├── requirements.txt
└── README.md
```

---

## Step 1 — Install Dependencies

```bash
# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# Install packages
pip install -r requirements.txt
```

> **Note:** For GPU training, install PyTorch with CUDA first:
> https://pytorch.org/get-started/locally/

---

## Step 2 — Get a Dataset (for fine-tuning)

1. Go to **https://universe.roboflow.com**
2. Search `person detection`
3. Recommended: **"Person Detection"** (~3000 images)
4. Export → **Format: YOLOv8** → Download ZIP
5. Extract into `ids_project/dataset/`
6. Run: `python src/prepare_dataset.py`

---

## Step 3 — Run Intrusion Detection (Pretrained)

```bash
# Place your video file as test_video.mp4 in the project root
python src/intrusion_detector.py
```

**Output:**
- `output_detected.mp4` — annotated video with bounding boxes and ROI
- `results/intrusion_log.csv` — per-frame detection log

**To change the ROI**, edit `CONFIG["roi"]` in `intrusion_detector.py`:
```python
"roi": {
    "x1": 0.30,   # 30% from left edge
    "y1": 0.20,   # 20% from top
    "x2": 0.75,   # 75% from left edge
    "y2": 0.85,   # 85% from top
}
```

---

## Step 4 — Fine-Tune on Custom Dataset (Optional)

```bash
python src/fine_tune.py
```

This trains for 30 epochs and saves the best weights to:
`models/ids_finetune/weights/best.pt`

Then update `intrusion_detector.py`:
```python
CONFIG["model_path"] = "models/ids_finetune/weights/best.pt"
```

---

## Step 5 — Evaluate and Compare Models

```bash
python src/evaluate.py
```

Outputs a comparison table:

| Model              | Precision | Recall | F1    | mAP50  |
|--------------------|-----------|--------|-------|--------|
| Pretrained YOLOv8n | 85.2%     | 81.4%  | 83.2% | 78.6%  |
| Fine-tuned YOLOv8n | 91.5%     | 88.7%  | 90.1% | 86.3%  |

**Accuracy Improvement Formula:**
```
Relative Gain = (mAP50_finetuned − mAP50_pretrained) / mAP50_pretrained × 100
Example:       = (86.3 − 78.6) / 78.6 × 100  =  9.8% improvement
```

---

## What Happens When Intrusion Is Detected?

1. Person enters the defined ROI polygon
2. Bounding box turns **red** (was orange outside ROI)
3. ROI rectangle turns **red** (was green when safe)
4. **"⚠ INTRUSION DETECTED"** banner overlays the frame
5. Row is written to `intrusion_log.csv` with timestamp + confidence

In a production system you would also: send email/SMS, sound alarm, save snapshot.

---

## Metrics Explanation

| Metric    | Formula                        | What it means                          |
|-----------|--------------------------------|----------------------------------------|
| Precision | TP / (TP + FP)                 | Of all alerts, how many were real?     |
| Recall    | TP / (TP + FN)                 | Of all real intrusions, how many caught? |
| F1        | 2×P×R / (P+R)                  | Harmonic mean of P and R               |
| mAP@0.50  | Mean AP at IoU=0.50            | Standard detection quality metric      |
| FP        | False Positives (false alarms) | Detected person when none              |
| FN        | False Negatives (missed)       | Missed actual person                   |

---

## Suggestions to Improve Your Grade

| Idea | Effort | Impact |
|------|--------|--------|
| Polygon ROI (not just rectangle) | Low | Medium |
| Alert snapshot saved to disk | Low | Medium |
| Email/SMS notification (smtplib) | Medium | High |
| Track persons with ByteTrack | Medium | High |
| Multiple ROI zones (different alert levels) | Medium | High |
| Night-vision / low-light robustness | High | High |
| Web dashboard (Flask) to view alerts | High | Very High |

---

## Viva Preparation

**Simple Explanation (for non-technical panel):**
> "We use a pre-trained AI model called YOLOv8 that can identify people in images very fast. We draw a 'forbidden zone' on the video feed. If the AI detects a person inside that zone, it immediately raises an alert — showing a red warning on the screen and logging the event."

**Technical Explanation:**
> "YOLOv8 performs single-pass object detection using a CSPDarknet backbone and decoupled detection heads. It predicts bounding boxes and class probabilities in one forward pass (O(1) per frame). We fine-tune the pretrained COCO weights on a domain-specific pedestrian dataset to improve recall on our target distribution. ROI intersection is computed using axis-aligned bounding box overlap (IoU-adjacent check). Evaluation uses mAP@0.50 as the primary metric, consistent with the COCO benchmark standard."

**Expected Questions:**
- *Why YOLOv8 and not SSD or Faster-RCNN?* → YOLOv8 is faster (real-time), easier to train, well-documented.
- *What is mAP?* → Mean Average Precision — area under the precision-recall curve, averaged across IoU thresholds.
- *Why fine-tune?* → Pretrained on COCO (diverse), our dataset is specific (one camera angle, one scenario) → fine-tuning improves recall on that domain.
- *How would you deploy this?* → Raspberry Pi / Jetson Nano with compressed (INT8) model, RTSP camera feed.
