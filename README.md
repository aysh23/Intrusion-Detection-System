# Intrusion Detection System

An AI-powered real-time intrusion detection system built using YOLOv8, OpenCV, and Flask.
This system detects human presence in restricted zones and triggers alerts using a configurable Region of Interest (ROI).

##  Overview

Unauthorized access to restricted areas is a major security concern. This project provides a deep learning-based surveillance solution that:

- Detects humans in video streams
- Allows users to define restricted zones (ROI)
- Triggers alerts when intrusion occurs
- Provides a web interface for monitoring

The system is optimized for real-time performance and high detection accuracy.

##  Features

- YOLOv8-based Person Detection
- Custom ROI (Restricted Zone) Selection
- Real-Time Intrusion Alerts
- Fine-tuned Model for High Accuracy
- Flask Web Dashboard
- Video Upload & Live Monitoring
- Performance Evaluation Metrics (mAP, Precision, Recall)

## Tech Stack

- Deep Learning: YOLOv8 (Ultralytics)
- Computer Vision: OpenCV
- Backend: Flask
- Dataset: Roboflow (merged datasets)
- Hardware Used: NVIDIA RTX 4050 GPU

## System Architecture

1. Video Input (Camera / Upload)
2. Frame Extraction (OpenCV)
3. Person Detection (YOLOv8)
4. ROI Overlap Check
5. Intrusion Alert Trigger
6. Output Visualization

## Dataset

- Combined 3 Roboflow datasets
- Total images: 9,622
- Training images: 8,160
- Focus: Person detection in surveillance scenarios

##  Model Details

| Model | Dataset Size | mAP@50 | Recall | Precision |
|------|------------|--------|--------|-----------|
| Pretrained YOLOv8n | COCO | 67.57% | 48.81% | 82.77% |
| Fine-tuned v2 | 2,400 | 79.35% | 69.12% | 82.64% |
| Fine-tuned v3 (Final) | 8,160 | 85.37% | 78.30% | 87.77% |

Achieved +26.33% improvement over baseline.

##  Methodology

- Used YOLOv8n → YOLOv8s upgrade
- Applied data augmentation
- Merged multiple datasets for diversity
- ROI-based intrusion detection using AABB overlap logic
- Real-time inference on GPU

##  Installation

```bash
git clone https://github.com/your-username/RAIDS.git
cd RAIDS

python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows

pip install -r requirements.txt
```

## ▶ Usage

```bash
python app.py
```

- Upload video OR use webcam
- Select ROI on interface
- Start detection
- Monitor intrusion alerts in real-time

##  Key Insights

- Dataset size significantly improves accuracy
- YOLOv8s performs better than YOLOv8n
- High recall is critical for security systems
- Domain-specific fine-tuning boosts performance

##  Future Improvements

- Multi-object tracking (ByteTrack)
- Polygon-based ROI detection
- Edge deployment (Jetson Nano)
- Behavior anomaly detection (pose estimation)

##  Author

Ayush Singh  
B.Tech CSE (2025–26)  
Roll No: S24CSEU2283  

##  Contribute

Feel free to fork, improve, and raise PRs!

##  License

This project is for academic and research purposes.
