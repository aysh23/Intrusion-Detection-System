#!/bin/bash
# Build script for Render deployment

echo "Installing Python dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

echo "Setting up YOLO models..."
python << 'EOF'
from ultralytics import YOLO
import os

models = ['yolov8n.pt', 'yolov8s.pt']

for model_name in models:
    if not os.path.exists(model_name):
        print(f"Downloading {model_name}...")
        try:
            YOLO(model_name)
            print(f"✓ {model_name} downloaded successfully")
        except Exception as e:
            print(f"✗ Failed to download {model_name}: {e}")
    else:
        print(f"✓ {model_name} already exists")

print("\nBuild completed!")
EOF
