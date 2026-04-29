"""
=============================================================
  Intrusion Detection System using YOLOv8
  File: intrusion_detector.py
  Description: Main detection module — loads model, processes
               video, detects persons inside ROI, alerts on intrusion.
=============================================================
"""

import cv2
import numpy as np
from ultralytics import YOLO
import time
import csv
import os
from datetime import datetime


# ─────────────────────────────────────────────
#  CONFIGURATION  (edit these as needed)
# ─────────────────────────────────────────────
CONFIG = {
    "model_path":       "yolov8n.pt",          # pretrained or fine-tuned weights
    "video_path":       "test_video.mp4",       # input video file
    "output_path":      "output_detected.mp4",  # annotated output video
    "confidence":       0.40,                   # detection confidence threshold
    "person_class_id":  0,                      # COCO class 0 = person
    "log_csv":          "results/intrusion_log.csv",

    # ROI corners — (x1, y1) top-left  |  (x2, y2) bottom-right
    # These are FRACTIONS of frame width/height (0.0 – 1.0),
    # so they work regardless of video resolution.
    "roi": {
        "x1": 0.30,
        "y1": 0.21,
        "x2": 0.60,
        "y2": 0.69,
    },
}


# ─────────────────────────────────────────────
#  HELPER: convert fraction-ROI → pixel coords
# ─────────────────────────────────────────────
def get_pixel_roi(frame_w, frame_h, roi_cfg):
    """Return (x1, y1, x2, y2) in pixel coordinates."""
    x1 = int(roi_cfg["x1"] * frame_w)
    y1 = int(roi_cfg["y1"] * frame_h)
    x2 = int(roi_cfg["x2"] * frame_w)
    y2 = int(roi_cfg["y2"] * frame_h)
    return x1, y1, x2, y2


# ─────────────────────────────────────────────
#  HELPER: check if bounding-box overlaps ROI
# ─────────────────────────────────────────────
def is_inside_roi(box_coords, roi_coords):
    """
    box_coords : (bx1, by1, bx2, by2) — person bounding box
    roi_coords : (rx1, ry1, rx2, ry2) — region of interest
    Returns True if ANY part of the box overlaps the ROI.
    """
    bx1, by1, bx2, by2 = box_coords
    rx1, ry1, rx2, ry2 = roi_coords

    # No overlap if one rect is completely outside the other
    if bx2 < rx1 or bx1 > rx2:
        return False
    if by2 < ry1 or by1 > ry2:
        return False
    return True


# ─────────────────────────────────────────────
#  HELPER: draw fancy alert banner on frame
# ─────────────────────────────────────────────
def draw_alert(frame, message="⚠ INTRUSION DETECTED"):
    """Overlay a red alert banner at the top of the frame."""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 60), (0, 0, 200), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    cv2.putText(
        frame, message,
        (20, 42), cv2.FONT_HERSHEY_DUPLEX,
        1.1, (255, 255, 255), 2, cv2.LINE_AA
    )


# ─────────────────────────────────────────────
#  CORE: run detection on a single frame
# ─────────────────────────────────────────────
def process_frame(frame, model, roi_px, cfg):
    """
    Run YOLOv8 inference on one frame.
    Returns:
        annotated_frame : frame with bounding boxes + ROI drawn
        intrusion       : True if any person is inside the ROI
        detections      : list of dicts with box info
    """
    results = model(frame, verbose=False)[0]  # single-image inference
    intrusion = False
    detections = []

    rx1, ry1, rx2, ry2 = roi_px

    # Draw ROI rectangle (green when safe, red when triggered)
    roi_color = (0, 255, 0)  # default green

    for box in results.boxes:
        cls_id = int(box.cls[0])
        conf   = float(box.conf[0])

        # ── Only process "person" class ──
        if cls_id != cfg["person_class_id"]:
            continue
        if conf < cfg["confidence"]:
            continue

        bx1, by1, bx2, by2 = map(int, box.xyxy[0])
        in_roi = is_inside_roi((bx1, by1, bx2, by2), roi_px)

        if in_roi:
            intrusion = True
            roi_color = (0, 0, 255)          # turn ROI red
            box_color = (0, 0, 255)          # red box for intruder
            label = f"INTRUDER {conf:.2f}"
        else:
            box_color = (255, 165, 0)        # orange box for detected person outside
            label = f"Person {conf:.2f}"

        # Draw bounding box + label
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), box_color, 2)
        cv2.putText(
            frame, label,
            (bx1, by1 - 8), cv2.FONT_HERSHEY_SIMPLEX,
            0.55, box_color, 2, cv2.LINE_AA
        )

        detections.append({
            "conf": conf, "box": (bx1, by1, bx2, by2), "in_roi": in_roi
        })

    # Draw ROI boundary
    cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), roi_color, 2)
    cv2.putText(
        frame, "ROI",
        (rx1 + 6, ry1 + 22), cv2.FONT_HERSHEY_SIMPLEX,
        0.7, roi_color, 2, cv2.LINE_AA
    )

    # Alert banner
    if intrusion:
        draw_alert(frame)

    return frame, intrusion, detections


# ─────────────────────────────────────────────
#  MAIN: run full video pipeline
# ─────────────────────────────────────────────
def run_detection(cfg=CONFIG):
    print("\n" + "="*55)
    print("  YOLOv8 Intrusion Detection System")
    print("="*55)

    # ── Load model ──
    print(f"[INFO] Loading model: {cfg['model_path']}")
    model = YOLO(cfg["model_path"])

    # ── Open video ──
    cap = cv2.VideoCapture(cfg["video_path"])
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {cfg['video_path']}")

    frame_w  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps      = cap.get(cv2.CAP_PROP_FPS) or 25
    total_fr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"[INFO] Video: {frame_w}x{frame_h} @ {fps:.1f} fps | {total_fr} frames")

    # ── ROI in pixels ──
    roi_px = get_pixel_roi(frame_w, frame_h, cfg["roi"])
    print(f"[INFO] ROI (pixels): {roi_px}")

    # ── Video writer ──
    os.makedirs("results", exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(cfg["output_path"], fourcc, fps, (frame_w, frame_h))

    # ── CSV log ──
    csv_file = open(cfg["log_csv"], "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["frame", "timestamp_s", "persons_detected",
                         "intrusion", "confidences"])

    # ── Stats counters ──
    frame_idx         = 0
    intrusion_frames  = 0
    total_detections  = 0
    t_start           = time.time()

    print("[INFO] Processing video …\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        timestamp  = frame_idx / fps

        # Run detector on this frame
        annotated, intrusion, dets = process_frame(
            frame, model, roi_px, cfg
        )

        # Stats
        if intrusion:
            intrusion_frames += 1
        total_detections += len(dets)

        # HUD — frame counter + FPS
        elapsed = time.time() - t_start
        proc_fps = frame_idx / elapsed if elapsed > 0 else 0
        cv2.putText(
            annotated,
            f"Frame: {frame_idx}/{total_fr}  |  {proc_fps:.1f} FPS",
            (10, frame_h - 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1
        )

        writer.write(annotated)

        # Log to CSV
        confs = [f"{d['conf']:.2f}" for d in dets]
        csv_writer.writerow([
            frame_idx,
            f"{timestamp:.2f}",
            len(dets),
            int(intrusion),
            ";".join(confs)
        ])

        # Progress every 50 frames
        if frame_idx % 50 == 0:
            pct = frame_idx / total_fr * 100 if total_fr else 0
            print(f"  [{pct:5.1f}%] Frame {frame_idx} | "
                  f"Intrusions so far: {intrusion_frames}")

    # ── Cleanup ──
    cap.release()
    writer.release()
    csv_file.close()

    # ── Summary ──
    elapsed_total = time.time() - t_start
    print("\n" + "="*55)
    print("  DETECTION COMPLETE")
    print("="*55)
    print(f"  Total frames processed : {frame_idx}")
    print(f"  Intrusion frames        : {intrusion_frames}  "
          f"({intrusion_frames/frame_idx*100:.1f}%)")
    print(f"  Total person detections : {total_detections}")
    print(f"  Processing time         : {elapsed_total:.1f}s  "
          f"({frame_idx/elapsed_total:.1f} fps avg)")
    print(f"  Output saved to         : {cfg['output_path']}")
    print(f"  Log saved to            : {cfg['log_csv']}")
    print("="*55 + "\n")

    return {
        "total_frames": frame_idx,
        "intrusion_frames": intrusion_frames,
        "total_detections": total_detections,
    }


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    run_detection()
