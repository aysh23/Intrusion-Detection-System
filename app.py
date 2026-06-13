"""
=============================================================
  IDS Dashboard — Flask Backend
  File: app.py
  Run: python app.py
  Then open: http://localhost:5000
=============================================================
"""

from flask import Flask, render_template, request, jsonify, Response, send_file
from flask_cors import CORS
import cv2
import numpy as np
from ultralytics import YOLO
import os, json, csv, threading, time, base64
from datetime import datetime
from pathlib import Path
import glob

app = Flask(__name__)
CORS(app)

# ── Globals ──
model = None
model_path = "yolov8n.pt"
processing = False
stop_flag = False
progress_data = {"frame": 0, "total": 0, "intrusions": 0, "detections": 0, "fps": 0, "status": "idle"}
alert_log = []
webcam_running = False
webcam_stop_flag = False
webcam_stats = {"frame": 0, "intrusions": 0, "detections": 0, "fps": 0, "status": "idle", "alerts": []}
webcam_lock = threading.Lock()
camera_in_use = False
camera_last_error = ""
roi_config = {"x1": 0.30, "y1": 0.20, "x2": 0.75, "y2": 0.85}
CONFIDENCE = 0.40
PERSON_CLASS = 0
UPLOAD_FOLDER = "uploads"
OUTPUT_FOLDER = "results"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ── Load model ──
def load_model(path):
    global model, model_path
    model = YOLO(path)
    model_path = path
    print(f"[INFO] Model loaded: {path}")

load_model("yolov8n.pt")

# ── ROI pixel coords ──
def get_roi_px(w, h):
    return (
        int(roi_config["x1"] * w), int(roi_config["y1"] * h),
        int(roi_config["x2"] * w), int(roi_config["y2"] * h)
    )

# ── AABB overlap check ──
def in_roi(box, roi):
    bx1,by1,bx2,by2 = box
    rx1,ry1,rx2,ry2 = roi
    if bx2<rx1 or bx1>rx2 or by2<ry1 or by1>ry2: return False
    return True


def detect_and_draw(frame, roi_px):
    """Run model inference on a frame and draw person/intrusion overlays."""
    intrusion = False
    dets = []
    roi_color = (0, 220, 80)
    rx1, ry1, rx2, ry2 = roi_px

    results = model(frame, verbose=False)[0]

    for box in results.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        if cls_id != PERSON_CLASS or conf < CONFIDENCE:
            continue

        bx1, by1, bx2, by2 = map(int, box.xyxy[0])
        inside = in_roi((bx1, by1, bx2, by2), roi_px)

        if inside:
            intrusion = True
            roi_color = (0, 60, 255)
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 60, 255), 2)
            cv2.putText(frame, f"INTRUDER {conf:.2f}", (bx1, by1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 60, 255), 2)
        else:
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 165, 255), 2)
            cv2.putText(frame, f"Person {conf:.2f}", (bx1, by1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)

        dets.append({"conf": round(conf, 2), "in_roi": inside})

    cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), roi_color, 2)
    cv2.putText(frame, "ROI", (rx1 + 6, ry1 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, roi_color, 2)
    return intrusion, dets


def open_camera(index=0):
    """Open webcam with low-latency settings when supported."""
    # DirectShow is usually faster than MSMF for startup latency on Windows.
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(index)
    if not cap.isOpened():
        return cap

    # Reduce startup lag and buffering where backend supports it.
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap

# ── Process video in background thread ──
def process_video_thread(video_path, output_path):
    global processing, stop_flag, progress_data, alert_log

    processing = True
    stop_flag  = False
    alert_log  = []
    progress_data = {"frame":0,"total":0,"intrusions":0,"detections":0,"fps":0,"status":"processing"}

    cap = cv2.VideoCapture(video_path)
    w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    progress_data["total"] = total

    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    # CSV log
    csv_path = os.path.join(OUTPUT_FOLDER, "intrusion_log.csv")
    csv_f = open(csv_path, "w", newline="")
    csv_w = csv.writer(csv_f)
    csv_w.writerow(["frame","timestamp_s","persons","intrusion","confidences"])

    frame_idx = 0
    intrusion_frames = 0
    total_dets = 0
    t_start = time.time()

    while True:
        if stop_flag: break
        ret, frame = cap.read()
        if not ret: break

        frame_idx += 1
        timestamp = frame_idx / fps
        roi_px = get_roi_px(w, h)
        intrusion, dets = detect_and_draw(frame, roi_px)

        # Alert banner
        if intrusion:
            intrusion_frames += 1
            overlay = frame.copy()
            cv2.rectangle(overlay,(0,0),(w,55),(0,0,180),-1)
            cv2.addWeighted(overlay,0.65,frame,0.35,0,frame)
            cv2.putText(frame,"⚠ INTRUSION DETECTED",(18,38),cv2.FONT_HERSHEY_DUPLEX,1.0,(255,255,255),2)
            alert_log.append({"frame": frame_idx, "time": round(timestamp,2), "confs": [d["conf"] for d in dets]})

        total_dets += len(dets)

        # HUD
        elapsed = time.time() - t_start
        proc_fps = frame_idx / elapsed if elapsed > 0 else 0
        cv2.putText(frame,f"Frame {frame_idx}/{total}  {proc_fps:.1f}fps",(10,h-10),cv2.FONT_HERSHEY_SIMPLEX,0.45,(180,180,180),1)

        writer.write(frame)

        # CSV
        confs_str = ";".join(str(d["conf"]) for d in dets)
        csv_w.writerow([frame_idx, round(timestamp,2), len(dets), int(intrusion), confs_str])

        # Update progress
        progress_data.update({
            "frame": frame_idx, "total": total,
            "intrusions": intrusion_frames, "detections": total_dets,
            "fps": round(proc_fps, 1), "status": "processing",
            "percent": round(frame_idx/total*100, 1) if total else 0
        })

    cap.release()
    writer.release()
    csv_f.close()

    elapsed_total = time.time() - t_start
    progress_data["status"] = "done"
    progress_data["elapsed"] = round(elapsed_total, 1)
    processing = False
    print(f"[INFO] Done. {frame_idx} frames, {intrusion_frames} intrusions.")


# ════════════════════════════
#  ROUTES
# ════════════════════════════

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/upload", methods=["POST"])
def upload_video():
    if "video" not in request.files:
        return jsonify({"error": "No file"}), 400
    f = request.files["video"]
    path = os.path.join(UPLOAD_FOLDER, "input_video.mp4")
    f.save(path)
    # Get video info
    cap = cv2.VideoCapture(path)
    info = {
        "width":  int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps":    round(cap.get(cv2.CAP_PROP_FPS), 1),
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "name":   f.filename
    }
    # Get first frame for ROI picker
    ret, frame = cap.read()
    cap.release()
    if ret:
        _, buf = cv2.imencode(".jpg", frame)
        info["thumbnail"] = "data:image/jpeg;base64," + base64.b64encode(buf).decode()
    return jsonify(info)

@app.route("/api/set_roi", methods=["POST"])
def set_roi():
    global roi_config
    data = request.json
    roi_config = {
        "x1": float(data["x1"]), "y1": float(data["y1"]),
        "x2": float(data["x2"]), "y2": float(data["y2"])
    }
    return jsonify({"ok": True, "roi": roi_config})

@app.route("/api/set_model", methods=["POST"])
def set_model():
    data = request.json
    path = data.get("path", "yolov8n.pt")
    if not os.path.exists(path):
        return jsonify({"error": f"Model not found: {path}"}), 404
    load_model(path)
    return jsonify({"ok": True, "model": path})

@app.route("/api/start", methods=["POST"])
def start_detection():
    global processing
    if processing:
        return jsonify({"error": "Already running"}), 400
    video_path  = os.path.join(UPLOAD_FOLDER, "input_video.mp4")
    output_path = os.path.join(OUTPUT_FOLDER, "output_detected.mp4")
    if not os.path.exists(video_path):
        return jsonify({"error": "No video uploaded"}), 400
    t = threading.Thread(target=process_video_thread, args=(video_path, output_path), daemon=True)
    t.start()
    return jsonify({"ok": True})

@app.route("/api/stop", methods=["POST"])
def stop_detection():
    global stop_flag
    stop_flag = True
    return jsonify({"ok": True})

@app.route("/api/progress")
def get_progress():
    return jsonify({**progress_data, "alerts": alert_log[-10:], "roi": roi_config, "model": model_path})

@app.route("/api/models")
def list_models():
    models = ["yolov8n.pt"]
    fine_tuned = glob.glob("models/**/best.pt", recursive=True)
    fine_tuned += glob.glob("runs/**/best.pt", recursive=True)
    models += fine_tuned
    return jsonify(models)

@app.route("/api/download_output")
def download_output():
    path = os.path.join(OUTPUT_FOLDER, "output_detected.mp4")
    if not os.path.exists(path):
        return jsonify({"error": "No output yet"}), 404
    return send_file(path, as_attachment=True)

@app.route("/api/view_output")
def view_output():
    path = os.path.join(OUTPUT_FOLDER, "output_detected.mp4")
    if not os.path.exists(path):
        return jsonify({"error": "No output yet"}), 404
    
    try:
        file_size = os.path.getsize(path)
        range_header = request.headers.get('Range')
        
        if range_header:
            # Handle range requests for video scrubbing
            range_match = range_header.replace("bytes=", "").split("-")
            start = int(range_match[0]) if range_match[0] else 0
            end = int(range_match[1]) if range_match[1] else file_size - 1
            
            with open(path, 'rb') as f:
                f.seek(start)
                data = f.read(end - start + 1)
            
            response = Response(data, 206, mimetype="video/mp4")
            response.headers['Content-Range'] = f'bytes {start}-{end}/{file_size}'
            response.headers['Accept-Ranges'] = 'bytes'
            response.headers['Content-Length'] = len(data)
            return response
        else:
            # Normal request, serve entire file
            with open(path, 'rb') as f:
                data = f.read()
            
            response = Response(data, 200, mimetype="video/mp4")
            response.headers['Accept-Ranges'] = 'bytes'
            response.headers['Content-Length'] = file_size
            return response
    except Exception as e:
        print(f"Error serving video: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/api/download_csv")
def download_csv():
    path = os.path.join(OUTPUT_FOLDER, "intrusion_log.csv")
    if not os.path.exists(path):
        return jsonify({"error": "No log yet"}), 404
    return send_file(path, as_attachment=True)

@app.route("/video_feed")
def video_feed():
    """Stream output video frames as MJPEG for live preview."""
    output_path = os.path.join(OUTPUT_FOLDER, "output_detected.mp4")
    def generate():
        while True:
            if not os.path.exists(output_path): time.sleep(0.5); continue
            cap = cv2.VideoCapture(output_path)
            while True:
                ret, frame = cap.read()
                if not ret: break
                frame = cv2.resize(frame, (854, 480))
                _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")
                time.sleep(1/25)
            cap.release()
            if not processing: break
    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/webcam/preview_feed")
def webcam_preview_feed():
    """Raw webcam MJPEG stream for ROI drawing before live detection."""
    def generate():
        global camera_in_use, camera_last_error
        if webcam_running or camera_in_use:
            return

        camera_in_use = True
        camera_last_error = ""
        cap = open_camera(0)
        if not cap.isOpened():
            camera_last_error = "Unable to open camera"
            camera_in_use = False
            return
        camera_last_error = ""
        try:
            while True:
                if webcam_running:
                    break
                ret, frame = cap.read()
                if not ret:
                    break
                _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")
                time.sleep(1 / 30)
        finally:
            cap.release()
            camera_in_use = False

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/webcam/start", methods=["POST"])
def webcam_start():
    global webcam_running, webcam_stop_flag, webcam_stats, camera_last_error
    if webcam_running:
        return jsonify({"error": "Webcam detection already running"}), 400
    if camera_in_use:
        return jsonify({"error": "Camera is busy (preview active). Stop preview and retry."}), 400

    webcam_running = True
    webcam_stop_flag = False
    camera_last_error = ""
    with webcam_lock:
        webcam_stats = {"frame": 0, "intrusions": 0, "detections": 0, "fps": 0, "status": "running", "alerts": []}
    return jsonify({"ok": True})


@app.route("/api/webcam/stop", methods=["POST"])
def webcam_stop():
    global webcam_running, webcam_stop_flag
    webcam_stop_flag = True
    webcam_running = False
    with webcam_lock:
        webcam_stats["status"] = "stopped"
    return jsonify({"ok": True})


@app.route("/api/webcam/camera_status")
def webcam_camera_status():
    status = "busy" if camera_in_use else "ready"
    if camera_last_error:
        status = "error"
    return jsonify({"status": status, "error": camera_last_error})


@app.route("/api/webcam/status")
def webcam_status():
    with webcam_lock:
        payload = dict(webcam_stats)
    payload["roi"] = roi_config
    payload["model"] = model_path
    return jsonify(payload)


@app.route("/api/webcam/feed")
def webcam_feed():
    """Annotated webcam MJPEG stream using the same model + ROI logic as video mode."""
    def generate():
        global webcam_running, webcam_stop_flag, camera_in_use, camera_last_error
        if not webcam_running:
            return
        if camera_in_use:
            with webcam_lock:
                webcam_stats["status"] = "error"
            camera_last_error = "Camera is busy"
            webcam_running = False
            return

        camera_in_use = True
        camera_last_error = ""

        cap = open_camera(0)
        if not cap.isOpened():
            with webcam_lock:
                webcam_stats["status"] = "error"
            camera_last_error = "Unable to open camera"
            camera_in_use = False
            webcam_running = False
            return
        camera_last_error = ""

        frame_idx = 0
        intrusion_frames = 0
        total_dets = 0
        started = time.time()
        alerts = []

        try:
            while True:
                if webcam_stop_flag:
                    break

                ret, frame = cap.read()
                if not ret:
                    break

                h, w = frame.shape[:2]
                frame_idx += 1
                roi_px = get_roi_px(w, h)
                intrusion, dets = detect_and_draw(frame, roi_px)

                if intrusion:
                    intrusion_frames += 1
                    ts = time.time() - started
                    overlay = frame.copy()
                    cv2.rectangle(overlay, (0, 0), (w, 55), (0, 0, 180), -1)
                    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
                    cv2.putText(frame, "INTRUSION DETECTED", (18, 38), cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), 2)
                    alerts.append({"frame": frame_idx, "time": round(ts, 2), "confs": [d["conf"] for d in dets]})
                    alerts = alerts[-10:]

                total_dets += len(dets)
                elapsed = time.time() - started
                live_fps = frame_idx / elapsed if elapsed > 0 else 0
                cv2.putText(frame, f"Live Frame {frame_idx}  {live_fps:.1f}fps", (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

                with webcam_lock:
                    webcam_stats.update({
                        "frame": frame_idx,
                        "intrusions": intrusion_frames,
                        "detections": total_dets,
                        "fps": round(live_fps, 1),
                        "status": "running",
                        "alerts": alerts,
                    })

                _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")

        finally:
            cap.release()
            camera_in_use = False
            webcam_running = False
            with webcam_lock:
                webcam_stats["status"] = "stopped" if webcam_stop_flag else "idle"

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")

if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    print("\n" + "="*50)
    print(f"  IDS Dashboard running on port {port}")
    print("="*50 + "\n")
    app.run(debug=False, host="0.0.0.0", port=port, threaded=True)
