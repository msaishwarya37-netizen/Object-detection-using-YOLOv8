from flask import Flask, render_template, Response, jsonify, request
import cv2
import time
import os
import threading
from detector import YOLOv8Detector
from utils import check_camera_availability, SyntheticVideoSource, ensure_dir

app = Flask(__name__)

# Global Application State
state_lock = threading.Lock()
config = {
    "model_name": "yolov8s.pt",
    "conf_threshold": 0.20,
    "iou_threshold": 0.45,
    "camera_source": 0,
    "filter_classes": [],
    "exclude_classes": [],
    "augment": False,
    "imgsz": 640,
    "paused": False
}

detector = YOLOv8Detector(model_name=config["model_name"])
video_source = None
latest_detections = []
output_dir = ensure_dir("captures")

def get_video_source():
    global video_source
    if video_source is None:
        source = config["camera_source"]
        is_avail, cap = check_camera_availability(source)
        if is_avail:
            video_source = cap
        else:
            print(f"[App] Video source {source} unavailable. Using Synthetic Demo Video Feed.")
            video_source = SyntheticVideoSource()
    return video_source

def generate_frames():
    global latest_detections
    cap = get_video_source()
    
    while True:
        with state_lock:
            paused = config["paused"]
            conf_t = config["conf_threshold"]
            iou_t = config["iou_threshold"]
            filter_c = config["filter_classes"]
            exclude_c = config["exclude_classes"]
            aug = config["augment"]
            img_s = config["imgsz"]
            
        if not paused:
            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.02)
                continue
                
            annotated_frame, detections = detector.detect_and_draw(
                frame,
                conf_threshold=conf_t,
                iou_threshold=iou_t,
                filter_classes=filter_c,
                exclude_classes=exclude_c,
                augment=aug,
                imgsz=img_s
            )
            
            with state_lock:
                latest_detections = detections
                
            ret, buffer = cv2.imencode('.jpg', annotated_frame)
            if not ret:
                continue
                
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        else:
            time.sleep(0.1)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/classes')
def get_classes():
    return jsonify(detector.get_class_names())

@app.route('/api/stats')
def get_stats():
    with state_lock:
        return jsonify({
            "fps": round(detector.fps, 1),
            "model": detector.model_name,
            "detections": latest_detections,
            "count": len(latest_detections)
        })

@app.route('/api/update_settings', methods=['POST'])
def update_settings():
    data = request.json
    with state_lock:
        if "conf_threshold" in data:
            config["conf_threshold"] = float(data["conf_threshold"])
        if "iou_threshold" in data:
            config["iou_threshold"] = float(data["iou_threshold"])
        if "filter_classes" in data:
            config["filter_classes"] = data["filter_classes"]
        if "exclude_classes" in data:
            config["exclude_classes"] = data["exclude_classes"]
        if "augment" in data:
            config["augment"] = bool(data["augment"])
        if "imgsz" in data:
            config["imgsz"] = int(data["imgsz"])
        if "paused" in data:
            config["paused"] = bool(data["paused"])
        if "model_name" in data and data["model_name"] != config["model_name"]:
            config["model_name"] = data["model_name"]
            detector.load_model(config["model_name"])
            
    return jsonify({"status": "success", "config": config})

@app.route('/api/snapshot', methods=['POST'])
def snapshot():
    cap = get_video_source()
    ret, frame = cap.read()
    if ret and frame is not None:
        with state_lock:
            annotated_frame, _ = detector.detect_and_draw(
                frame,
                conf_threshold=config["conf_threshold"],
                iou_threshold=config["iou_threshold"],
                filter_classes=config["filter_classes"]
            )
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filepath = os.path.join(output_dir, f"web_snapshot_{timestamp}.jpg")
        cv2.imwrite(filepath, annotated_frame)
        return jsonify({"status": "saved", "path": filepath})
    return jsonify({"status": "error", "message": "Failed to capture frame"}), 500

if __name__ == '__main__':
    print("=" * 60)
    print(" Real-Time Object Detection System - Flask Web UI")
    print(" Open http://localhost:5000 in your web browser")
    print("=" * 60)
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
