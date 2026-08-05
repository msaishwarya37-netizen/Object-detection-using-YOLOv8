# Real-Time Object Detection System (YOLOv8 + OpenCV)

A high-performance Python application that runs real-time object detection on live webcam feeds, video files, or synthetic test streams using **YOLOv8** (Ultralytics) and **OpenCV**.

Includes both a **Desktop OpenCV GUI** application and an **Interactive Flask Web Studio**.

---

## Features

- **Pre-trained YOLOv8 Engine**: Ultra-fast detection with dynamic model loading (`yolov8n.pt`, `yolov8s.pt`, `yolov8m.pt`).
- **OpenCV Video Pipeline**: Hardware-accelerated frame processing, bounding box styling, confidence labels, and real-time FPS counter.
- **Interactive Flask Web Dashboard**: Live web stream preview with sliders to adjust confidence/IoU thresholds and inspect detected objects in real time.
- **Automatic Fallback Feed**: Generated synthetic motion video feed if a physical camera is missing or in headless/cloud environments.
- **Snapshot Export**: Capture and save high-resolution detection frames with keyboard (`s`) or web button click.

---

## Folder Structure

```
realtime_object_detection/
├── app.py              # Flask Web Interface entry point
├── main.py             # Desktop CLI OpenCV entry point
├── detector.py         # Core YOLOv8 & OpenCV inference engine
├── utils.py            # Camera fallback & synthetic stream tools
├── requirements.txt    # Python dependencies
├── static/
│   └── style.css       # Glassmorphism dark-mode UI styling
└── templates/
    └── index.html      # Responsive Flask Web Studio template
```

---

## Quick Setup Instructions in VS Code

### Step 1: Open Project in VS Code
1. Open **VS Code**.
2. Select **File > Open Folder...** and choose `realtime_object_detection`.
3. Open a new terminal in VS Code (`Ctrl + ~` or `Terminal > New Terminal`).

### Step 2: Install Dependencies
Run the following command to install required packages:
```bash
pip install -r requirements.txt
```

---

## How to Run

### Option A: Interactive Web Dashboard (Recommended)
Run the Flask server:
```bash
python app.py
```
Open your browser at **[http://localhost:5000](http://localhost:5000)** to view live detections and tweak parameters.

### Option B: Desktop Window Mode (OpenCV `cv2.imshow`)
Run the desktop GUI script:
```bash
python main.py
```

#### Desktop Keyboard Shortcuts:
- `q`: Quit the application
- `s`: Save snapshot image to `captures/` folder
- `p`: Pause / Resume video stream
- `c`: Cycle models (`yolov8n` -> `yolov8s` -> `yolov8m`)
