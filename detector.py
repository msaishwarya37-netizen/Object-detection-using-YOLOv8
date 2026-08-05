import time
import os
import cv2
import numpy as np
from ultralytics import YOLO

class YOLOv8Detector:
    """
    Real-time Object Detection engine powered by YOLOv8 and OpenCV.
    Handles model loading, inference processing, frame annotation, and performance metrics.
    """
    def __init__(self, model_name="yolov8n.pt"):
        self.model_name = model_name
        self.model = None
        self.load_model(model_name)
        
        # Color palette for classes (dynamic RGB colors)
        np.random.seed(42)
        self.colors = np.random.randint(0, 255, size=(100, 3), dtype=np.uint8)
        
        # FPS tracker variables
        self.prev_time = time.time()
        self.fps = 0.0

    def load_model(self, model_name):
        """Loads or switches the YOLOv8 model (pretrained weights or custom trained best.pt)."""
        try:
            print(f"[YOLOv8Detector] Loading model: {model_name}...")
            # Check if custom model file exists locally
            if os.path.exists(model_name):
                self.model = YOLO(model_name)
            else:
                self.model = YOLO(model_name)
            self.model_name = model_name
            print(f"[YOLOv8Detector] Model {model_name} loaded successfully!")
        except Exception as e:
            print(f"[YOLOv8Detector] Error loading model {model_name}: {e}")
            raise e

    def get_class_names(self):
        """Returns dictionary of class ID to class name mapping."""
        if self.model and hasattr(self.model, 'names'):
            return self.model.names
        return {}

    def detect_and_draw(self, frame, conf_threshold=0.20, iou_threshold=0.45, filter_classes=None, exclude_classes=None, augment=False, imgsz=640):
        """
        Runs YOLOv8 inference on a frame and renders bounding boxes, labels, and stats.
        
        Args:
            frame: cv2 BGR image frame
            conf_threshold: minimum confidence score (0.0 to 1.0)
            iou_threshold: NMS IoU threshold
            filter_classes: list of class IDs or names to explicitly include (None for all)
            exclude_classes: list of class IDs or names to explicitly exclude (None for none)
            augment: enable Test-Time Augmentation (TTA) for maximum accuracy
            imgsz: inference resolution size (e.g. 640 or 800)
            
        Returns:
            annotated_frame: OpenCV BGR frame with drawn detections
            detections_summary: List of detection info dicts
        """
        if frame is None or self.model is None:
            return frame, []

        start_time = time.time()
        
        # Run YOLOv8 inference with high resolution precision and optional TTA
        results = self.model.predict(
            source=frame,
            conf=conf_threshold,
            iou=iou_threshold,
            imgsz=imgsz,
            augment=augment,
            verbose=False
        )
        
        annotated_frame = frame.copy()
        detections_summary = []
        
        class_names = self.get_class_names()
        
        for r in results:
            boxes = r.boxes
            for box in boxes:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                cls_name = class_names.get(cls_id, f"ID-{cls_id}")
                
                # Check blacklist exclude_classes first
                if exclude_classes and len(exclude_classes) > 0:
                    if cls_name in exclude_classes or cls_id in exclude_classes:
                        continue

                # Check whitelist filter_classes
                if filter_classes and len(filter_classes) > 0:
                    if cls_name not in filter_classes and cls_id not in filter_classes:
                        continue
                
                # Coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                
                # Get class specific color
                color = [int(c) for c in self.colors[cls_id % len(self.colors)]]
                
                # Draw bounding box
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                
                # Label text
                label = f"{cls_name} {conf * 100:.1f}%"
                
                # Label background rectangle
                (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                label_y1 = max(y1 - text_h - 10, 0)
                label_y2 = max(y1, text_h + 10)
                
                cv2.rectangle(
                    annotated_frame,
                    (x1, label_y1),
                    (x1 + text_w + 10, label_y2),
                    color,
                    -1
                )
                
                # White text overlay
                cv2.putText(
                    annotated_frame,
                    label,
                    (x1 + 5, label_y2 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2
                )
                
                detections_summary.append({
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "confidence": round(conf, 4),
                    "bbox": [x1, y1, x2, y2]
                })

        # Calculate FPS
        curr_time = time.time()
        self.fps = 1.0 / (curr_time - self.prev_time) if (curr_time - self.prev_time) > 0 else 0.0
        self.prev_time = curr_time
        
        # Overlay System HUD Info
        hud_text = f"FPS: {self.fps:.1f} | Detections: {len(detections_summary)} | Model: {self.model_name}"
        cv2.putText(
            annotated_frame,
            hud_text,
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )
        
        return annotated_frame, detections_summary
