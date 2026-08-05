import argparse
import cv2
import os
import time
from detector import YOLOv8Detector
from utils import check_camera_availability, SyntheticVideoSource, ensure_dir

def parse_args():
    parser = argparse.ArgumentParser(description="Real-Time Object Detection System (YOLOv8 & OpenCV)")
    parser.add_argument("--source", type=str, default="0", help="Video source: camera index (0) or path to video file")
    parser.add_argument("--model", type=str, default="yolov8s.pt", help="YOLOv8 model weight (yolov8n.pt, yolov8s.pt, yolov8m.pt)")
    parser.add_argument("--conf", type=float, default=0.20, help="Confidence threshold (0.0 to 1.0)")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold (0.0 to 1.0)")
    parser.add_argument("--exclude", type=str, default="", help="Comma separated objects to ignore (e.g. 'toothbrush,scissors')")
    parser.add_argument("--output", type=str, default="captures", help="Directory to save snapshots")
    return parser.parse_args()

def main():
    args = parse_args()
    print("=" * 60)
    print(" Real-Time Object Detection System (YOLOv8 + OpenCV)")
    print("=" * 60)
    
    output_dir = ensure_dir(args.output)
    exclude_list = [s.strip().lower() for s in args.exclude.split(",") if s.strip()]
    
    # Initialize YOLOv8 Detector
    detector = YOLOv8Detector(model_name=args.model)
    
    # Parse source parameter
    source = args.source
    if isinstance(source, str) and source.isdigit():
        source = int(source)
        
    is_available, cap = check_camera_availability(source)
    if not is_available:
        print(f"[Main] Warning: Could not open video source '{args.source}'. Falling back to Synthetic Demo Video Feed.")
        cap = SyntheticVideoSource()

    window_name = f"Real-Time Object Detection - YOLOv8 [{args.model}]"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1024, 768)

    print("\nControls:")
    print("  [q] - Quit Application")
    print("  [s] - Take Snapshot / Screenshot")
    print("  [p] - Pause / Resume Video")
    print("  [c] - Cycle Model Weights (yolov8n -> yolov8s -> yolov8m)")
    print("-" * 60)

    paused = False
    models = ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"]
    current_model_idx = models.index(args.model) if args.model in models else 0

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("[Main] Video stream ended or failed to capture frame.")
                break
                
            # Process frame with YOLOv8
            annotated_frame, detections = detector.detect_and_draw(
                frame,
                conf_threshold=args.conf,
                iou_threshold=args.iou,
                exclude_classes=exclude_list
            )
            
            # Display frame
            cv2.imshow(window_name, annotated_frame)
            
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            print("[Main] Exiting application...")
            break
        elif key == ord('s'):
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = os.path.join(output_dir, f"snapshot_{timestamp}.jpg")
            cv2.imwrite(filename, annotated_frame)
            print(f"[Main] Snapshot saved successfully: {filename}")
        elif key == ord('p'):
            paused = not paused
            print(f"[Main] Stream {'PAUSED' if paused else 'RESUMED'}")
        elif key == ord('c'):
            current_model_idx = (current_model_idx + 1) % len(models)
            next_model = models[current_model_idx]
            detector.load_model(next_model)

    cap.release()
    cv2.destroyAllWindows()
    print("[Main] Cleaned up resources. Goodbye!")

if __name__ == "__main__":
    main()
