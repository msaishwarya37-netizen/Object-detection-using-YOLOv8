import cv2
import os
import time
import argparse
from utils import check_camera_availability, SyntheticVideoSource, ensure_dir

def parse_args():
    parser = argparse.ArgumentParser(description="Dataset Image Collector for Custom Model Training")
    parser.add_argument("--label", type=str, default="custom_object", help="Label name for object (e.g. 'bottle', 'book', 'my_phone')")
    parser.add_argument("--count", type=int, default=30, help="Number of images to capture")
    parser.add_argument("--output", type=str, default="dataset/images", help="Output directory for captured images")
    return parser.parse_args()

def collect_images():
    args = parse_args()
    save_dir = ensure_dir(os.path.join(args.output, args.label))
    
    print("=" * 65)
    print(" Custom Dataset Image Collector")
    print("=" * 65)
    print(f" Object Label  : {args.label}")
    print(f" Target Count  : {args.count} images")
    print(f" Output Folder : {save_dir}")
    print("-" * 65)
    print(" Controls:")
    print("   [SPACE] - Capture single image")
    print("   [a]     - Start/Stop auto burst capture (every 0.5s)")
    print("   [q]     - Quit collector")
    print("-" * 65)

    is_avail, cap = check_camera_availability(0)
    if not is_avail:
        print("[Collector] Warning: Webcam not found. Using Synthetic Video Source.")
        cap = SyntheticVideoSource()

    captured = 0
    auto_burst = False
    last_burst_time = time.time()

    while captured < args.count:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        display_frame = frame.copy()
        
        # Overlay Status
        status_text = f"Label: {args.label} | Captured: {captured}/{args.count} | Auto: {'ON' if auto_burst else 'OFF'}"
        cv2.putText(display_frame, status_text, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(display_frame, "Press SPACE to Capture | Press 'a' for Auto Burst", (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

        cv2.imshow("Dataset Collector", display_frame)
        key = cv2.waitKey(1) & 0xFF

        should_save = False
        if key == ord(' '):
            should_save = True
        elif key == ord('a'):
            auto_burst = not auto_burst
            print(f"[Collector] Auto burst mode: {'ACTIVE' if auto_burst else 'STOPPED'}")
        elif key == ord('q'):
            break

        if auto_burst and (time.time() - last_burst_time) > 0.5:
            should_save = True
            last_burst_time = time.time()

        if should_save:
            captured += 1
            filename = os.path.join(save_dir, f"{args.label}_{captured:03d}_{int(time.time())}.jpg")
            cv2.imwrite(filename, frame)
            print(f"[Collector] ({captured}/{args.count}) Saved image: {filename}")

    cap.release()
    cv2.destroyAllWindows()
    print("=" * 65)
    print(f"[Collector] Image collection complete! Total {captured} images saved in {save_dir}")
    print("Next Steps:")
    print("  1. Label your images using Roboflow or LabelImg.")
    print("  2. Run 'python train.py --data dataset/data.yaml' to train your high-accuracy model!")
    print("=" * 65)

if __name__ == "__main__":
    collect_images()
