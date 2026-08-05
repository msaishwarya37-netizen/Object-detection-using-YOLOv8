import argparse
import os
import ultralytics.utils
from ultralytics import YOLO, settings

# Ensure ultralytics datasets directory is set inside local project folder
project_root = os.path.dirname(os.path.abspath(__file__))
datasets_folder = os.path.join(project_root, "datasets")
os.makedirs(datasets_folder, exist_ok=True)
ultralytics.utils.DATASETS_DIR = datasets_folder
settings.update({'datasets_dir': datasets_folder})

def parse_args():
    project_root = os.path.dirname(os.path.abspath(__file__))
    default_project = os.path.join(project_root, "runs", "detect")
    parser = argparse.ArgumentParser(description="Fine-tune & Train YOLOv8 Model on Custom Object Dataset")
    parser.add_argument("--data", type=str, default="coco128.yaml", help="Path to dataset YAML file (e.g., coco128.yaml or custom_data.yaml)")
    parser.add_argument("--model", type=str, default="yolov8s.pt", help="Base model to fine-tune (yolov8s.pt, yolov8m.pt, yolov8l.pt)")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Image resolution size for training")
    parser.add_argument("--batch", type=int, default=8, help="Batch size for training")
    parser.add_argument("--project", type=str, default=default_project, help="Project output folder")
    parser.add_argument("--name", type=str, default="custom_train", help="Experiment name")
    return parser.parse_args()

def train_model():
    args = parse_args()
    print("=" * 65)
    print(f" YOLOv8 Custom Training & Fine-Tuning Engine")
    print("=" * 65)
    print(f"  Base Model  : {args.model}")
    print(f"  Dataset YAML: {args.data}")
    print(f"  Epochs      : {args.epochs}")
    print(f"  Image Size  : {args.imgsz}px")
    print(f"  Batch Size  : {args.batch}")
    print("-" * 65)

    # Initialize model
    model = YOLO(args.model)

    # Train model
    print("[Train] Starting training process...")
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
        exist_ok=True,
        pretrained=True,
        verbose=True
    )

    exp_best_weights = os.path.join(args.project, args.name, "weights", "best.pt")
    local_weights_dir = os.path.join(project_root, "weights")
    os.makedirs(local_weights_dir, exist_ok=True)
    target_best_weights = os.path.join(local_weights_dir, "best.pt")
    
    if os.path.exists(exp_best_weights):
        import shutil
        shutil.copy(exp_best_weights, target_best_weights)

    print("=" * 65)
    print(f"[Train] Training Completed Successfully!")
    print(f"[Train] Best Weights Saved To: {target_best_weights}")
    print("To use your custom trained model in app.py or main.py:")
    print(f"  python main.py --model weights/best.pt")
    print("=" * 65)

if __name__ == "__main__":
    train_model()
