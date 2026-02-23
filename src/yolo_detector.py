"""Step 5: YOLOv8 for visual element detection (logo, seal, signature)."""

from pathlib import Path
from ultralytics import YOLO

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
DEFAULT_YOLO_PATH = MODELS_DIR / "yolov8n.pt"


class YOLODetector:
    def __init__(self, model_path: str | Path | None = None):
        self.model_path = str(model_path or DEFAULT_YOLO_PATH)
        self.model = None

    def load(self):
        if self.model is not None:
            return
        print(f"[YOLO] Loading model from {self.model_path}...")
        self.model = YOLO(self.model_path)
        print("[YOLO] Ready.")

    def detect(self, image_path: str | Path, conf_threshold: float = 0.25) -> list[dict]:
        """Run detection on an image. Returns list of {class_name, confidence, bbox}."""
        self.load()
        results = self.model(str(image_path), conf=conf_threshold, verbose=False)

        detections = []
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                detections.append({
                    "class_name": r.names[cls_id],
                    "confidence": float(box.conf[0]),
                    "bbox": box.xyxy[0].tolist(),  # [x1, y1, x2, y2]
                })
        return detections
