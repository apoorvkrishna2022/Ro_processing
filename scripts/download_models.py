"""
Idempotent model download script.
Downloads Qwen2-VL-2B-Instruct and YOLOv8n only if they don't already exist locally.
Run once: uv run python scripts/download_models.py
"""

import os
import sys
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
LOCK_FILE = MODELS_DIR / ".download_complete"

QWEN_MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"
QWEN_LOCAL_DIR = MODELS_DIR / "qwen2-vl-2b"

YOLO_MODEL_NAME = "yolov8n.pt"
YOLO_LOCAL_PATH = MODELS_DIR / YOLO_MODEL_NAME


def download_qwen():
    if QWEN_LOCAL_DIR.exists() and any(QWEN_LOCAL_DIR.iterdir()):
        print(f"[OK] Qwen2-VL-2B already exists at {QWEN_LOCAL_DIR}")
        return

    print(f"[DOWNLOADING] {QWEN_MODEL_ID} → {QWEN_LOCAL_DIR}")
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=QWEN_MODEL_ID,
        local_dir=str(QWEN_LOCAL_DIR),
        ignore_patterns=["*.gguf", "*.md"],
    )
    print(f"[DONE] Qwen2-VL-2B downloaded to {QWEN_LOCAL_DIR}")


def download_yolo():
    if YOLO_LOCAL_PATH.exists():
        print(f"[OK] YOLOv8n already exists at {YOLO_LOCAL_PATH}")
        return

    print(f"[DOWNLOADING] YOLOv8n → {YOLO_LOCAL_PATH}")
    from ultralytics import YOLO

    model = YOLO("yolov8n.pt")
    # ultralytics downloads to current dir by default; move to models/
    default_path = Path("yolov8n.pt")
    if default_path.exists() and not YOLO_LOCAL_PATH.exists():
        default_path.rename(YOLO_LOCAL_PATH)
    elif not YOLO_LOCAL_PATH.exists():
        # If ultralytics cached it elsewhere, download via hub
        import shutil
        cached = Path.home() / ".cache" / "ultralytics" / YOLO_MODEL_NAME
        if cached.exists():
            shutil.copy2(cached, YOLO_LOCAL_PATH)
    print(f"[DONE] YOLOv8n saved to {YOLO_LOCAL_PATH}")


def main():
    if LOCK_FILE.exists():
        print("[SKIP] Models already downloaded (lock file exists).")
        print(f"       Delete {LOCK_FILE} to force re-download.")
        sys.exit(0)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  Model Download Script (runs only once)")
    print("=" * 60)

    download_qwen()
    download_yolo()

    # Write lock file so we never download again
    LOCK_FILE.write_text("Download completed successfully.\n")
    print("\n[ALL DONE] Lock file written. Re-run will skip downloads.")


if __name__ == "__main__":
    main()
