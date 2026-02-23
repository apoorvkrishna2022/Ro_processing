"""Step 3: PaddleOCR for spatial grounding (text + bounding boxes)."""

from pathlib import Path
from paddleocr import PaddleOCR


class OCREngine:
    def __init__(self, lang: str = "en"):
        self.ocr = None
        self.lang = lang

    def load(self):
        if self.ocr is not None:
            return
        print("[OCR] Initializing PaddleOCR...")
        self.ocr = PaddleOCR(use_angle_cls=True, lang=self.lang)
        print("[OCR] Ready.")

    def run(self, image_path: str | Path) -> list[dict]:
        """Run OCR on an image. Returns list of {bbox, text, confidence}."""
        self.load()
        result = self.ocr.ocr(str(image_path))

        tokens = []
        if result and result[0]:
            for line in result[0]:
                bbox = line[0]  # [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
                if isinstance(line[1], (list, tuple)):
                    text = line[1][0]
                    confidence = line[1][1]
                else:
                    text = str(line[1])
                    confidence = 0.0
                tokens.append({
                    "bbox": bbox,
                    "text": text,
                    "confidence": confidence,
                })
        return tokens
