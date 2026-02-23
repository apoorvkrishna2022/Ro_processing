"""Main pipeline orchestrator — runs the full document intelligence pipeline."""

import json
import time
from pathlib import Path

from .image_converter import pdf_to_images
from .vlm_extractor import QwenExtractor
from .ocr_engine import OCREngine
from .yolo_detector import YOLODetector
from .grounding import ground_fields
from .fusion import fuse_results, merge_pages


class DocumentPipeline:
    def __init__(
        self,
        qwen_model_dir: str | Path | None = None,
        yolo_model_path: str | Path | None = None,
        ocr_lang: str = "en",
        dpi: int = 300,
    ):
        self.dpi = dpi
        self.vlm = QwenExtractor(model_dir=qwen_model_dir)
        self.ocr = OCREngine(lang=ocr_lang)
        self.yolo = YOLODetector(model_path=yolo_model_path)

    def load_models(self):
        """Pre-load all models into memory."""
        self.vlm.load()
        self.ocr.load()
        self.yolo.load()

    def process_pdf(self, pdf_path: str | Path, output_dir: str | Path | None = None) -> dict:
        """Process a single PDF through the full pipeline."""
        pdf_path = Path(pdf_path)
        if output_dir is None:
            output_dir = Path("output") / pdf_path.stem
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{'='*60}")
        print(f"  Processing: {pdf_path.name}")
        print(f"{'='*60}")
        t0 = time.time()

        # Step 1: PDF → Images
        print("\n[1/5] Converting PDF to images...")
        images_dir = output_dir / "pages"
        image_paths = pdf_to_images(pdf_path, images_dir, dpi=self.dpi)
        print(f"       {len(image_paths)} page(s) extracted.")

        page_results = []

        for page_num, img_path in enumerate(image_paths):
            print(f"\n--- Page {page_num + 1}/{len(image_paths)} ---")

            # Step 2: VLM extraction
            print("[2/5] Running Qwen2-VL extraction...")
            vlm_output = self.vlm.extract(img_path)

            # Step 3: OCR
            print("[3/5] Running PaddleOCR...")
            ocr_tokens = self.ocr.run(img_path)
            print(f"       {len(ocr_tokens)} tokens found.")

            # Step 4: Grounding
            print("[4/5] Grounding VLM fields with OCR bboxes...")
            grounded = ground_fields(vlm_output, ocr_tokens, page_num)

            # Step 5: YOLO detection
            print("[5/5] Running YOLO detection...")
            detections = self.yolo.detect(img_path)
            print(f"       {len(detections)} visual elements detected.")

            # Fuse
            page_result = fuse_results(grounded, detections, page_num)
            page_results.append(page_result)

        # Merge all pages
        final = merge_pages(page_results)
        final["source_file"] = pdf_path.name
        final["total_pages"] = len(image_paths)

        elapsed = time.time() - t0
        print(f"\n[DONE] Processed in {elapsed:.1f}s")

        # Save output
        out_json = output_dir / f"{pdf_path.stem}_result.json"
        with open(out_json, "w") as f:
            json.dump(final, f, indent=2, ensure_ascii=False)
        print(f"[SAVED] {out_json}")

        return final

    def process_image(self, image_path: str | Path, output_dir: str | Path | None = None) -> dict:
        """Process a single image (for already-converted pages)."""
        image_path = Path(image_path)
        if output_dir is None:
            output_dir = Path("output") / image_path.stem
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        vlm_output = self.vlm.extract(image_path)
        ocr_tokens = self.ocr.run(image_path)
        grounded = ground_fields(vlm_output, ocr_tokens, page_num=0)
        detections = self.yolo.detect(image_path)
        result = fuse_results(grounded, detections, page_num=0)
        result["source_file"] = image_path.name
        result["total_pages"] = 1

        out_json = output_dir / f"{image_path.stem}_result.json"
        with open(out_json, "w") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

        return result
