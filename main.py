"""
Multimodal Document Intelligence System

Usage:
    uv run python main.py <pdf_or_image_path> [--output-dir OUTPUT_DIR]
    uv run python main.py input/invoice.pdf
    uv run python main.py input/page.png --output-dir results/
"""

import argparse
import sys
from pathlib import Path

from src.pipeline import DocumentPipeline


def main():
    parser = argparse.ArgumentParser(description="Multimodal Document Intelligence Pipeline")
    parser.add_argument("input", help="Path to a PDF file or image to process")
    parser.add_argument("--output-dir", "-o", default=None, help="Output directory (default: output/<filename>)")
    parser.add_argument("--dpi", type=int, default=300, help="DPI for PDF rendering (default: 300)")
    parser.add_argument("--lang", default="en", help="OCR language (default: en)")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: {input_path} does not exist.")
        sys.exit(1)

    # Check that models are downloaded
    models_dir = Path("models")
    lock_file = models_dir / ".download_complete"
    if not lock_file.exists():
        print("Models not yet downloaded. Run first:")
        print("  uv run python scripts/download_models.py")
        sys.exit(1)

    pipeline = DocumentPipeline(dpi=args.dpi, ocr_lang=args.lang)

    if input_path.suffix.lower() == ".pdf":
        result = pipeline.process_pdf(input_path, output_dir=args.output_dir)
    elif input_path.suffix.lower() in (".png", ".jpg", ".jpeg", ".tiff", ".bmp"):
        result = pipeline.process_image(input_path, output_dir=args.output_dir)
    else:
        print(f"Error: Unsupported file type: {input_path.suffix}")
        sys.exit(1)

    print(f"\nExtracted {len(result.get('fields', {}))} fields, "
          f"{len(result.get('visual_elements', {}))} visual elements.")


if __name__ == "__main__":
    main()
