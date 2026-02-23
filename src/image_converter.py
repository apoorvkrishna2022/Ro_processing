"""Step 1: PDF to Image conversion at 300 DPI."""

from pathlib import Path

import fitz  # PyMuPDF


def pdf_to_images(pdf_path: str | Path, output_dir: str | Path, dpi: int = 300) -> list[Path]:
    """Convert each page of a PDF to a PNG image at the given DPI.

    Returns list of saved image paths.
    """
    pdf_path = Path(pdf_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(str(pdf_path))
    image_paths: list[Path] = []

    for i, page in enumerate(doc):
        pix = page.get_pixmap(dpi=dpi)
        out_path = output_dir / f"{pdf_path.stem}_page_{i}.png"
        pix.save(str(out_path))
        image_paths.append(out_path)

    doc.close()
    return image_paths
