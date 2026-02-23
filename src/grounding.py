"""Step 4: Grounding logic — match VLM-extracted values to OCR bounding boxes."""

import re


def normalize(text: str) -> str:
    """Normalize text for matching: lowercase, strip, remove commas."""
    return re.sub(r"[,\s]+", " ", text.lower().strip())


def merge_boxes(boxes: list[list]) -> list[float]:
    """Merge multiple quadrilateral bboxes into a single [x1, y1, x2, y2] rect."""
    if not boxes:
        return []

    all_x = []
    all_y = []
    for box in boxes:
        for point in box:
            all_x.append(point[0])
            all_y.append(point[1])

    return [min(all_x), min(all_y), max(all_x), max(all_y)]


def find_bbox(value: str, ocr_tokens: list[dict]) -> dict | None:
    """Find the bounding box for a given value string in OCR results.

    Handles multi-token values by searching for consecutive token matches.
    """
    if not value or not ocr_tokens:
        return None

    norm_value = normalize(str(value))
    if not norm_value:
        return None

    # Strategy 1: Exact single-token match
    for token in ocr_tokens:
        if norm_value == normalize(token["text"]):
            return {
                "bbox": merge_boxes([token["bbox"]]),
                "confidence": token["confidence"],
                "matched_text": token["text"],
            }

    # Strategy 2: Substring match in a single token
    for token in ocr_tokens:
        if norm_value in normalize(token["text"]):
            return {
                "bbox": merge_boxes([token["bbox"]]),
                "confidence": token["confidence"],
                "matched_text": token["text"],
            }

    # Strategy 3: Multi-token search (value spans multiple OCR tokens)
    matched_boxes = []
    matched_texts = []
    min_conf = 1.0

    for token in ocr_tokens:
        norm_token = normalize(token["text"])
        if norm_token and norm_token in norm_value:
            matched_boxes.append(token["bbox"])
            matched_texts.append(token["text"])
            min_conf = min(min_conf, token["confidence"])

    if matched_boxes:
        combined = " ".join(matched_texts)
        # Check that we matched enough of the value
        coverage = len(normalize(combined)) / len(norm_value) if norm_value else 0
        if coverage > 0.5:
            return {
                "bbox": merge_boxes(matched_boxes),
                "confidence": min_conf,
                "matched_text": combined,
            }

    return None


def ground_fields(vlm_output: dict, ocr_tokens: list[dict], page_num: int) -> dict:
    """Ground all VLM-extracted fields with OCR bounding boxes."""
    grounded = {}

    for key, value in vlm_output.items():
        if key.startswith("_") or key == "raw_output":
            continue

        if key == "line_items" and isinstance(value, list):
            grounded_items = []
            for item in value:
                grounded_item = {}
                for item_key, item_val in item.items():
                    if item_val is not None:
                        match = find_bbox(str(item_val), ocr_tokens)
                        grounded_item[item_key] = {
                            "value": item_val,
                            "bbox": match["bbox"] if match else None,
                            "confidence": match["confidence"] if match else None,
                            "page": page_num,
                        }
                    else:
                        grounded_item[item_key] = {"value": None, "bbox": None, "confidence": None, "page": page_num}
                grounded_items.append(grounded_item)
            grounded[key] = grounded_items
        elif value is not None:
            match = find_bbox(str(value), ocr_tokens)
            grounded[key] = {
                "value": value,
                "bbox": match["bbox"] if match else None,
                "confidence": match["confidence"] if match else None,
                "page": page_num,
            }
        else:
            grounded[key] = {"value": None, "bbox": None, "confidence": None, "page": page_num}

    return grounded
