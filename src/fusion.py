"""Step 6: Fusion layer — combine VLM + OCR + YOLO into final structured JSON."""


def fuse_results(
    grounded_fields: dict,
    yolo_detections: list[dict],
    page_num: int,
) -> dict:
    """Combine grounded fields with YOLO visual element detections."""

    # Categorize YOLO detections as visual elements
    visual_elements = {}
    for det in yolo_detections:
        class_name = det["class_name"]
        entry = {
            "bbox": det["bbox"],
            "confidence": det["confidence"],
            "page": page_num,
        }
        if class_name in visual_elements:
            # Multiple detections of same class — keep the highest confidence
            if det["confidence"] > visual_elements[class_name]["confidence"]:
                visual_elements[class_name] = entry
        else:
            visual_elements[class_name] = entry

    return {
        "fields": grounded_fields,
        "visual_elements": visual_elements,
    }


def merge_pages(page_results: list[dict]) -> dict:
    """Merge results from multiple pages into a single document result."""
    if not page_results:
        return {}

    if len(page_results) == 1:
        return page_results[0]

    # Use page 0 as base, then merge subsequent pages
    merged = {
        "fields": {},
        "visual_elements": {},
    }

    for page_result in page_results:
        for key, val in page_result.get("fields", {}).items():
            if key == "line_items":
                merged["fields"].setdefault("line_items", [])
                if isinstance(val, list):
                    merged["fields"]["line_items"].extend(val)
            elif key not in merged["fields"] or merged["fields"][key].get("value") is None:
                merged["fields"][key] = val

        for key, val in page_result.get("visual_elements", {}).items():
            if key not in merged["visual_elements"]:
                merged["visual_elements"][key] = val

    return merged
