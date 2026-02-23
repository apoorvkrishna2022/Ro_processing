"""Step 2: Qwen2-VL semantic extraction."""

from pathlib import Path

import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import json

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
QWEN_MODEL_DIR = MODELS_DIR / "qwen2-vl-2b"

# Constrain visual tokens to fit in 24GB unified memory
# 300 DPI A4 = ~8.7M pixels → way too large for attention
# max_pixels=1003520 (~1M) is the Qwen2-VL recommended default
MIN_PIXELS = 256 * 28 * 28      # 200,704
MAX_PIXELS = 1280 * 28 * 28     # 1,003,520

EXTRACTION_PROMPT = """You are an invoice/document parsing system.

Extract the following fields in strict JSON format:
- document_type
- invoice_number
- order_number
- invoice_date
- vendor_name
- buyer_name
- gst_number
- total_amount
- line_items (array of {"description", "qty", "unit_price", "total"})

If a field is not found, set its value to null.
Return ONLY valid JSON, no extra text."""


class QwenExtractor:
    def __init__(self, model_dir: str | Path | None = None):
        self.model_dir = str(model_dir or QWEN_MODEL_DIR)
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = None
        self.processor = None

    def load(self):
        if self.model is not None:
            return
        print(f"[VLM] Loading Qwen2-VL-2B from {self.model_dir} on {self.device}...")
        self.processor = AutoProcessor.from_pretrained(
            self.model_dir,
            min_pixels=MIN_PIXELS,
            max_pixels=MAX_PIXELS,
        )
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            self.model_dir,
            torch_dtype=torch.float16 if self.device == "mps" else torch.float32,
            device_map=self.device,
        )
        print("[VLM] Model loaded.")

    def extract(self, image_path: str | Path) -> dict:
        self.load()
        image_path = Path(image_path)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": f"file://{image_path.resolve()}"},
                    {"type": "text", "text": EXTRACTION_PROMPT},
                ],
            }
        ]

        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=2048,
                temperature=0.1,
                do_sample=True,
            )

        # Trim input tokens from output
        generated_ids_trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()

        return self._parse_json(output_text)

    def _parse_json(self, text: str) -> dict:
        # Try to extract JSON from the response
        # Sometimes the model wraps it in ```json ... ```
        cleaned = text.strip()
        if cleaned.startswith("```"):
            lines = cleaned.split("\n")
            lines = [l for l in lines if not l.strip().startswith("```")]
            cleaned = "\n".join(lines)

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            return {"raw_output": text, "_parse_error": True}
