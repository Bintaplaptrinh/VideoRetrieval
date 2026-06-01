from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

from config import CAPTION_MODEL, CAPTION_MODEL_REVISION, VEHICLE_CLASS_NAMES


@dataclass
class Detection:
    xyxy: tuple[int, int, int, int]
    confidence: float
    class_id: int
    class_name: str


class YoloVehicleDetector:
    def __init__(
        self,
        weights: str,
        confidence: float = 0.25,
        vehicle_names: Iterable[str] = VEHICLE_CLASS_NAMES,
        allow_fallback: bool = True,
    ) -> None:
        self.confidence = confidence
        self.vehicle_names = {name.lower() for name in vehicle_names}
        self.allow_fallback = allow_fallback
        self.model = None

        try:
            from ultralytics import YOLO

            self.model = YOLO(weights)
        except Exception as exc:
            if not allow_fallback:
                raise
            print(f"YOLO unavailable, using full-frame fallback detections: {exc}")

    def detect(self, frame: np.ndarray) -> list[Detection]:
        height, width = frame.shape[:2]
        if self.model is None:
            return [Detection((0, 0, width, height), 1.0, -1, "frame")]

        result = self.model.predict(frame, conf=self.confidence, verbose=False)[0]
        names = result.names or {}
        detections: list[Detection] = []
        for box in result.boxes:
            class_id = int(box.cls.item())
            class_name = str(names.get(class_id, class_id)).lower()
            if self.vehicle_names and class_name not in self.vehicle_names:
                continue
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(width, x2), min(height, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            detections.append(
                Detection((x1, y1, x2, y2), float(box.conf.item()), class_id, class_name)
            )
        return detections


class CaptionEmbedder:
    def __init__(
        self,
        model_name: str = CAPTION_MODEL,
        device: str | None = None,
        trust_remote_code: bool | None = None,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if trust_remote_code is None:
            trust_remote_code = model_name == CAPTION_MODEL

        pretrained_kwargs = {"trust_remote_code": trust_remote_code}
        if model_name == CAPTION_MODEL:
            pretrained_kwargs["revision"] = CAPTION_MODEL_REVISION
        self.model = AutoModel.from_pretrained(model_name, **pretrained_kwargs).to(self.device)
        self.model.eval()
        self.uses_tips_api = hasattr(self.model, "encode_image") and hasattr(self.model, "encode_text")
        self.processor = (
            None
            if self.uses_tips_api
            else AutoProcessor.from_pretrained(model_name, **pretrained_kwargs)
        )

    def _to_pil(self, bgr_image: np.ndarray) -> Image.Image:
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)

    @torch.inference_mode()
    def caption_image(self, bgr_image: np.ndarray) -> str:
        if self.processor is None or not hasattr(self.model, "generate"):
            return ""

        image = self._to_pil(bgr_image)
        try:
            inputs = self.processor(images=image, return_tensors="pt").to(self.device)
            generated = self.model.generate(**inputs, max_new_tokens=32)
            text = self.processor.batch_decode(generated, skip_special_tokens=True)[0]
            return text.strip() or "vehicle"
        except Exception:
            return "vehicle in traffic"

    @torch.inference_mode()
    def encode_text(self, text: str) -> np.ndarray:
        if self.uses_tips_api:
            vector = self.model.encode_text([text])
        else:
            inputs = self.processor(text=[text], return_tensors="pt", truncation=True).to(
                self.device
            )
            if hasattr(self.model, "get_text_features"):
                vector = self.model.get_text_features(**inputs)
            else:
                outputs = self.model(**inputs)
                vector = outputs.last_hidden_state.mean(dim=1)
        return self._normalize(vector[0].detach().cpu().float().numpy())

    @torch.inference_mode()
    def encode_image(self, bgr_image: np.ndarray) -> np.ndarray:
        image = self._to_pil(bgr_image)
        if self.uses_tips_api:
            resized = image.resize((448, 448), Image.Resampling.BILINEAR)
            pixels = np.asarray(resized, dtype=np.float32) / 255.0
            pixel_values = (
                torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).to(self.device)
            )
            vector = self.model.encode_image(pixel_values).cls_token[:, 0, :]
        else:
            inputs = self.processor(images=image, return_tensors="pt").to(self.device)
            if not hasattr(self.model, "get_image_features"):
                raise ValueError("The configured embedding model does not expose image features")
            vector = self.model.get_image_features(**inputs)
        return self._normalize(vector[0].detach().cpu().float().numpy())

    @staticmethod
    def _normalize(vector: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(vector)
        if norm == 0:
            return vector.astype("float32")
        return (vector / norm).astype("float32")
