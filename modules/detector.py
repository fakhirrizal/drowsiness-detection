"""
detector.py — Tahap 1 & 2 pipeline (versi revisi)
  - YoloFaceDetector : YOLOv8 wajah (fallback: YOLOv8n COCO 'person' -> 35% atas kotak)
  - roi_mata()       : tahap crop mata (poin revisi 1) — identik dengan notebook sel 9
  - FrameSampleBuffer: buffer geser N frame, penilaian keandalan sinyal, pilih crop terbaik
"""
from __future__ import annotations

import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Tuple

import numpy as np

HF_FACE_REPO = ("arnabdhar/YOLOv8-Face-Detection", "model.pt")  # sumber komunitas, periksa lisensi


@dataclass
class Detection:
    found: bool
    bbox: Optional[Tuple[int, int, int, int]] = None
    confidence: float = 0.0
    timestamp: float = field(default_factory=time.time)
    sharpness: float = 0.0


def resolve_yolo_weights(models_dir: str) -> Tuple[str, bool, str]:
    """Urutan: models/yolov8n-face.pt -> unduh dari Hugging Face -> models/yolov8n.pt (COCO).
    Mengembalikan (path, is_face_model, keterangan)."""
    local_face = os.path.join(models_dir, "yolov8n-face.pt")
    if os.path.exists(local_face):
        return local_face, True, "yolov8n-face.pt (lokal)"
    try:
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(*HF_FACE_REPO)
        return p, True, f"{HF_FACE_REPO[0]} (Hugging Face)"
    except Exception as e:  # tanpa internet / repo hilang
        fallback = os.path.join(models_dir, "yolov8n.pt")
        return fallback, False, f"yolov8n.pt COCO (fallback; model wajah gagal diunduh: {type(e).__name__})"


class YoloFaceDetector:
    def __init__(self, weights_path: str, is_face_model: bool, conf_threshold: float = 0.5, device: str = "cpu"):
        from ultralytics import YOLO
        self.model = YOLO(weights_path)
        self.conf_threshold = conf_threshold
        self.device = device
        self.is_face_model = is_face_model

    def detect(self, frame_bgr: np.ndarray, imgsz: int = 640, conf: Optional[float] = None) -> Detection:
        r = self.model.predict(frame_bgr, conf=conf or self.conf_threshold, imgsz=imgsz,
                               device=self.device, verbose=False)[0]
        b = r.boxes
        if b is None or len(b) == 0:
            return Detection(found=False)
        if self.is_face_model:
            idx = int(b.conf.argmax().item())
        else:
            ids = [i for i in range(len(b)) if int(b.cls[i].item()) == 0]  # kelas 'person'
            if not ids:
                return Detection(found=False)
            idx = max(ids, key=lambda i: float(b.conf[i].item()))
        x1, y1, x2, y2 = b.xyxy[idx].cpu().numpy().astype(int)
        conf_v = float(b.conf[idx].item())
        if not self.is_face_model:
            y2 = y1 + max(int((y2 - y1) * 0.35), 10)
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return Detection(found=False)
        crop = frame_bgr[y1:y2, x1:x2]
        return Detection(found=True, bbox=(x1, y1, x2, y2), confidence=conf_v, sharpness=_sharpness(crop))


def _sharpness(crop_bgr: np.ndarray) -> float:
    import cv2
    if crop_bgr.size == 0:
        return 0.0
    return float(cv2.Laplacian(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


# --- Tahap crop mata (sama persis dengan notebook sel 9: roi_mata) -------------------
EYE_BAND = (0.18, 0.55)             # pita vertikal (fraksi tinggi kotak wajah)
EYE_L, EYE_R = (0.05, 0.50), (0.50, 0.95)


def roi_mata_boxes(w: int, h: int):
    """Koordinat (x1,y1,x2,y2) dua ROI mata relatif terhadap crop wajah berukuran w x h."""
    y1, y2 = int(h * EYE_BAND[0]), int(h * EYE_BAND[1])
    return [(int(w * EYE_L[0]), y1, int(w * EYE_L[1]), y2), (int(w * EYE_R[0]), y1, int(w * EYE_R[1]), y2)]


def roi_mata(face_bgr: np.ndarray) -> List[np.ndarray]:
    h, w = face_bgr.shape[:2]
    crops = [face_bgr[y1:y2, x1:x2] for x1, y1, x2, y2 in roi_mata_boxes(w, h)]
    return [c for c in crops if c.size > 0]


class FrameSampleBuffer:
    """Buffer geser; menyimpan (Detection, crop wajah) — bukan frame penuh, agar hemat memori."""

    def __init__(self, maxlen: int = 20, min_detect_ratio: float = 0.4):
        self.maxlen = maxlen
        self.min_detect_ratio = min_detect_ratio
        self.buffer: Deque[Tuple[Detection, Optional[np.ndarray]]] = deque(maxlen=maxlen)

    def push(self, detection: Detection, frame_bgr: np.ndarray) -> None:
        crop = None
        if detection.found and detection.bbox is not None:
            x1, y1, x2, y2 = detection.bbox
            crop = frame_bgr[y1:y2, x1:x2].copy()
        self.buffer.append((detection, crop))

    def detect_ratio(self) -> float:
        if not self.buffer:
            return 0.0
        return sum(1 for d, _ in self.buffer if d.found) / len(self.buffer)

    def reliable(self) -> bool:
        return len(self.buffer) >= max(3, int(self.maxlen * 0.3)) and self.detect_ratio() >= self.min_detect_ratio

    def best_faces(self, k: int = 3) -> List[np.ndarray]:
        """k crop wajah terbaik (skor = 0.6*confidence + 0.4*ketajaman ternormalisasi)."""
        cands = [(d, c) for d, c in self.buffer if d.found and c is not None]
        cands.sort(key=lambda it: 0.6 * it[0].confidence + 0.4 * min(it[0].sharpness / 500.0, 1.0), reverse=True)
        return [c for _, c in cands[:k]]

    def clear(self) -> None:
        self.buffer.clear()
