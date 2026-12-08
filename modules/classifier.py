"""
classifier.py — Tahap 3 (versi revisi)

Arsitektur DIBANGUN ULANG persis seperti `bangun_model` di notebook revisi
(Drowsiness_Detection.ipynb, sel 5), karena bobot hasil revisi (.weights.h5) dimuat berdasarkan
struktur layer. Perbedaan penting dibanding versi lama aplikasi:
  * ukuran input 224 (bukan 160); praproses (Rescaling / normalisasi EfficientNet) ada DI DALAM model,
    jadi input = piksel RGB 0-255 mentah;
  * ada lapisan augmentasi (tidak aktif saat inferensi), Dropout(0.3) -> Dense(128) -> Dropout(0.2);
  * backbone dibungkus sebagai sub-model bernama "backbone";
  * keluaran sigmoid = P(Closed/Drowsy) (label positif = 1). Versi lama salah membaca keluaran ini
    sebagai P(Open) karena metadata lama memakai class_indices Closed=0/Open=1.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import List, Optional

import numpy as np


@dataclass
class ClassifierMetadata:
    architecture: str
    dataset: str
    img_size: int
    label_positif: str
    threshold: float = 0.5
    alasan_pemilihan: Optional[str] = None
    recall_pos: Optional[float] = None
    f1: Optional[float] = None
    auc: Optional[float] = None
    acc: Optional[float] = None


def load_metadata(path: str) -> ClassifierMetadata:
    raw = json.load(open(path))
    return ClassifierMetadata(
        architecture=raw["architecture"], dataset=raw.get("dataset", "?"), img_size=int(raw.get("img_size", 224)),
        label_positif=raw.get("label_positif", "Closed/Drowsy"), threshold=float(raw.get("threshold", 0.5)),
        alasan_pemilihan=raw.get("alasan_pemilihan"), recall_pos=raw.get("recall_pos"),
        f1=raw.get("f1"), auc=raw.get("auc"), acc=raw.get("acc"),
    )


def build_model(name: str, size: int):
    from tensorflow import keras
    from tensorflow.keras import layers

    inp = layers.Input((size, size, 3))
    x = layers.RandomFlip("horizontal")(inp)
    x = layers.RandomRotation(15 / 360)(x)
    x = layers.RandomTranslation(0.1, 0.1)(x)
    x = layers.RandomZoom(0.15)(x)
    x = layers.RandomBrightness(0.2, value_range=(0, 255))(x)
    if name == "MobileNetV2":
        x = layers.Rescaling(1 / 127.5, offset=-1)(x)
        bb0 = keras.applications.MobileNetV2(include_top=False, weights=None, input_shape=(size, size, 3))
    elif name == "EfficientNetB0":
        bb0 = keras.applications.EfficientNetB0(include_top=False, weights=None, input_shape=(size, size, 3))
    else:
        raise ValueError(f"Arsitektur tidak dikenali: {name}")
    bb = keras.Model(bb0.input, bb0.output, name="backbone")
    x = bb(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(inp, out)


class DrowsinessClassifier:
    def __init__(self, weights_path: str, metadata: ClassifierMetadata):
        self.metadata = metadata
        self.size = metadata.img_size
        self.model = build_model(metadata.architecture, self.size)
        self.model.load_weights(weights_path)
        self.predict_mean([np.zeros((32, 32, 3), np.uint8)])  # pemanasan (membangun graf)

    def predict_mean(self, crops_bgr: List[np.ndarray]) -> float:
        """Rata-rata P(drowsy) dari beberapa crop (BGR, ukuran bebas). NaN bila tidak ada crop valid.
        Sama dengan `p_dari_crops` di notebook (satu probabilitas per kejadian klasifikasi)."""
        import cv2
        crops = [c for c in crops_bgr if c is not None and c.size > 0]
        if not crops:
            return float("nan")
        arr = np.stack([cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2RGB), (self.size, self.size)) for c in crops]).astype("float32")
        out = self.model(arr, training=False)
        out = out.numpy() if hasattr(out, "numpy") else np.asarray(out)
        return float(out.ravel().mean())
