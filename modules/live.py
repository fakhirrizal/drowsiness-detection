"""
live.py — pipeline 4 tahap untuk satu aliran video (tanpa dependensi Streamlit/WebRTC, jadi bisa diuji).
YOLO -> buffer -> (crop wajah | ROI mata) -> CNN -> mesin keputusan PERCLOS/hysteresis/debounce.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np

from .detector import FrameSampleBuffer, roi_mata, roi_mata_boxes
from .drowsiness_engine import DrowsinessState, DrowsinessStateMachine, EngineConfig


@dataclass
class LiveParams:
    imgsz: int = 320                 # resolusi masukan YOLO (kecil = lebih cepat di CPU cloud)
    conf: float = 0.5
    classify_every_n: int = 5        # klasifikasi tiap N frame yang diproses
    crops_per_batch: int = 3
    input_mode: str = "roi_mata"     # "roi_mata" | "wajah"
    enter_ratio: float = 0.60
    exit_ratio: float = 0.35
    min_alert_duration: float = 1.5
    per_frame_threshold: float = 0.5


class DrowsinessPipeline:
    def __init__(self, detector, classifier, params: LiveParams, buffer_size: int = 20, min_detect_ratio: float = 0.4):
        import cv2  # noqa: F401  (pastikan tersedia lebih awal)
        self.detector, self.classifier = detector, classifier
        self.params = params
        self.buffer = FrameSampleBuffer(buffer_size, min_detect_ratio)
        self.engine = DrowsinessStateMachine(self._engine_cfg())
        self.lock = threading.Lock()
        self.n = 0
        self.alert_count = 0
        self.prev_state = None
        self.last_p: Optional[float] = None
        self.last_error: Optional[str] = None
        self.history = deque(maxlen=600)
        self.t_start = time.time()
        self.lat_yolo = deque(maxlen=50)
        self.lat_cnn = deque(maxlen=50)
        self.lat_total = deque(maxlen=50)
        self.result = None

    def _engine_cfg(self) -> EngineConfig:
        p = self.params
        return EngineConfig(enter_alert_ratio=p.enter_ratio, exit_alert_ratio=p.exit_ratio,
                            min_alert_duration=p.min_alert_duration, per_frame_threshold=p.per_frame_threshold)

    def update_params(self, params: LiveParams):
        with self.lock:
            self.params = params
            self.engine.cfg = self._engine_cfg()   # berlaku langsung tanpa mereset jendela

    # ------------------------------------------------------------------
    def process(self, img_bgr: np.ndarray) -> np.ndarray:
        import cv2
        t_all = time.perf_counter()
        with self.lock:
            p = self.params
        self.n += 1
        try:
            t0 = time.perf_counter()
            det = self.detector.detect(img_bgr, imgsz=p.imgsz, conf=p.conf)
            self.lat_yolo.append((time.perf_counter() - t0) * 1000)
            self.buffer.push(det, img_bgr)

            if not self.buffer.reliable():
                res = self.engine.push_signal_lost()
            elif self.n % p.classify_every_n == 0:
                faces = self.buffer.best_faces(k=p.crops_per_batch)
                crops = [c for f in faces for c in roi_mata(f)] if p.input_mode == "roi_mata" else faces
                t0 = time.perf_counter()
                prob = self.classifier.predict_mean(crops)
                self.lat_cnn.append((time.perf_counter() - t0) * 1000)
                if np.isnan(prob):
                    res = self.engine.push_probabilities([])
                else:
                    self.last_p = prob
                    res = self.engine.push_probabilities([prob])   # satu probabilitas per kejadian (seperti notebook)
            else:
                res = self.engine.push_probabilities([])
            self.last_error = None
        except Exception as e:  # jangan hentikan aliran video karena satu frame gagal
            self.last_error = f"{type(e).__name__}: {e}"
            res = self.result or self.engine.push_signal_lost()
            det = None

        if self.prev_state != DrowsinessState.ALERT and res.state == DrowsinessState.ALERT:
            self.alert_count += 1
        self.prev_state = res.state
        self.result = res
        self.history.append({"t": time.time(), "perclos": res.perclos, "state": res.state.value})

        out = self._annotate(img_bgr.copy(), det, res, p, cv2)
        self.lat_total.append((time.perf_counter() - t_all) * 1000)
        return out

    def _annotate(self, img, det, res, p, cv2):
        alert = res.state == DrowsinessState.ALERT
        color = (38, 38, 220) if alert else (94, 197, 34)
        if det is not None and det.found and det.bbox:
            x1, y1, x2, y2 = det.bbox
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            if p.input_mode == "roi_mata":
                for ex1, ey1, ex2, ey2 in roi_mata_boxes(x2 - x1, y2 - y1):
                    cv2.rectangle(img, (x1 + ex1, y1 + ey1), (x1 + ex2, y1 + ey2), (255, 180, 0), 1)
            cv2.putText(img, f"{det.confidence:.2f}", (x1, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        if alert:
            cv2.putText(img, "MENGANTUK - ISTIRAHAT!", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
        return img

    # ------------------------------------------------------------------
    def snapshot(self) -> dict:
        r = self.result
        mean = lambda d: (sum(d) / len(d)) if d else float("nan")
        tot = mean(self.lat_total)
        return {
            "state": r.state.value if r else "NO_SIGNAL",
            "perclos": r.perclos if r else 0.0,
            "smoothed_prob": r.smoothed_prob if r else 0.0,
            "detect_ratio": self.buffer.detect_ratio(),
            "alert_count": self.alert_count,
            "elapsed_s": time.time() - self.t_start,
            "ms_yolo": mean(self.lat_yolo), "ms_cnn": mean(self.lat_cnn), "ms_total": tot,
            "fps": (1000.0 / tot) if tot and tot == tot else float("nan"),
            "last_p": self.last_p, "error": self.last_error,
            "history": list(self.history),
        }
