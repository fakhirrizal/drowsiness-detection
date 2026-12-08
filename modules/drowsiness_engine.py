"""
drowsiness_engine.py
=====================
Lapisan 4 dari pipeline: agregasi temporal + state machine.

Prinsip (lihat README.md bagian teori): satu frame "drowsy" TIDAK BOLEH langsung
memicu alarm, karena (1) mata berkedip normal, (2) klasifikasi tunggal bisa
salah, dan (3) tidak semua bagian perjalanan mengandung kantuk. Karena itu kelas
`DrowsinessStateMachine` di bawah ini mengadopsi ide PERCLOS (persentase waktu
mata/wajah menunjukkan tanda kantuk dalam sebuah jendela waktu bergerak) +
hysteresis + debounce durasi minimum, sebelum status berubah jadi ALERT.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Deque, Optional, Tuple


class DrowsinessState(str, Enum):
    NO_SIGNAL = "NO_SIGNAL"        # buffer belum reliable (wajah tidak konsisten terdeteksi)
    AWAKE = "AWAKE"                  # normal
    WARNING = "WARNING"              # mulai menunjukkan tanda kantuk, belum cukup lama
    ALERT = "ALERT"                  # kantuk terkonfirmasi -> tampilkan warning/alarm


@dataclass
class EngineConfig:
    window_seconds: float = 6.0        # panjang jendela agregasi (mirip PERCLOS window)
    enter_alert_ratio: float = 0.60    # proporsi frame 'drowsy' utk MULAI alert (naik)
    exit_alert_ratio: float = 0.35     # proporsi utk BERHENTI alert (hysteresis, turun)
    warning_ratio: float = 0.35        # proporsi utk masuk status WARNING (peringatan dini)
    min_alert_duration: float = 1.5    # detik minimum kondisi 'drowsy tinggi' sebelum ALERT
    per_frame_threshold: float = 0.5   # ambang probabilitas CNN per-crop -> dianggap 'drowsy'


@dataclass
class _Sample:
    t: float
    prob: float


@dataclass
class EngineResult:
    state: DrowsinessState
    perclos: float           # proporsi frame 'drowsy' dalam window saat ini
    smoothed_prob: float     # rata-rata probabilitas drowsy dalam window (untuk gauge UI)
    reliable_signal: bool
    since: float = field(default_factory=time.time)  # waktu mulai berada di state ini


class DrowsinessStateMachine:
    """
    State machine dengan hysteresis untuk memutuskan kapan menampilkan warning
    kantuk, berdasarkan rangkaian probabilitas dari `DrowsinessClassifier`
    (bukan dari 1 nilai tunggal).
    """

    def __init__(self, config: Optional[EngineConfig] = None):
        self.cfg = config or EngineConfig()
        self.samples: Deque[_Sample] = deque()
        self.state = DrowsinessState.NO_SIGNAL
        self._state_since = time.time()
        self._alert_candidate_since: Optional[float] = None

    def reset(self):
        self.samples.clear()
        self.state = DrowsinessState.NO_SIGNAL
        self._state_since = time.time()
        self._alert_candidate_since = None

    def _prune_window(self, now: float):
        cutoff = now - self.cfg.window_seconds
        while self.samples and self.samples[0].t < cutoff:
            self.samples.popleft()

    def push_signal_lost(self) -> EngineResult:
        """Dipanggil saat `FrameSampleBuffer.reliable()` == False (skenario negatif:
        sinyal kamera/deteksi wajah tidak konsisten)."""
        now = time.time()
        self._prune_window(now)
        self._transition(DrowsinessState.NO_SIGNAL, now)
        return EngineResult(
            state=self.state,
            perclos=self._perclos(),
            smoothed_prob=self._mean_prob(),
            reliable_signal=False,
            since=self._state_since,
        )

    def push_probabilities(self, probs) -> EngineResult:
        """
        Masukkan 1+ probabilitas drowsy (dari beberapa crop frame terbaik dalam
        window YOLO) hasil `DrowsinessClassifier.predict_batch`, lalu update state.
        """
        now = time.time()
        for p in probs:
            self.samples.append(_Sample(t=now, prob=float(p)))
        self._prune_window(now)

        perclos = self._perclos()
        new_state = self._decide_state(perclos, now)
        self._transition(new_state, now)

        return EngineResult(
            state=self.state,
            perclos=perclos,
            smoothed_prob=self._mean_prob(),
            reliable_signal=True,
            since=self._state_since,
        )

    def _perclos(self) -> float:
        if not self.samples:
            return 0.0
        drowsy = sum(1 for s in self.samples if s.prob >= self.cfg.per_frame_threshold)
        return drowsy / len(self.samples)

    def _mean_prob(self) -> float:
        if not self.samples:
            return 0.0
        return sum(s.prob for s in self.samples) / len(self.samples)

    def _decide_state(self, perclos: float, now: float) -> DrowsinessState:
        # Hysteresis: ambang MASUK alert lebih tinggi dari ambang KELUAR alert,
        # supaya status tidak "kedip-kedip" saat perclos di sekitar batas.
        if self.state == DrowsinessState.ALERT:
            if perclos < self.cfg.exit_alert_ratio:
                self._alert_candidate_since = None
                return DrowsinessState.WARNING if perclos >= self.cfg.warning_ratio else DrowsinessState.AWAKE
            return DrowsinessState.ALERT

        if perclos >= self.cfg.enter_alert_ratio:
            if self._alert_candidate_since is None:
                self._alert_candidate_since = now
            # Debounce: butuh `min_alert_duration` detik BERTURUT-TURUT di atas ambang
            if now - self._alert_candidate_since >= self.cfg.min_alert_duration:
                return DrowsinessState.ALERT
            return DrowsinessState.WARNING

        self._alert_candidate_since = None
        if perclos >= self.cfg.warning_ratio:
            return DrowsinessState.WARNING
        return DrowsinessState.AWAKE

    def _transition(self, new_state: DrowsinessState, now: float):
        if new_state != self.state:
            self.state = new_state
            self._state_since = now
