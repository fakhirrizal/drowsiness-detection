"""
ui_helpers.py
=============
Komponen UI/UX pendukung untuk app.py: injeksi CSS custom, kartu status,
gauge probabilitas kantuk, dan grafik histori sesi (Plotly) — dipisah dari
app.py supaya app.py tetap fokus pada alur (flow) aplikasi.
"""

from __future__ import annotations

import os
import time
from typing import List

import streamlit as st
import plotly.graph_objects as go


def inject_css(css_path: str):
    if os.path.exists(css_path):
        with open(css_path, "r") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


def status_badge(state: str) -> str:
    mapping = {
        "AWAKE": ("🟢", "TERJAGA", "status-awake"),
        "WARNING": ("🟡", "TANDA AWAL KANTUK", "status-warning"),
        "ALERT": ("🔴", "MENGANTUK — SEGERA ISTIRAHAT", "status-alert"),
        "NO_SIGNAL": ("⚪", "WAJAH TIDAK TERDETEKSI", "status-nosignal"),
    }
    icon, label, css_class = mapping.get(state, ("⚪", state, "status-nosignal"))
    return f"""
    <div class="status-card {css_class}">
        <div class="status-icon">{icon}</div>
        <div class="status-label">{label}</div>
    </div>
    """


def drowsiness_gauge(smoothed_prob: float) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(smoothed_prob * 100, 1),
            number={"suffix": "%", "font": {"size": 34}},
            title={"text": "Skor Kantuk (rata-rata jendela)", "font": {"size": 14}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": "#7c3aed"},
                "steps": [
                    {"range": [0, 35], "color": "#16a34a33"},
                    {"range": [35, 60], "color": "#eab30833"},
                    {"range": [60, 100], "color": "#dc262633"},
                ],
                "threshold": {
                    "line": {"color": "#dc2626", "width": 3},
                    "thickness": 0.8,
                    "value": 60,
                },
            },
        )
    )
    fig.update_layout(
        height=230,
        margin=dict(l=20, r=20, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e5e7eb"},
    )
    return fig


def session_history_chart(history: List[dict]) -> go.Figure:
    """history: list of {'t': epoch_seconds, 'perclos': float, 'state': str}"""
    fig = go.Figure()
    if history:
        t0 = history[0]["t"]
        xs = [round(h["t"] - t0, 1) for h in history]
        ys = [h["perclos"] * 100 for h in history]
        fig.add_trace(
            go.Scatter(
                x=xs, y=ys, mode="lines", name="PERCLOS (%)",
                line=dict(color="#7c3aed", width=2), fill="tozeroy",
                fillcolor="rgba(124,58,237,0.15)",
            )
        )
    fig.update_layout(
        height=260,
        margin=dict(l=30, r=20, t=30, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.03)",
        font={"color": "#e5e7eb"},
        xaxis_title="Detik sejak monitoring dimulai",
        yaxis_title="PERCLOS jendela (%)",
        yaxis=dict(range=[0, 100]),
    )
    return fig


def metric_cards(cols, items: List[tuple]):
    """items: list of (label, value, help_text)"""
    for col, (label, value, help_text) in zip(cols, items):
        with col:
            st.metric(label, value, help=help_text)
