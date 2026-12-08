"""
app.py — Sistem Deteksi Kantuk Pengemudi (versi Streamlit Community Cloud)

Perbedaan utama dari versi lokal:
  * Kamera dibaca di BROWSER pengguna (streamlit-webrtc), bukan cv2.VideoCapture di server.
  * Memakai model & pipeline hasil revisi: YOLO wajah -> crop mata -> CNN (224 px) -> PERCLOS/hysteresis/debounce.
  * Tab hasil revisi (CV per-subjek, latensi, ablasi input) dan tautan ke kuesioner studi pengguna.
"""
import json
import os
import time

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from modules.classifier import DrowsinessClassifier, load_metadata
from modules.detector import YoloFaceDetector, resolve_yolo_weights, roi_mata_boxes
from modules.drowsiness_engine import DrowsinessState
from modules.live import DrowsinessPipeline, LiveParams
from modules.ui_helpers import drowsiness_gauge, inject_css, session_history_chart, status_badge

BASE = os.path.dirname(os.path.abspath(__file__))
MODELS, DATA, ASSETS = (os.path.join(BASE, d) for d in ("models", "data", "assets"))

st.set_page_config(page_title="Deteksi Kantuk Pengemudi", layout="wide", initial_sidebar_state="expanded")
inject_css(os.path.join(ASSETS, "style.css"))


# ----------------------------------------------------------------- util kompatibilitas versi Streamlit
def _stretch(fn, *a, **kw):
    """`use_container_width` dihapus di Streamlit baru (diganti width='stretch'); dukung keduanya."""
    try:
        return fn(*a, width="stretch", **kw)
    except Exception:
        return fn(*a, use_container_width=True, **kw)


def _secret(key, default=None):
    try:
        return st.secrets.get(key, default)
    except Exception:
        return default


# ----------------------------------------------------------------- model (di-cache, dimuat sekali per server)
@st.cache_resource(show_spinner="Memuat YOLO…")
def load_detector():
    path, is_face, note = resolve_yolo_weights(MODELS)
    return YoloFaceDetector(path, is_face), note


@st.cache_resource(show_spinner="Memuat model klasifikasi…")
def load_classifier():
    meta = load_metadata(os.path.join(MODELS, "model_metadata.json"))
    return DrowsinessClassifier(os.path.join(MODELS, "model_terbaik_deteksi_kantuk.weights.h5"), meta), meta


# ----------------------------------------------------------------- sidebar
st.sidebar.markdown("## ⚙️ Pengaturan")
input_mode = st.sidebar.radio(
    "Masukan classifier", ["roi_mata", "wajah"], format_func=lambda x: {"roi_mata": "ROI mata (sesuai pelatihan)", "wajah": "Kotak wajah penuh"}[x],
    help="Model dilatih pada citra MATA (Closed/Open), jadi default-nya crop mata. Kotak wajah penuh tersedia untuk perbandingan (lihat tab Hasil Revisi → ablasi input).")
imgsz = st.sidebar.select_slider("Resolusi YOLO (imgsz)", [224, 320, 416, 640], value=320,
                                 help="Lebih kecil = lebih cepat di CPU server, tetapi deteksi wajah kecil/jauh bisa terlewat.")
conf = st.sidebar.slider("Ambang confidence YOLO", 0.1, 0.9, 0.5, 0.05)
classify_every_n = st.sidebar.slider("Klasifikasi tiap N frame", 1, 15, 5, 1, help="Frame yang diproses server, bukan frame kamera.")
crops_per_batch = st.sidebar.slider("Jumlah wajah terbaik per klasifikasi", 1, 5, 3, 1)
st.sidebar.markdown("#### Ambang temporal")
enter_ratio = st.sidebar.slider("Ambang MULAI alert (PERCLOS)", 0.3, 0.95, 0.60, 0.05)
exit_ratio = st.sidebar.slider("Ambang BERHENTI alert (hysteresis)", 0.05, 0.6, 0.35, 0.05)
min_alert_duration = st.sidebar.slider("Durasi minimum sebelum ALERT (detik)", 0.5, 5.0, 1.5, 0.5)
enable_alarm = st.sidebar.checkbox("🔊 Suara alarm", value=True)
st.sidebar.caption("Ukuran buffer & jumlah frame berlaku setelah kamera di-Stop lalu Start lagi; slider lain berlaku langsung.")

params = LiveParams(imgsz=imgsz, conf=conf, classify_every_n=classify_every_n, crops_per_batch=crops_per_batch,
                    input_mode=input_mode, enter_ratio=enter_ratio, exit_ratio=exit_ratio, min_alert_duration=min_alert_duration)

st.markdown("# Sistem Deteksi Kantuk Pengemudi")
st.markdown('<span class="badge">YOLOv8 wajah</span>&nbsp;<span class="badge">Crop mata</span>&nbsp;'
            '<span class="badge">CNN MobileNetV2</span>&nbsp;<span class="badge">PERCLOS + hysteresis + debounce</span>', unsafe_allow_html=True)
st.write("")

tab_live, tab_rev, tab_study, tab_about = st.tabs(["Live Monitor", "Hasil Revisi", "Studi Pengguna", "Tentang & Batasan"])

# ================================================================= LIVE
with tab_live:
    try:
        from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer
        import av
        webrtc_ok = True
    except Exception as e:  # pustaka belum terpasang
        webrtc_ok = False
        st.error(f"streamlit-webrtc tidak tersedia: {e}")

    try:
        detector, yolo_note = load_detector()
        classifier, meta = load_classifier()
        models_ok = True
    except Exception as e:
        models_ok = False
        st.error(f"Gagal memuat model: {type(e).__name__}: {e}")
        st.info("Periksa log aplikasi (Manage app → Logs). Penyebab umum: versi TensorFlow/Keras berbeda dari Colab, "
                "atau memori server habis. Lihat README_DEPLOY.md bagian Pemecahan masalah.")

    if webrtc_ok and models_ok:
        st.caption(f"Detektor: **{yolo_note}** · Classifier: **{meta.architecture}** ({meta.dataset}, {meta.img_size}px, label positif = {meta.label_positif}) · "
                   f"Dipilih karena: {meta.alasan_pemilihan or '—'}")
        st.info("Klik **START**, izinkan kamera di browser, lalu hadapkan wajah ke kamera dengan pencahayaan cukup. "
                "Video diproses di server (CPU), jadi FPS rendah adalah hal normal — lihat panel kinerja di kanan.")

        class Processor(VideoProcessorBase):
            def __init__(self):
                self.pipe = DrowsinessPipeline(detector, classifier, params)

            def recv(self, frame):
                img = frame.to_ndarray(format="bgr24")
                return av.VideoFrame.from_ndarray(self.pipe.process(img), format="bgr24")

        ice = _secret("ice_servers")
        ice_servers = [{"urls": ["stun:stun.l.google.com:19302"]}]
        if ice:
            ice_servers = [{**dict(s), "urls": list(s["urls"]) if not isinstance(s["urls"], str) else s["urls"]} for s in ice]

        col_v, col_s = st.columns([2.1, 1])
        with col_v:
            ctx = webrtc_streamer(
                key="drowsiness", mode=WebRtcMode.SENDRECV, video_processor_factory=Processor, async_processing=True,
                rtc_configuration={"iceServers": ice_servers},
                media_stream_constraints={"video": {"width": {"ideal": 640}, "height": {"ideal": 480}, "frameRate": {"ideal": 15}}, "audio": False},
            )
            hist_ph = st.empty()
        with col_s:
            status_ph, gauge_ph, perf_ph, alarm_ph = st.empty(), st.empty(), st.empty(), st.empty()

        last_audio = 0.0
        while ctx.state.playing:
            proc = ctx.video_processor
            if proc is not None:
                proc.pipe.update_params(params)
                s = proc.pipe.snapshot()
                status_ph.markdown(status_badge(s["state"]), unsafe_allow_html=True)
                _stretch(gauge_ph.plotly_chart, drowsiness_gauge(s["smoothed_prob"]))
                with perf_ph.container():
                    a, b = st.columns(2)
                    a.metric("PERCLOS jendela", f"{s['perclos'] * 100:.0f}%")
                    b.metric("Jumlah alert", s["alert_count"])
                    c, d = st.columns(2)
                    c.metric("Rasio deteksi wajah", f"{s['detect_ratio'] * 100:.0f}%")
                    d.metric("FPS terproses", "–" if s["fps"] != s["fps"] else f"{s['fps']:.1f}")
                    f = lambda v: "–" if v != v else f"{v:.0f} ms"
                    st.caption(f"Rata-rata per frame: YOLO {f(s['ms_yolo'])} · CNN {f(s['ms_cnn'])} · total {f(s['ms_total'])}")
                    if s["error"]:
                        st.warning(s["error"])
                if enable_alarm and s["state"] == DrowsinessState.ALERT.value and time.time() - last_audio > 2.0:
                    last_audio = time.time()
                    alarm_ph.audio(os.path.join(ASSETS, "alarm.wav"), autoplay=True)
                elif s["state"] != DrowsinessState.ALERT.value:
                    alarm_ph.empty()
                if len(s["history"]) > 5:
                    _stretch(hist_ph.plotly_chart, session_history_chart(s["history"]))
            time.sleep(0.5)

        # ---- cadangan: satu foto (bila WebRTC tidak tersambung di jaringan Anda)
        with st.expander("Cadangan: analisis satu foto (tanpa WebRTC)"):
            st.caption("Hanya satu frame, tanpa keputusan temporal — untuk memastikan model & crop mata bekerja. Bukan deteksi kantuk.")
            shot = st.camera_input("Ambil foto wajah")
            if shot is not None:
                img = cv2.imdecode(np.frombuffer(shot.getvalue(), np.uint8), cv2.IMREAD_COLOR)
                det = detector.detect(img, imgsz=imgsz, conf=conf)
                if not det.found:
                    st.warning("Wajah tidak terdeteksi.")
                else:
                    x1, y1, x2, y2 = det.bbox
                    face = img[y1:y2, x1:x2]
                    from modules.detector import roi_mata
                    crops = roi_mata(face) if input_mode == "roi_mata" else [face]
                    p = classifier.predict_mean(crops)
                    vis = img.copy()
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (94, 197, 34), 2)
                    if input_mode == "roi_mata":
                        for ex1, ey1, ex2, ey2 in roi_mata_boxes(x2 - x1, y2 - y1):
                            cv2.rectangle(vis, (x1 + ex1, y1 + ey1), (x1 + ex2, y1 + ey2), (255, 180, 0), 2)
                    _stretch(st.image, cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
                    st.metric("P(Closed/Drowsy) satu frame", f"{p:.2f}")

# ================================================================= HASIL REVISI
with tab_rev:
    st.markdown("## Hasil eksperimen revisi (dari notebook Colab)")
    st.caption("Angka di bawah dibaca dari berkas keluaran notebook di folder `data/` — bukan dihitung ulang oleh aplikasi ini.")

    def csv(name):
        p = os.path.join(DATA, name)
        return pd.read_csv(p) if os.path.exists(p) else None

    cv = csv("ringkasan_cv.csv")
    if cv is not None:
        st.markdown("**Cross-validation berkelompok & berulang** (rata-rata ± SD [CI 95%], 15 lipatan per baris)")
        _stretch(st.dataframe, cv)
    pr = csv("uji_berpasangan.csv")
    if pr is not None:
        st.markdown("**Uji berpasangan EfficientNetB0 − MobileNetV2** (Wilcoxon)")
        _stretch(st.dataframe, pr)
    c1, c2 = st.columns(2)
    for col, f, cap in ((c1, "boxplot_cv.png", "Sebaran skor per lipatan"), (c2, "confusion_oof.png", "Confusion matrix (out-of-fold)")):
        p = os.path.join(DATA, f)
        if os.path.exists(p):
            _stretch(col.image, p, caption=cap)
    ab = csv("ablasi_input.csv")
    if ab is not None:
        st.markdown("**Ablasi masukan classifier** (model mata diuji pada wajah DDD → evaluasi lintas-dataset)")
        _stretch(st.dataframe, ab)
    lt = csv("benchmark_latensi.csv")
    if lt is not None:
        st.markdown("**Latensi & throughput per tahap** (perangkat saat benchmark di Colab, bukan server aplikasi ini)")
        _stretch(st.dataframe, lt.round(2))
    try:
        meta_json = json.load(open(os.path.join(MODELS, "model_metadata.json")))
        st.markdown("**Model yang dipakai aplikasi (single split subjek-uji)**")
        st.json(meta_json)
    except Exception:
        pass

# ================================================================= STUDI PENGGUNA
with tab_study:
    st.markdown("## Studi pengguna: evaluasi bentuk peringatan")
    url = _secret("STUDY_URL", "")
    if url:
        st.link_button("Buka kuesioner di tab baru", url)
        try:
            import streamlit.components.v1 as components
            components.iframe(url, height=900, scrolling=True)
        except Exception:
            pass
        st.caption("Jika bingkai di atas kosong, gunakan tombol di atas (sebagian browser memblokir pengukuran bunyi di dalam iframe).")
    else:
        st.info("Atur `STUDY_URL` di Secrets aplikasi (Manage app → Settings → Secrets) dengan alamat web kuesioner, mis. "
                "`STUDY_URL = \"https://studi-kantuk.pages.dev\"`.")

# ================================================================= TENTANG
with tab_about:
    st.markdown("""
## Alur sistem
1. **YOLOv8 wajah** menemukan kotak wajah pada tiap frame.
2. **Buffer geser** menyimpan 20 frame terakhir; sinyal dianggap andal bila ≥ 40% frame berisi wajah; dipilih wajah terbaik (confidence + ketajaman).
3. **Crop mata** memotong dua area mata secara geometrik dari kotak wajah, lalu **CNN** (MobileNetV2, 224 px) memberi P(Closed/Drowsy).
4. **Mesin keputusan**: PERCLOS pada jendela 6 detik + hysteresis (masuk 0,60 / keluar 0,35) + debounce 1,5 detik → AWAKE / WARNING / ALERT / NO_SIGNAL.

## Batasan (jujur)
- Demo ini berjalan di **CPU server bersama**; FPS jauh di bawah GPU. Angka latensi resmi ada di tab *Hasil Revisi* dan berasal dari benchmark terpisah.
- Classifier dilatih pada citra mata dataset publik (Yawn_Eye). Pada evaluasi lintas-dataset (wajah DDD) kinerjanya mendekati acak — lihat ablasi di tab *Hasil Revisi*. Hasil CV Yawn_Eye tinggi, tetapi belum tentu mewakili kondisi berkendara nyata.
- Ambang temporal (0,60 / 0,35 / 1,5 s) adalah nilai awal; validasi pada video nyata mengikuti notebook (sel 11–12).
- Ini alat bantu, bukan alat medis. Berhentilah dan beristirahat bila lelah, apa pun status yang tampil.
""")
