# Deploy ke Streamlit Community Cloud

## 0. Sebelum apa pun
- **Jangan** unggah `kaggle.json` (kunci akun Kaggle). `.gitignore` di sini sudah mengecualikannya. Jika pernah ter-push ke GitHub, buat token baru di Kaggle.
- Paket ini memakai **model hasil revisi** (`models/model_terbaik_deteksi_kantuk.weights.h5` + `model_metadata.json`, MobileNetV2 224 px), bukan model versi pertama.
  Model lama (160 px) tidak kompatibel dengan kode ini.

## 1. Langkah
1. Buat repo GitHub baru, unggah **seluruh isi folder ini** (bobot 11 MB + `yolov8n.pt` 6,5 MB masih di bawah batas GitHub).
2. share.streamlit.io → *Create app* → pilih repo, branch `main`, file utama `app.py`.
3. *Advanced settings* → **Python 3.12** (3.11 juga boleh) → tempel isi `.streamlit/secrets.toml.example` ke *Secrets* (isi `STUDY_URL`).
4. Deploy. Build pertama lama karena TensorFlow + PyTorch; first-run mengunduh model wajah YOLO dari Hugging Face (`arnabdhar/YOLOv8-Face-Detection`, sumber komunitas, periksa lisensinya untuk publikasi). Bila gagal, aplikasi memakai `yolov8n.pt` (COCO, kotak 'person' bagian atas) dan menuliskannya di bagian atas tab Live Monitor.

## 2. Hal yang BELUM teruji (saya tidak punya TensorFlow/Streamlit/kamera di lingkungan kerja)
Logika pipeline (buffer → crop mata → keputusan temporal → ALERT/pulih/NO_SIGNAL) sudah diuji dengan detektor & classifier tiruan. Yang belum bisa diuji dan perlu Anda cek saat pertama kali jalan:
- **Pemuatan bobot**: `modules/classifier.py` membangun ulang arsitektur sama persis dengan `bangun_model` di notebook. Jika muncul error *shape/layer mismatch*, samakan versi TensorFlow/Keras dengan Colab (lihat komentar di `requirements.txt`).
- **WebRTC**: bila tombol START tidak pernah tersambung (jaringan kampus/seluler), tambahkan server TURN lewat Secrets (contoh ada di berkas secrets). Sementara itu, gunakan expander *Cadangan: analisis satu foto*.
- **Memori/CPU**: paket gratis berbagi sumber daya. Jika aplikasi "oh no / resource limits", kemungkinan TensorFlow + PyTorch + YOLO melebihi batas. Opsi: Hugging Face Spaces (RAM lebih besar; struktur folder ini bisa dipakai apa adanya dengan SDK Streamlit), Google Cloud Run, atau VPS kecil.
- Tombol `use_container_width` → `width="stretch"` ditangani otomatis untuk berbagai versi Streamlit.

## 3. Untuk naskah
Demo cloud ini **bukan** sumber angka latensi. Gunakan `benchmark_latensi.csv` dari notebook (perangkat dan kondisi yang dicatat), dan laporkan FPS server demo hanya sebagai ilustrasi.
