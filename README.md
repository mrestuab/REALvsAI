# 🛡️ Real vs AI-Generated Image Detector

Proyek deteksi gambar asli (*Real*) vs gambar sintetis buatan kecerdasan buatan (*AI Generated*). Proyek ini dirancang khusus agar tangguh terhadap pengujian langsung (*live testing*) saat sidang menggunakan kamera HP atau webcam laptop.

---

## 📁 Struktur Folder Proyek

```text
REALvsAI/
│
├── data/
│   ├── raw/                       # Tempat unduhan dataset mentah (misal: Defactify parquet/zip)
│   │   └── defactify/
│   ├── processed/                 # Dataset siap latih (Train & Validation)
│   │   ├── train/
│   │   │   ├── real/             # Kumpulan gambar Real untuk training
│   │   │   └── ai/               # Kumpulan gambar AI untuk training
│   │   └── val/
│   │       ├── real/             # Kumpulan gambar Real untuk validasi
│   │       └── ai/               # Kumpulan gambar AI untuk validasi
│   └── test_live/                 # Kumpulan foto simulasi uji coba sidang
│       ├── real_phone/           # 📌 TARUH 30-50 FOTO HP / KAMERA ASLI DI SINI
│       └── ai_generated/         # 📌 TARUH 10-20 CONTOH FOTO AI (Midjourney/DALL-E) DI SINI
│
├── models/
│   └── checkpoints/              # Tempat penyimpanan bobot model terbaik (.pth)
│
├── notebooks/                     # Eksplorasi data & visualisasi (Jupyter Notebook)
│
├── src/                           # Modul kode utama
│   ├── __init__.py
│   ├── config.py                 # Konfigurasi path, hyperparameter, & device (GPU/CPU)
│   ├── dataset.py                # DataLoader & augmentasi Albumentations (Noise, JPEG, Blur)
│   ├── model.py                  # Arsitektur classifier (ConvNeXt / CLIP / EfficientNet)
│   ├── train.py                  # Script pelatihan & validasi model
│   ├── evaluate.py               # Evaluasi metrik (Confusion Matrix, Precision, Recall, F1)
│   └── inference.py              # Engine prediksi untuk single image / stream
│
├── app.py                         # Dashboard Web Streamlit untuk Live Demo Sidang
├── requirements.txt               # Daftar pustaka / dependencies Python
├── .gitignore                     # Filter file yang tidak perlu masuk Git (data besar/weights)
└── README.md                      # Dokumentasi proyek
```

---

## 🚀 Panduan Memulai

### 1. Menyiapkan Virtual Environment
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate
```

### 2. Menginstal Dependencies
```bash
pip install -r requirements.txt
```
*(Catatan: Jika memiliki GPU NVIDIA, disarankan menginstal PyTorch dengan CUDA sesuai versi driver NVIDIA Anda).*

### 3. Persiapan Data Live Testing (Wajib untuk Sidang)
* Masukkan **30–50 foto asli** yang Anda jepret sendiri dari HP/webcam ke: `data/test_live/real_phone/`.
* Masukkan **10–20 gambar hasil generate AI terbaru** ke: `data/test_live/ai_generated/`.
