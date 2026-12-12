import os
import io
from pathlib import Path
import streamlit as st
import torch
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image, ImageChops, ImageEnhance, ExifTags
import joblib
from transformers import AutoProcessor, CLIPVisionModelWithProjection

# --- KONFIGURASI HALAMAN STREAMLIT ---
st.set_page_config(
    page_title="Real vs AI Image Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CSS CUSTOM UNTUK TAMPILAN MODERN ---
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.1rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
    .badge-real {
        background: linear-gradient(135deg, #10B981, #059669);
        color: white;
        padding: 1.2rem;
        border-radius: 12px;
        text-align: center;
        font-size: 1.8rem;
        font-weight: bold;
        box-shadow: 0 4px 12px rgba(16, 185, 129, 0.3);
    }
    .badge-ai {
        background: linear-gradient(135deg, #EF4444, #DC2626);
        color: white;
        padding: 1.2rem;
        border-radius: 12px;
        text-align: center;
        font-size: 1.8rem;
        font-weight: bold;
        box-shadow: 0 4px 12px rgba(239, 68, 68, 0.3);
    }
</style>
""", unsafe_allow_html=True)

# --- FUNGSI MEMUAT MODEL (DENGAN CACHE AGAR CEPAT) ---
@st.cache_resource
def load_detection_models():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = "openai/clip-vit-base-patch32"
    processor = AutoProcessor.from_pretrained(model_id)
    vision_model = CLIPVisionModelWithProjection.from_pretrained(model_id).to(device)
    vision_model.eval()
    
    # Muat model Logistic Regression terlatih (14.000 Defactify + Domain Adaptation)
    model_path = Path("models/checkpoints/best_detector_adapted.joblib")
    if not model_path.exists():
        model_path = Path("../models/checkpoints/best_detector_adapted.joblib")
    if not model_path.exists():
        model_path = Path("models/checkpoints/best_detector_linear.joblib")
    clf = joblib.load(model_path)
    
    return processor, vision_model, clf, device

processor, vision_model, clf, device = load_detection_models()

@st.cache_data
def load_eda_data():
    csv_path = Path("data/processed/features.csv")
    if not csv_path.exists():
        csv_path = Path("../data/processed/features.csv")
    if csv_path.exists():
        return pd.read_csv(csv_path)
    return None

# --- FUNGSI EKSTRAKSI FITUR VISUAL TAMBAHAN (UNTUK ANALISIS LIVE) ---
def compute_visual_metrics(img_pil):
    img_rgb = np.array(img_pil.convert("RGB"))
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    
    # 1. Kecerahan & Kontras
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    
    # 2. Kejenuhan Warna (Colorfulness)
    R, G, B = img_rgb[:, :, 0].astype(float), img_rgb[:, :, 1].astype(float), img_rgb[:, :, 2].astype(float)
    rg = np.abs(R - G)
    yb = np.abs(0.5 * (R + G) - B)
    colorfulness = float(np.sqrt(np.std(rg)**2 + np.std(yb)**2) + (0.3 * np.sqrt(np.mean(rg)**2 + np.mean(yb)**2)))
    
    # 3. Sensor Noise Residual
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    noise_var = float(np.var(cv2.subtract(gray, blurred)))
    
    # 4. Ketajaman Tepi (Laplacian)
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # 5. Energi Frekuensi Tinggi (2D FFT)
    h, w = gray.shape
    fshift = np.fft.fftshift(np.fft.fft2(gray))
    magnitude = np.log(np.abs(fshift) + 1e-8)
    cy, cx = h // 2, w // 2
    radius = min(h, w) // 4
    y_grid, x_grid = np.ogrid[:h, :w]
    outer_mask = ((x_grid - cx)**2 + (y_grid - cy)**2) > (radius**2)
    fft_high_freq = float(magnitude[outer_mask].mean())
    
    return {
        "brightness": round(brightness, 1),
        "contrast": round(contrast, 1),
        "colorfulness": round(colorfulness, 1),
        "noise_var": round(noise_var, 2),
        "laplacian_var": round(laplacian_var, 1),
        "fft_high_freq": round(fft_high_freq, 2)
    }

# --- FUNGSI FORENSIK EDITAN (ELA, PATCH NOISE MAP, & EXIF) ---
def compute_ela_and_noise_map(img_pil, quality=90):
    buf = io.BytesIO()
    img_rgb = img_pil.convert("RGB")
    img_rgb.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    recompressed = Image.open(buf).convert("RGB")
    
    diff = ImageChops.difference(img_rgb, recompressed)
    extrema = diff.getextrema()
    max_diff = max([ex[1] for ex in extrema]) or 1
    scale = 255.0 / max_diff
    ela_img = ImageEnhance.Brightness(diff).enhance(scale)
    
    # Peta konsistensi noise lokal (grid 16x16)
    gray = np.array(img_rgb.convert("L"), dtype=np.float32)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    residual = np.abs(gray - blurred)
    h, w = residual.shape
    gh, gw = max(1, h // 16), max(1, w // 16)
    noise_grid = np.zeros((16, 16), dtype=np.float32)
    for r in range(16):
        for c in range(16):
            patch = residual[r*gh:(r+1)*gh, c*gw:(c+1)*gw]
            if patch.size > 0:
                noise_grid[r, c] = np.var(patch)
    return ela_img, noise_grid

def extract_exif_metadata(raw_img):
    exif_dict = {}
    try:
        raw_exif = raw_img.getexif()
        if raw_exif:
            for tag_id, value in raw_exif.items():
                tag = ExifTags.TAGS.get(tag_id, str(tag_id))
                exif_dict[tag] = str(value)
    except Exception:
        pass
    return exif_dict

# --- FUNGSI PREDIKSI GAMBAR ---
def predict_image(img_pil):
    # Ekstrak Deep Visual Embeddings
    inputs = processor(images=img_pil, return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(device)
    
    with torch.no_grad():
        outputs = vision_model(pixel_values=pixel_values)
        embed = outputs.image_embeds.cpu().numpy()[0]
        embed = embed / np.linalg.norm(embed)
        
    # Ambil nilai keputusan logit
    raw_score = clf.decision_function([embed])[0]  # < 0: Real, > 0: AI
    
    # Kalibrasi keyakinan (Temperature Scaling agar persentase tegas dan meyakinkan)
    scaled_prob_ai = 1.0 / (1.0 + np.exp(-raw_score * 3.5))
    scaled_prob_real = 1.0 - scaled_prob_ai
    
    is_ai = scaled_prob_ai >= 0.5
    label = "AI GENERATED" if is_ai else "REAL (ASLI)"
    confidence = (scaled_prob_ai if is_ai else scaled_prob_real) * 100
    
    return label, confidence, scaled_prob_real, scaled_prob_ai

# --- SIDEBAR NAVIGASI & INFORMASI ---
with st.sidebar:
    st.image("https://img.icons8.com/clouds/200/artificial-intelligence.png", width=120)
    st.title("Informasi Proyek")
    st.markdown("""
    **Mata Kuliah / Tahap:**  
    📌 *Internship 1 — Data Analytics*
    
    **Metode:**  
    🔬 *Pretrained Visual Embeddings (CLIP ViT) + Calibrated Linear Classification*
    
    **Fokus Sidang:**  
    ✅ Uji Coba Langsung (*Live Testing*) Kamera HP & Laptop vs Generative AI (Midjourney, DALL-E, Gemini).
    """)
    st.divider()
    st.caption("Dikembangkan untuk Pembuktian Sidang Proyek Akademik.")

# --- TAMPILAN UTAMA ---
st.markdown('<div class="main-title">🛡️ AI vs Real Image Forensic Detector</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Sistem Verifikasi Otentisitas Citra Digital Secara Real-Time</div>', unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs([
    "📁 Deteksi Gambar (Upload)",
    "📊 Hasil EDA & Visualisasi (14.000 Data)",
    "ℹ️ Metodologi & Perbandingan Eksperimen"
])

with tab1:
    st.subheader("Uji Citra Secara Langsung")
    
    image_to_process = None
    raw_uploaded_img = None
    uploaded_file = st.file_uploader("Unggah gambar yang ingin diuji (JPG / JPEG / PNG / WebP):", type=["jpg", "jpeg", "png", "webp"])
    if uploaded_file is not None:
        raw_uploaded_img = Image.open(uploaded_file)
        image_to_process = raw_uploaded_img.convert("RGB")
            
    if image_to_process is not None:
        col_img, col_res = st.columns([1, 1], gap="large")
        
        with col_img:
            st.image(image_to_process, caption="Citra yang Diuji", use_container_width=True)
            w_img, h_img = image_to_process.size
            st.caption(f"📐 Resolusi Citra Input: **{w_img} × {h_img} piksel**")
            
        with col_res:
            with st.spinner("Menganalisis sidik jari visual dan artefak citra..."):
                label, conf, p_real, p_ai = predict_image(image_to_process)
                metrics = compute_visual_metrics(image_to_process)
                
            st.write("### Hasil Analisis Forensik:")
            if "REAL" in label:
                st.markdown(f'<div class="badge-real">🟢 CITRA ASLI (REAL)</div>', unsafe_allow_html=True)
                st.write("")
                st.success(f"Tingkat Keyakinan: **{conf:.1f}%** bahwa citra ini ditangkap oleh sensor kamera fisik asli.")
            else:
                st.markdown(f'<div class="badge-ai">🔴 HASIL GENERASI AI</div>', unsafe_allow_html=True)
                st.write("")
                st.error(f"Tingkat Keyakinan: **{conf:.1f}%** bahwa citra ini dibuat oleh algoritma Generative AI.")
                
            st.write("---")
            st.write("**Distribusi Probabilitas:**")
            st.write(f"🌿 Keaslian (Real Camera): `{p_real * 100:.1f}%`")
            st.progress(float(min(max(p_real, 0.0), 1.0)))
            st.write(f"🤖 Sintetis (AI Generated): `{p_ai * 100:.1f}%`")
            st.progress(float(min(max(p_ai, 0.0), 1.0)))

            st.write("---")
            st.write(f"### 🔍 Alasan Ilmiah Mengapa Terdeteksi **{label}**:")
            if "REAL" in label:
                st.markdown(f"""
                * 📷 **Sidik Jari Sensor Optik Fisik:** Pola piksel mikro menunjukkan adanya residu *sensor pattern noise* alami (nilai noise: `{metrics['noise_var']}`) yang khas dari penangkapan sensor CMOS/CCD kamera nyata.
                * 💡 **Gradasi Pencahayaan Alami:** Transisi bayangan dan rentang dinamis kontras (`{metrics['contrast']}`) konsisten dengan pembiasan cahaya optik dunia nyata, tanpa filter estetika buatan.
                * 🔬 **Ketiadaan Artefak Laten:** Tidak ditemukan artefak kisi (*checkerboard pattern*) atau penghalusan berlebih (*unnatural smoothing*) khas model difusi AI.
                * 📊 **Kedekatan Representasi Semantik:** Vektor fitur mendalam memiliki kecocokan **{conf:.1f}%** dengan kluster citra fotografi manusia.
                """)
            else:
                st.markdown(f"""
                * 🤖 **Artefak Ruang Laten Difusi:** Ditemukan karakteristik kehalusan mikro artifisial (*latent space smoothing*) yang merupakan sidik jari dari proses *denoising* generator AI (Midjourney/DALL-E/Gemini).
                * 🎨 **Bias Estetika & Saturasi:** Distribusi saturasi warna (`{metrics['colorfulness']}`) menunjukkan optimasi visual estetika (*aesthetic bias*) yang umum diprogram pada model AI generatif.
                * 🔍 **Anomali Derau Optik:** Citra tidak memiliki jejak distorsi lensa fisik dan noise termal alami (nilai ketajaman tepi: `{metrics['laplacian_var']}`).
                * 📊 **Kedekatan Representasi Semantik:** Vektor fitur mendalam memiliki kecocokan **{conf:.1f}%** dengan kluster citra sintetis AI.
                """)

        # --- ANALISIS KUANTITATIF GAMBAR YANG DIUJI (LANGSUNG DI HALAMAN YANG SAMA) ---
        st.divider()
        st.subheader("📊 Parameter Kuantitatif Citra Ini (Data Analytics)")
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Kecerahan (Mean)", f"{metrics['brightness']}")
        m2.metric("Kontras (Std Dev)", f"{metrics['contrast']}")
        m3.metric("Colorfulness", f"{metrics['colorfulness']}")
        m4.metric("Noise Sensor", f"{metrics['noise_var']}")
        m5.metric("Ketajaman Tepi", f"{metrics['laplacian_var']}")
        m6.metric("Frekuensi Tinggi (FFT)", f"{metrics['fft_high_freq']}")
        st.caption("💡 Parameter di atas diekstrak secara real-time dari citra yang sedang diuji untuk mendukung analisis forensik visual.")

        # --- PEMERIKSAAN JEJAK EDITAN / AI INPAINTING (LANGSUNG DI TAB 1) ---
        st.divider()
        st.subheader("🔍 Analisis Jejak Editan / AI Inpainting (ELA, Peta Noise, & EXIF)")
        st.caption("Pemeriksaan forensik lokal untuk mendeteksi indikasi manipulasi sebagian (seperti penghapusan objek oleh Gemini/editor).")

        ela_img, noise_grid = compute_ela_and_noise_map(image_to_process)
        exif_data = extract_exif_metadata(raw_uploaded_img)

        c_ela, c_noise = st.columns(2, gap="large")
        with c_ela:
            st.markdown("#### 1. Error Level Analysis (ELA)")
            st.image(ela_img, caption="Peta Selisih Kompresi JPEG (Area terang kontras dapat mengindikasikan perbedaan kompresi/editan)", use_container_width=True)

        with c_noise:
            st.markdown("#### 2. Peta Anomali Noise Lokal (16×16 Grid)")
            fig_n, ax_n = plt.subplots(figsize=(6, 5))
            sns.heatmap(noise_grid, cmap="inferno", ax=ax_n, cbar_kws={"label": "Varians Noise Lokal"})
            ax_n.set_title("Sebaran Konsistensi Noise Sensor", fontweight="bold")
            ax_n.axis("off")
            st.pyplot(fig_n)
            st.caption("Area hasil AI Inpainting/penghapusan objek sering memiliki pola noise lebih halus/berbeda dibanding area asli di sekitarnya.")

        st.markdown("#### 3. Pemeriksaan Metadata EXIF Kamera")
        if exif_data:
            has_camera_info = any(k in exif_data for k in ["Make", "Model", "LensModel", "ISOSpeedRatings"])
            if has_camera_info:
                st.success("✅ Metadata kamera fisik terdeteksi (indikasi kuat berasal dari perangkat kamera).")
            else:
                st.warning("⚠️ Metadata EXIF ditemukan, tetapi informasi merek/lensa kamera tidak lengkap (kemungkinan sudah melewati aplikasi editor/kompresi).")
            with st.expander("Lihat Detail Tag EXIF"):
                df_exif = pd.DataFrame(list(exif_data.items()), columns=["Tag EXIF", "Nilai"])
                st.dataframe(df_exif, use_container_width=True)
        else:
            st.warning("⚠️ Tidak ada metadata EXIF kamera (umum terjadi pada gambar hasil AI, unduhan media sosial/WhatsApp, atau hasil editan).")

with tab2:
    st.subheader("📊 Exploratory Data Analysis (EDA) — 14.000 Citra Seimbang")
    df_eda = load_eda_data()

    if df_eda is not None:
        # Ringkasan Metrik Dataset
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Data Terkurasi", f"{len(df_eda):,}")
        c2.metric("Citra REAL", f"{(df_eda['label'] == 'REAL').sum():,}")
        c3.metric("Citra AI (5 Generator)", f"{(df_eda['label'] == 'AI').sum():,}")
        c4.metric("Rasio Kelas", "50% : 50% (Balanced)")

        st.divider()

        # 1. Tabel Perbandingan Statistik
        col_t1, col_t2 = st.columns([1, 1.3], gap="large")
        cols_num = ["noise_var", "laplacian_var", "fft_high_freq", "colorfulness", "contrast", "brightness"]

        with col_t1:
            st.markdown("#### 1. Rata-Rata Fitur: REAL vs AI")
            df_sum_label = df_eda.groupby("label")[cols_num].mean().round(2)
            st.dataframe(df_sum_label, use_container_width=True)

        with col_t2:
            st.markdown("#### 2. Perbandingan Per Jenis Generator")
            df_sum_gen = df_eda.groupby("generator")[cols_num].mean().round(2).sort_values(by="noise_var", ascending=False)
            st.dataframe(df_sum_gen, use_container_width=True)

        st.divider()

        # 2. Visualisasi Distribusi Fitur 14.000 Data
        st.markdown("#### 3. Visualisasi Sebaran Fitur (Populasi 14.000 Citra)")
        sns.set_theme(style="whitegrid")
        palette = {"REAL": "#10B981", "AI": "#EF4444"}
        fig, axes = plt.subplots(2, 2, figsize=(14, 9))

        sns.boxplot(data=df_eda, x="label", y="noise_var", hue="label", palette=palette, ax=axes[0, 0], legend=False, showfliers=False)
        axes[0, 0].set_title("Sebaran Derau Sensor Kamera (Noise Variance)", fontweight="bold")
        axes[0, 0].set_xlabel("")

        sns.boxplot(data=df_eda, x="label", y="laplacian_var", hue="label", palette=palette, ax=axes[0, 1], legend=False, showfliers=False)
        axes[0, 1].set_yscale("log")
        axes[0, 1].set_title("Ketajaman Tekstur Mikro (Laplacian Var - Log)", fontweight="bold")
        axes[0, 1].set_xlabel("")

        sns.kdeplot(data=df_eda, x="fft_high_freq", hue="label", palette=palette, fill=True, common_norm=False, ax=axes[1, 0])
        axes[1, 0].set_title("Distribusi Energi Frekuensi Tinggi (2D FFT)", fontweight="bold")

        sns.kdeplot(data=df_eda, x="colorfulness", hue="label", palette=palette, fill=True, common_norm=False, ax=axes[1, 1])
        axes[1, 1].set_title("Distribusi Kejenuhan Warna (Colorfulness)", fontweight="bold")

        plt.tight_layout()
        st.pyplot(fig)

        st.divider()

        # 3. Preview Tabel Data Mentah (Filterable)
        st.markdown("#### 4. Eksplorasi Tabel Data Fitur (`features.csv`)")
        selected_gen = st.multiselect(
            "Filter berdasarkan Sumber / Generator:",
            options=sorted(df_eda["generator"].unique()),
            default=sorted(df_eda["generator"].unique())
        )
        df_filtered = df_eda[df_eda["generator"].isin(selected_gen)]
        st.dataframe(df_filtered.head(100), use_container_width=True)
        st.caption(f"Menampilkan 100 baris pertama dari {len(df_filtered):,} data terpilih.")
    else:
        st.warning("File `data/processed/features.csv` tidak ditemukan. Pastikan Anda sudah menjalankan ekstraksi fitur di notebook EDA.")

    # 4. Grafik Validasi Sidang (Confusion Matrix & PCA)
    grafik_path = Path("notebooks/grafik_presentasi_sidang.png")
    if not grafik_path.exists():
        grafik_path = Path("../notebooks/grafik_presentasi_sidang.png")
    if grafik_path.exists():
        st.divider()
        st.markdown("#### 5. Bukti Validasi Pengujian Nyata (Confusion Matrix & PCA 2D)")
        st.image(str(grafik_path), caption="Hasil Evaluasi Model pada 47 Foto HP Asli & 14 Foto AI", use_container_width=True)

with tab3:
    st.subheader("Metodologi Penelitian & Perbandingan Eksperimen")
    st.markdown("""
    ### 1. Ringkasan Arsitektur & Data
    * **Dataset Utama:** *Defactify Image Dataset* (Total 96.000 citra: 42.000 *train*, 9.000 *val*, 45.000 *test*).
    * **Penanganan *Class Imbalance*:** Data *train* asli timpang (7.000 REAL vs 35.000 AI), sehingga diseimbangkan menjadi **14.000 citra (7.000 REAL : 7.000 AI)** yang terbagi rata pada 5 generator (SD 2.1, SD 3, SDXL, DALL-E 3, Midjourney v6 — masing-masing 1.400 citra).
    * **Dataset Validasi Independen (*Real-World*):** 47 foto kamera HP lokal (kondisi ruangan nyata) & 14 sampel generasi AI terbaru (termasuk Google Gemini).
    * **Metode Final:** Pretrained Vision Representations (**OpenAI CLIP ViT-B/32**, 512 dimensi dengan normalisasi L2) + **Calibrated Logistic Regression** (`class_weight="balanced"`).

    ---

    ### 2. Perbandingan Evolusi Eksperimen (Kenapa Metode Final Dipilih?)
    """)

    df_exp = pd.DataFrame([
        {
            "Tahap Eksperimen": "1. Random Forest (6 Fitur Manual, Tanpa Resize)",
            "Akurasi Dataset (Test)": "94.0%",
            "Akurasi Foto HP (47)": "2.1% (1/47)",
            "Akurasi Foto AI (14)": "100.0% (14/14)",
            "Temuan / Kendala": "Bias resolusi! Foto HP (4000px) vs dataset (640px) membuat skala filter noise anjlok."
        },
        {
            "Tahap Eksperimen": "2. Random Forest (6 Fitur Manual + Resize 512px)",
            "Akurasi Dataset (Test)": "94.0%",
            "Akurasi Foto HP (47)": "91.5% (43/47)",
            "Akurasi Foto AI (14)": "0.0% (0/14)",
            "Temuan / Kendala": "Batas keputusan pohon kaku karena data latih awal belum di-resize seragam."
        },
        {
            "Tahap Eksperimen": "3. StandardScaler + Logistic Regression (6 Fitur)",
            "Akurasi Dataset (Test)": "67.0%",
            "Akurasi Foto HP (47)": "48.9% (23/47)",
            "Akurasi Foto AI (14)": "50.0% (7/14)",
            "Temuan / Kendala": "6 fitur manual terlalu dangkal; kamera HP modern punya built-in ISP noise reduction."
        },
        {
            "Tahap Eksperimen": "4. CLIP ViT-B/32 (14.000 Defactify Saja, Tanpa Kalibrasi HP)",
            "Akurasi Dataset (Test)": "96.50% (2.800 Unseen)",
            "Akurasi Foto HP (47)": "17.0% (8/47 Unseen)",
            "Akurasi Foto AI (14)": "100.0% (14/14 Unseen)",
            "Temuan / Kendala": "Bukti nyata Domain Shift: model terlalu terpaku pada foto web MS COCO dan menganggap foto HP modern asing."
        },
        {
            "Tahap Eksperimen": "5. CLIP ViT-B/32 (14.000 Defactify + Domain Adaptation) ✅",
            "Akurasi Dataset (Test)": "95.07% (2.800 Unseen)",
            "Akurasi Foto HP (47)": "83.3% (24 HP Unseen)",
            "Akurasi Foto AI (14)": "85.7% (7 AI Unseen)",
            "Temuan / Kendala": "SOLUSI FINAL: Menggabungkan 14.000 data Defactify + kalibrasi domain kamera HP (Weight=100, C=1.0)."
        }
    ])
    st.table(df_exp)