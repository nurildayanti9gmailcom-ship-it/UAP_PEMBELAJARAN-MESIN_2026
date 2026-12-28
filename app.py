import json
import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from PIL import Image
import pandas as pd

# Konfigurasi halaman web
st.set_page_config(
    page_title="ClassRoomSense AI",
    page_icon="🎓",
    layout="wide"
)

# Styling CSS kustom untuk judul dan kotak hasil (aman untuk dark mode & light mode)
st.markdown("""
    <style>
    .main-title {
        font-size: 2.5rem;
        font-weight: 700;
        color: #60A5FA;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.1rem;
        color: #9CA3AF;
        margin-bottom: 1.5rem;
    }
    .prediction-box {
        padding: 1.2rem;
        border-radius: 10px;
        background-color: #EFF6FF;
        border-left: 5px solid #2563EB;
        margin-bottom: 1rem;
        color: #1F2937;
    }
    .prediction-box p, .prediction-box small {
        color: #1F2937 !important;
    }
    </style>
""", unsafe_allow_html=True)

# Memuat model dan nama kelas (pakai cache agar lebih cepat)
@st.cache_resource
def load_assets():
    cnn = tf.keras.models.load_model("models/cnn_model.keras", safe_mode=False)
    mobilenet = tf.keras.models.load_model(
        "models/mobilenetv2.keras",
        custom_objects={"preprocess_input": preprocess_input},
        safe_mode=False
    )
    with open("models/class_names.json", "r") as f:
        classes = json.load(f)
    return cnn, mobilenet, classes

# Cek apakah model berhasil dimuat
try:
    cnn_model, mobilenet_model, class_names = load_assets()
    models_loaded = True
except Exception as e:
    models_loaded = False
    st.error(f"Gagal memuat model. Pastikan file model ada di folder `models/`. Error: {e}")

# Navigasi sidebar
st.sidebar.title("ClassRoomSense AI")
st.sidebar.caption("Student Classroom Behavior Recognition")
menu = st.sidebar.radio("Navigasi", ["Deteksi Perilaku", "Perbandingan Model", "Tentang Proyek"])

st.sidebar.markdown("---")
st.sidebar.markdown("**Pengembang:**\nNur Ilda Yanti\nNIM: 202510370110241")

# Halaman 1: Deteksi Perilaku
if menu == "Deteksi Perilaku":
    st.markdown('<div class="main-title">🎓 ClassRoomSense AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Deteksi dan klasifikasi perilaku siswa di dalam kelas menggunakan Deep Learning (CNN & MobileNetV2).</div>', unsafe_allow_html=True)

    # Bagi layout jadi 2 kolom (kiri: upload, kanan: hasil)
    col1, col2 = st.columns([1, 1])

    with col1:
        selected_model_name = st.selectbox(
            "Pilih Model AI:",
            ("MobileNetV2 (Transfer Learning)", "Custom CNN")
        )
        uploaded_file = st.file_uploader("Unggah gambar siswa di kelas (JPG/PNG):", type=["jpg", "jpeg", "png"])

        if uploaded_file is not None:
            # Konversi ke RGB agar konsisten 3 channel warna
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Gambar yang diunggah", use_container_width=True)

    with col2:
        if uploaded_file is not None and models_loaded:
            if st.button("Analisis Perilaku", type="primary", use_container_width=True):
                with st.spinner("Sedang menganalisis gambar..."):
                    # Preprocessing gambar ke ukuran input model (224x224)
                    img_resized = image.resize((224, 224))
                    img_array = np.array(img_resized, dtype=np.float32)
                    img_batch = np.expand_dims(img_array, axis=0)

                    # Prediksi sesuai model yang dipilih
                    model = mobilenet_model if "MobileNetV2" in selected_model_name else cnn_model
                    preds = model.predict(img_batch, verbose=0)[0]

                    # Ambil kelas dengan probabilitas tertinggi
                    pred_idx = np.argmax(preds)
                    pred_class = class_names[pred_idx]
                    confidence = float(preds[pred_idx]) * 100

                    # Tampilkan hasil prediksi
                    st.markdown(f"""
                        <div class="prediction-box">
                            <h3 style="margin:0; color:#1E40AF;">Hasil Prediksi: {pred_class}</h3>
                            <p style="margin:0.3rem 0 0 0; font-size:1.1rem;">Tingkat Keyakinan (Confidence): <b>{confidence:.2f}%</b></p>
                            <small>Model: {selected_model_name}</small>
                        </div>
                    """, unsafe_allow_html=True)

                    # Grafik probabilitas semua kelas
                    st.subheader("Distribusi Probabilitas Kelas")
                    df_probs = pd.DataFrame({
                        "Perilaku": class_names,
                        "Probabilitas (%)": preds * 100
                    }).sort_values(by="Probabilitas (%)", ascending=False)
                    st.bar_chart(df_probs.set_index("Perilaku"))
        else:
            st.info("Silakan unggah gambar di sebelah kiri lalu klik **Analisis Perilaku**.")

# Halaman 2: Perbandingan Model
elif menu == "Perbandingan Model":
    st.markdown('<div class="main-title">📊 Perbandingan Performa Model</div>', unsafe_allow_html=True)
    st.write("Analisis komparatif antara **Custom CNN** dan **MobileNetV2** berdasarkan metrik evaluasi pada data validasi.")

    # Tampilkan grafik dan confusion matrix dari folder outputs/
    try:
        st.image("outputs/model_comparison.png", caption="Grafik Perbandingan Akurasi & F1-Score", use_container_width=True)
        c1, c2 = st.columns(2)
        with c1:
            st.image("outputs/cm_custom_cnn.png", caption="Confusion Matrix - Custom CNN", use_container_width=True)
        with c2:
            st.image("outputs/cm_mobilenetv2.png", caption="Confusion Matrix - MobileNetV2", use_container_width=True)
    except Exception:
        st.warning("Gambar hasil evaluasi belum ditemukan di folder `outputs/`. Jalankan `train.ipynb` terlebih dahulu.")

# Halaman 3: Tentang Proyek
elif menu == "Tentang Proyek":
    st.markdown('<div class="main-title">ℹ️ Tentang Proyek</div>', unsafe_allow_html=True)
    st.markdown("""
    **ClassRoomSense AI** dikembangkan sebagai proyek Ujian Akhir Praktikum (UAP) Pembelajaran Mesin Laboratorium Informatika Universitas Muhammadiyah Malang (UMM).

- **Dataset:** [Dataset of Student Classroom Behavior (Kaggle)](https://www.kaggle.com/datasets/kaiyueyyds/dataset-of-student-classroom-behavior)
- **Arsitektur Model:**
  1. **Custom CNN:** Jaringan konvolusi 3 blok dengan Batch Normalization, Global Average Pooling, dan Dropout.
  2. **MobileNetV2:** Transfer learning dengan bobot *ImageNet* yang ringan dan efisien untuk klasifikasi gambar.
    """)