# 🎓 ClassRoomSense AI

**ClassRoomSense AI** adalah aplikasi web berbasis Deep Learning untuk mendeteksi dan mengklasifikasikan perilaku siswa di dalam kelas menggunakan arsitektur **Custom CNN** dan **MobileNetV2 (Transfer Learning)**.

Proyek ini dikembangkan untuk memenuhi Ujian Akhir Praktikum (UAP) Pembelajaran Mesin.

- **Nama:** Nur Ilda Yanti
- **NIM:** 202510370110241

## 📊 Dataset
Menggunakan dataset [Student Classroom Behavior (Kaggle)](https://www.kaggle.com/datasets/kaiyueyyds/dataset-of-student-classroom-behavior) yang dikonversi dari format YOLO menjadi 8 kelas klasifikasi gambar (`class_0` hingga `class_7`) melalui proses *cropping* objek siswa dan pengambilan subset seimbang.

## 🏆 Perbandingan Performa Model

| Model | Accuracy | Weighted F1-Score |
| :--- | :---: | :---: |
| **Custom CNN** | 66.94% | 66.44% |
| **MobileNetV2 (Transfer Learning)** | **71.27%** | **70.61%** |

### Grafik Evaluasi
![Perbandingan Model](outputs/model_comparison.png)

| Confusion Matrix - Custom CNN | Confusion Matrix - MobileNetV2 |
| :---: | :---: |
| ![CM CNN](outputs/cm_custom_cnn.png) | ![CM MobileNetV2](outputs/cm_mobilenetv2.png) |

## 🚀 Cara Menjalankan
1. Install dependensi: `pip install -r requirements.txt`
2. Jalankan aplikasi: `streamlit run app.py`