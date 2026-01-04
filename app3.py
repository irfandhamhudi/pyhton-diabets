import streamlit as st
import numpy as np
import joblib
import os
from tensorflow.keras.models import load_model

# --------------------- KONFIGURASI HALAMAN (HARUS PALING ATAS) ---------------------
st.set_page_config(
    page_title="Skrining Dini Risiko Diabetes",
    layout="centered"
)

# --------------------- Konfigurasi Path ---------------------
MODEL_DIR = "models"
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
CNN_MODEL_PATH = os.path.join(MODEL_DIR, "cnn_diabetes_model.h5")
MLP_MODEL_PATH = os.path.join(MODEL_DIR, "mlp_diabetes_model.h5")

# --------------------- Load Model & Scaler ---------------------
@st.cache_resource
def load_resources():
    if not os.path.exists(SCALER_PATH):
        st.error("File scaler.pkl tidak ditemukan di folder 'models'. Jalankan pelatihan model terlebih dahulu.")
        st.stop()
    if not os.path.exists(CNN_MODEL_PATH):
        st.error("File cnn_diabetes_model.h5 tidak ditemukan di folder 'models'.")
        st.stop()
    if not os.path.exists(MLP_MODEL_PATH):
        st.error("File mlp_diabetes_model.h5 tidak ditemukan di folder 'models'.")
        st.stop()

    scaler = joblib.load(SCALER_PATH)
    cnn_model = load_model(CNN_MODEL_PATH)
    mlp_model = load_model(MLP_MODEL_PATH)
    return scaler, cnn_model, mlp_model

# Sekarang baru panggil fungsi load_resources()
scaler, cnn_model, mlp_model = load_resources()

# --------------------- Antarmuka Streamlit ---------------------
st.title("🏥 Aplikasi Skrining Dini Risiko Diabetes")
st.markdown("""
Aplikasi ini membantu Anda menilai risiko diabetes secara dini menggunakan **dua model machine learning**  
(Convolutional Neural Network dan Multi-Layer Perceptron) yang dilatih pada data NHANES.
""")

st.info("⚠️ Masukkan data dengan benar. Hasil ini bersifat indikatif dan **bukan pengganti diagnosis dokter**.")

with st.form("input_form"):
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Usia (tahun)", min_value=18, max_value=100, value=45)
        bmi = st.number_input("BMI (kg/m²)", min_value=10.0, max_value=60.0, value=25.0, step=0.1)
        glucose = st.number_input("Kadar Glukosa Puasa (mg/dL)", min_value=50.0, max_value=400.0, value=100.0, step=0.1)
    with col2:
        gender = st.selectbox("Jenis Kelamin", ["Pria", "Wanita"])
        bp_systolic = st.number_input("Tekanan Darah Sistolik (mmHg)", min_value=70, max_value=250, value=120)
        bp_diastolic = st.number_input("Tekanan Darah Diastolik (mmHg)", min_value=40, max_value=150, value=80)
    
    family_history = st.checkbox("Ada riwayat diabetes di keluarga (orang tua/saudara)")
    insulin = st.number_input(
        "Kadar Insulin (µU/mL) – opsional, jika tidak tahu biarkan 10", 
        min_value=0.0, max_value=300.0, value=10.0, step=0.1
    )
    
    submitted = st.form_submit_button("🔍 Prediksi Risiko Diabetes")

if submitted:
    # Persiapkan input: urutan [LBXGLU, LBXIN, BMXBMI, RIDAGEYR]
    input_raw = np.array([[glucose, insulin, bmi, age]])
    input_scaled = scaler.transform(input_raw)
    input_cnn = input_scaled.reshape(1, 4, 1)

    # Prediksi
    cnn_prob = float(cnn_model.predict(input_cnn, verbose=0)[0][0]) * 100
    mlp_prob = float(mlp_model.predict(input_scaled, verbose=0)[0][0]) * 100

    cnn_risk = "Risiko Tinggi" if cnn_prob > 50 else "Risiko Rendah"
    mlp_risk = "Risiko Tinggi" if mlp_prob > 50 else "Risiko Rendah"

    # Tampilkan hasil perbandingan
    st.markdown("### 📊 Perbandingan Hasil Prediksi")
    col1, col2 = st.columns(2)
    with col1:
        if cnn_prob > 50:
            st.error(f"**CNN: {cnn_risk}**")
        else:
            st.success(f"**CNN: {cnn_risk}**")
        st.metric("Tingkat Kepercayaan CNN", f"{cnn_prob:.1f}%")
    with col2:
        if mlp_prob > 50:
            st.error(f"**MLP: {mlp_risk}**")
        else:
            st.success(f"**MLP: {mlp_risk}**")
        st.metric("Tingkat Kepercayaan MLP", f"{mlp_prob:.1f}%")

    # Kesimpulan
    if cnn_prob > 50 or mlp_prob > 50:
        st.warning("**Kesimpulan:** Setidaknya satu model menunjukkan risiko tinggi diabetes.")
    else:
        st.success("**Kesimpulan:** Kedua model menunjukkan risiko rendah diabetes.")

    # Rekomendasi kesehatan
    st.markdown("### 💡 Rekomendasi Kesehatan")
    if cnn_prob > 50 or mlp_prob > 50:
        st.warning("""
        - **Segera konsultasikan** hasil ini dengan dokter atau fasilitas kesehatan terdekat.
        - Kurangi konsumsi gula, makanan olahan, dan minuman manis.
        - Lakukan aktivitas fisik minimal 150 menit per minggu.
        - Pantau berat badan, tekanan darah, dan kadar gula darah secara rutin.
        """)
        if family_history:
            st.info("Riwayat keluarga diabetes meningkatkan risiko. Perhatian ekstra diperlukan.")
    else:
        st.success("""
        - Pertahankan pola hidup sehat yang sudah dijalani.
        - Lakukan pemeriksaan kesehatan rutin setiap tahun.
        - Jaga berat badan ideal dan konsumsi makanan bergizi seimbang.
        """)

st.markdown("---")
st.caption("Aplikasi ini menggunakan model machine learning yang dilatih dari data NHANES. "
           "Hasil bersifat prediksi dan bukan diagnosis medis resmi. Selalu konsultasikan dengan tenaga medis profesional.")