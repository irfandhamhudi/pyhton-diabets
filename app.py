# app.py

import streamlit as st
from tensorflow.keras.models import load_model
import joblib
import numpy as np

# === PAGE CONFIG HARUS PERTAMA ===
st.set_page_config(
    page_title="Skrining Dini Risiko Diabetes",
    page_icon="🩸",
    layout="centered",
    initial_sidebar_state="expanded"
)

# === LOAD MODEL ===
@st.cache_resource
def load_models():
    mlp = load_model('mlp_diabetes_model .h5')
    cnn = load_model('cnn_diabetes_model .h5')
    scaler = joblib.load('scaler .pkl')
    return mlp, cnn, scaler

mlp_model, cnn_model, scaler = load_models()

# === TAMPILAN UTAMA ===
# st.image("https://img.icons8.com/fluency/96/000000/diabetes.png", width=100)
st.title("🩸 Skrining Dini Risiko Diabetes")
st.markdown("""
**Aplikasi ini membantu Anda mendeteksi risiko diabetes secara dini**  
menggunakan teknologi kecerdasan buatan (AI) berbasis dataset NHANES.
""")

st.info("""
⚕️ **Catatan Penting**:  
Ini adalah alat skrining awal berbasis AI, **bukan pengganti diagnosis dokter**.  
Jika hasil menunjukkan risiko, segera konsultasikan ke fasilitas kesehatan.
""")

# === SIDEBAR - INPUT DATA ===
st.sidebar.header("📋 Masukkan Data Anda")

with st.sidebar.form("input_form"):
    st.subheader("Data Pribadi & Kesehatan")
    
    usia = st.number_input("Usia (tahun)", min_value=18, max_value=100, value=40, step=1)
    jenis_kelamin = st.radio("Jenis Kelamin", ("Laki-laki", "Perempuan"))
    
    st.markdown("---")
    st.subheader("Pengukuran Fisik")
    tinggi = st.number_input("Tinggi Badan (cm)", min_value=100.0, max_value=250.0, value=165.0, step=0.1)
    berat = st.number_input("Berat Badan (kg)", min_value=30.0, max_value=200.0, value=70.0, step=0.1)
    bmi = round(berat / ((tinggi / 100) ** 2), 2)
    st.info(f"**BMI Anda: {bmi}** kg/m²")
    
    glukosa = st.number_input("Kadar Glukosa Darah Puasa (mg/dL)", min_value=50.0, max_value=400.0, value=100.0, step=1.0)
    insulin = st.number_input("Kadar Insulin (µU/mL) – jika tidak tahu, biarkan default", min_value=0.0, max_value=200.0, value=10.0, step=0.1)
    
    st.markdown("---")
    riwayat_keluarga = st.checkbox("Ada riwayat diabetes di keluarga (orang tua/saudara)?")
    
    submitted = st.form_submit_button("🔍 Cek Risiko Diabetes Sekarang", type="primary")

# === PROSES PREDIKSI ===
if submitted:
    # Mapping fitur sesuai training (LBXGLU, LBXIN, BMXBMI, RIDAGEYR)
    input_data = np.array([[glukosa, insulin, bmi, usia]])
    input_scaled = scaler.transform(input_data)
    
    # Prediksi MLP
    pred_mlp = float(mlp_model.predict(input_scaled, verbose=0)[0][0])
    
    # Prediksi CNN
    input_cnn = input_scaled.reshape(1, 4, 1)
    pred_cnn = float(cnn_model.predict(input_cnn, verbose=0)[0][0])
    
    # Rata-rata dan keputusan akhir
    prob_avg = (pred_mlp + pred_cnn) / 2
    risiko_tinggi = prob_avg > 0.5
    
    model_terbaik = "CNN-1D" if pred_cnn > pred_mlp else "MLP"
    selisih = abs(pred_cnn - pred_mlp)
    
    st.markdown("---")
    st.header("📊 Hasil Skrining Risiko Diabetes")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Prediksi CNN-1D", f"{pred_cnn:.1%}")
    with col2:
        st.metric("Prediksi MLP", f"{pred_mlp:.1%}")
    with col3:
        st.metric("Rata-rata (Kepercayaan Akhir)", f"{prob_avg:.1%}")
    
    st.markdown("---")
    
    if risiko_tinggi:
        st.error("🚨 **RISIKO DIABETES TINGGI TERDETEKSI**")
        st.write(f"Probabilitas rata-rata: **{prob_avg:.1%}**")
    else:
        st.success("✅ **RISIKO DIABETES RENDAH**")
        st.write(f"Probabilitas rata-rata: **{prob_avg:.1%}**")
    
    st.info(f"""
    **Model terbaik kali ini**: {model_terbaik}  
    **Selisih prediksi antar model**: {selisih:.1%} (semakin kecil = semakin konsisten)
    """)
    
    st.markdown("### 💡 Rekomendasi Pencegahan")
    rekomendasi = [
        "Batasi konsumsi gula dan makanan manis",
        "Perbanyak aktivitas fisik minimal 30 menit/hari",
        "Jaga berat badan ideal (BMI 18.5–24.9)",
        "Periksa kadar gula darah secara rutin",
        "Konsultasi ke dokter untuk pemeriksaan lanjutan"
    ]
    
    if riwayat_keluarga:
        rekomendasi.insert(0, "⚠️ Anda memiliki **riwayat keluarga** → risiko lebih tinggi, segera periksa dokter")
    
    for saran in rekomendasi:
        st.write(f"• {saran}")
    
    st.markdown("---")
    st.caption("Aplikasi ini dikembangkan menggunakan dataset NHANES dan model Deep Learning (CNN & MLP) untuk edukasi dan skrining dini.")

# === TAMPILAN AWAL JIKA BELUM SUBMIT ===
else:
    st.markdown("""
    ### Cara Menggunakan:
    1. Isi data Anda di panel kiri  
    2. Klik tombol **Cek Risiko Diabetes Sekarang**  
    3. Lihat hasil prediksi dari dua model AI sekaligus  
    4. Dapatkan saran pencegahan personal
    
    **Semakin lengkap data, semakin akurat hasilnya!**
    """)