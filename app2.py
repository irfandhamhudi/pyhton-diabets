import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
import joblib
import os

# Pastikan path model benar
MODEL_DIR = "models"
cnn_model_path = os.path.join(MODEL_DIR, "cnn_diabetes_model.h5")
mlp_model_path = os.path.join(MODEL_DIR, "mlp_diabetes_model.h5")
scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")

# Memuat model dan scaler dengan penanganan error
try:
    cnn_model = load_model(cnn_model_path)
    mlp_model = load_model(mlp_model_path)
    scaler = joblib.load(scaler_path)
except Exception as e:
    st.error(f"Gagal memuat model atau scaler: {e}")
    st.stop()

# Judul aplikasi
st.title("Aplikasi Web Skrining Dini Risiko Diabetes")

# Deskripsi
st.markdown("""
Aplikasi ini melakukan prediksi risiko diabetes menggunakan dua model deep learning (CNN dan MLP)  
yang dilatih pada data NHANES dengan fitur:  
- Kadar glukosa darah puasa (LBXGLU)  
- Kadar insulin (LBXIN)  
- BMI  
- Usia  
""")

st.info("Prediksi didasarkan pada 4 fitur utama yang digunakan saat pelatihan model.")

# Form input — hanya 4 fitur yang sesuai dengan training
with st.form(key="input_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        kadar_glukosa = st.number_input("Kadar Glukosa Puasa (mg/dL)", 
                                        min_value=50.0, max_value=400.0, value=100.0, step=0.1)
        bmi = st.number_input("BMI (Body Mass Index)", 
                              min_value=10.0, max_value=60.0, value=25.0, step=0.1)
    
    with col2:
        kadar_insulin = st.number_input("Kadar Insulin (µU/mL)", 
                                        min_value=0.0, max_value=300.0, value=10.0, step=0.1)
        usia = st.number_input("Usia (tahun)", 
                               min_value=18, max_value=120, value=40)
    
    submit_button = st.form_submit_button(label="Prediksi Risiko Diabetes")

# Proses prediksi
if submit_button:
    # Susun input sesuai urutan fitur saat training: [LBXGLU, LBXIN, BMXBMI, RIDAGEYR]
    input_data = np.array([[kadar_glukosa, kadar_insulin, bmi, usia]])
    
    # Normalisasi dengan scaler yang sama
    try:
        input_scaled = scaler.transform(input_data)
    except ValueError as ve:
        st.error(f"Error scaling: {ve}")
        st.stop()
    
    # Prediksi MLP
    mlp_pred = mlp_model.predict(input_scaled, verbose=0)
    mlp_conf = np.max(mlp_pred) * 100
    mlp_label = np.argmax(mlp_pred)
    mlp_result = "Berisiko Diabetes" if mlp_label == 1 else "Tidak Berisiko"
    
    # Prediksi CNN
    input_cnn = input_scaled.reshape((1, input_scaled.shape[1], 1))
    cnn_pred = cnn_model.predict(input_cnn, verbose=0)
    cnn_conf = np.max(cnn_pred) * 100
    cnn_label = np.argmax(cnn_pred)
    cnn_result = "Berisiko Diabetes" if cnn_label == 1 else "Tidak Berisiko"
    
    # Tentukan model terbaik
    best_model = "CNN" if cnn_conf > mlp_conf else "MLP"
    final_result = cnn_result if best_model == "CNN" else mlp_result
    final_conf = max(cnn_conf, mlp_conf)
    
    # Tingkat risiko
    if final_conf >= 90:
        tingkat = "Tinggi"
    elif final_conf >= 70:
        tingkat = "Sedang"
    else:
        tingkat = "Rendah"
    
    # Tampilkan hasil
    st.subheader("Hasil Prediksi")
    st.write(f"**Hasil CNN:** {cnn_result} (**{cnn_conf:.2f}%** kepercayaan)")
    st.write(f"**Hasil MLP:** {mlp_result} (**{mlp_conf:.2f}%** kepercayaan)")
    st.success(f"**Kesimpulan (Model {best_model}): {final_result}**")
    st.write(f"**Tingkat Risiko:** {tingkat}")
    
    # Saran
    st.subheader("Saran Pencegahan")
    if "Berisiko" in final_result:
        st.warning("""
        - Segera konsultasikan dengan dokter untuk pemeriksaan lebih lanjut.
        - Kurangi asupan gula dan karbohidrat olahan.
        - Lakukan olahraga rutin minimal 150 menit per minggu.
        - Pantau berat badan dan jaga BMI di rentang normal (18.5–24.9).
        """)
    else:
        st.success("""
        - Pertahankan gaya hidup sehat yang sudah dijalani.
        - Tetap lakukan skrining rutin setiap tahun.
        - Jaga pola makan seimbang dan aktivitas fisik teratur.
        """)

# Footer
st.markdown("---")
st.caption("Model dilatih pada dataset NHANES. Aplikasi ini hanya untuk skrining awal, bukan pengganti diagnosis medis.")