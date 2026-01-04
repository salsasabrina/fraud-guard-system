import streamlit as st
import joblib
import pandas as pd
import os

# 1. Konfigurasi Halaman & Tema
st.set_page_config(
    page_title="FraudGuard Pro AI", 
    page_icon="🛡️", 
    layout="wide"
)

# 2. Fungsi Load Model & Encoder
@st.cache_resource
def load_assets():
    try:
        model = joblib.load('models/fraud_model.pkl')
        encoders = joblib.load('models/encoders.pkl')
        return model, encoders
    except:
        return None, None

model, encoders = load_assets()

# --- SIDEBAR: FITUR BATCH UPLOAD ---
st.sidebar.title("📁 Fitur Admin")
st.sidebar.markdown("---")
st.sidebar.subheader("Deteksi Massal (Batch)")
uploaded_file = st.sidebar.file_uploader("Upload CSV Transaksi", type=["csv"])

if uploaded_file:
    st.sidebar.success("File terdeteksi!")
    # Fitur ini bisa dikembangkan untuk memproses ribuan baris sekaligus
    st.sidebar.info("Klik tombol di halaman utama untuk proses.")

# --- HALAMAN UTAMA ---
st.title("🛡️ Fraud Guard Pro: Intelligence Monitor")
st.markdown("Dashboard cerdas berbasis **Machine Learning (XGBoost)** untuk proteksi transaksi finansial.")

if model is None:
    st.error("❌ Model tidak ditemukan! Pastikan Anda sudah menjalankan 'python train.py' dan folder 'models' terisi.")
else:
    # --- FORM INPUT ---
    with st.form("main_form"):
        st.subheader("📝 Input Detail Transaksi Tunggal")
        c1, c2, c3 = st.columns(3)
        
        with c1:
            amount = st.number_input("Nominal Transaksi ($)", min_value=0.0, value=150.0)
            t_type = st.selectbox("Tipe Transaksi", encoders['Transaction_Type'].classes_)
            balance = st.number_input("Saldo Akun Saat Ini ($)", min_value=0.0, value=5000.0)
        
        with c2:
            device = st.selectbox("Perangkat yang Digunakan", encoders['Device_Type'].classes_)
            merchant = st.selectbox("Kategori Merchant", encoders['Merchant_Category'].classes_)
            dist = st.number_input("Jarak Lokasi (km)", min_value=0.0, value=5.0)

        with c3:
            auth = st.selectbox("Metode Autentikasi", encoders['Authentication_Method'].classes_)
            avg_7d = st.number_input("Rata-rata Transaksi 7 Hari ($)", min_value=0.0, value=100.0)
        
        submit = st.form_submit_button("Analisis Risiko Sekarang")

    # --- LOGIKA PREDIKSI & EXPLAINABLE AI ---
    if submit:
        # Menyiapkan data input
        input_df = pd.DataFrame([[
            amount, 
            encoders['Transaction_Type'].transform([t_type])[0],
            encoders['Device_Type'].transform([device])[0],
            encoders['Merchant_Category'].transform([merchant])[0],
            avg_7d, 
            encoders['Authentication_Method'].transform([auth])[0],
            balance, 
            dist
        ]], columns=['Transaction_Amount', 'Transaction_Type', 'Device_Type', 'Merchant_Category', 'Avg_Transaction_Amount_7d', 'Authentication_Method', 'Account_Balance', 'Transaction_Distance'])

        # Mendapatkan probabilitas
        prob = model.predict_proba(input_df)[0][1]
        
        st.divider()
        
        # Grid untuk Hasil dan Grafik Importance
        res_col1, res_col2 = st.columns([1, 1.5])
        
        with res_col1:
            st.subheader("📊 Hasil Keputusan AI")
            if prob > 0.5:
                st.error(f"### 🚩 TERDETEKSI FRAUD")
                st.metric("Risk Score", f"{prob*100:.2f}%", delta="HIGH RISK", delta_color="inverse")
                st.warning("Rekomendasi: Tunda transaksi & minta verifikasi tambahan.")
            else:
                st.success(f"### ✅ TRANSAKSI AMAN")
                st.metric("Risk Score", f"{prob*100:.2f}%", delta="LOW RISK")
                st.info("Rekomendasi: Transaksi dapat dilanjutkan ke sistem pembayaran.")

        with res_col2:
            # FITUR UNGGULAN: Feature Importance
            st.subheader("🔍 Mengapa AI Memilih Hasil Ini?")
            # Menghitung pengaruh tiap fitur (Feature Importance)
            importance = pd.DataFrame({
                'Fitur': ['Nominal', 'Tipe', 'Perangkat', 'Merchant', 'Rerata 7H', 'Autentikasi', 'Saldo', 'Jarak'],
                'Pengaruh': model.feature_importances_
            }).sort_values(by='Pengaruh', ascending=True)
            
            st.bar_chart(importance.set_index('Fitur'), horizontal=True)
            st.caption("AI menganalisis fitur di atas. Semakin panjang grafik, semakin besar fitur tersebut mempengaruhi skor risiko.")

# --- BAGIAN VISUALISASI DATASET (EDA) ---
st.divider()
if st.checkbox("📈 Tampilkan Analisis Statistik Dataset Utama"):
    data_path = 'data/synthetic_fraud_dataset.csv'
    if os.path.exists(data_path):
        df_view = pd.read_csv(data_path)
        v_col1, v_col2 = st.columns(2)
        
        with v_col1:
            st.write("**Metode Autentikasi vs Frekuensi**")
            st.bar_chart(df_view['Authentication_Method'].value_counts())
            
        with v_col2:
            st.write("**Perbandingan Normal vs Fraud (Original)**")
            st.bar_chart(df_view['Fraud_Label'].value_counts())
    else:
        st.warning("File dataset di folder 'data/' tidak ditemukan.")