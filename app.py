import streamlit as st
import pandas as pd
import joblib

# ============================
# LOAD MODEL
# ============================
try:
    model = joblib.load("model_car_price.pkl")
except:
    st.error("Model 'model_car_price.pkl' tidak ditemukan. Upload file model!")
    st.stop()

# ============================
# LIGHT / DARK MODE SAFE STYLE
# ============================
st.markdown("""
<style>
html, body, [class*="css"] {
    font-family: "Arial", sans-serif;
}
h1 {
    font-weight: 700 !important;
    margin-bottom: 20px;
}
.result-box {
    padding: 18px;
    border-radius: 10px;
    background: rgba(0,0,0,0.07);
}
</style>
""", unsafe_allow_html=True)

# ============================
# APP TITLE
# ============================
st.title("Prediksi Harga Mobil")
st.write("Masukkan spesifikasi mobil untuk memprediksi harga.")

# ============================
# FITUR INPUT
# ============================
brands = [
    "Toyota","Honda","Bmw","Audi","Mercedes","Hyundai","Nissan",
    "Mazda","Volkswagen","Volvo","Chevrolet","Ford",
    "Jaguar","Peugeot","Porsche","Saab","Subaru"
]

col1, col2 = st.columns(2)

with col1:
    brand = st.selectbox("Merek Mobil", brands)
    enginesize = st.number_input("Kapasitas Mesin (Engine Size)", 40, 350, 130)
    horsepower = st.number_input("Tenaga Mesin (Horsepower)", 40, 400, 120)
    curbweight = st.number_input("Berat Mobil (Curb Weight)", 1500, 5000, 2500)

with col2:
    carwidth = st.number_input("Lebar Mobil (Car Width)", 50.0, 80.0, 65.0)
    wheelbase = st.number_input("Wheelbase", 80.0, 120.0, 100.0)
    citympg = st.number_input("Efisiensi BBM (City MPG)", 5, 60, 25)
    highwaympg = st.number_input("Efisiensi BBM (Highway MPG)", 5, 70, 30)

# ============================
# PREDIKSI
# ============================
if st.button("Prediksi Harga"):
    input_df = pd.DataFrame([{
        "brand": brand,
        "enginesize": enginesize,
        "horsepower": horsepower,
        "curbweight": curbweight,
        "carwidth": carwidth,
        "wheelbase": wheelbase,
        "citympg": citympg,
        "highwaympg": highwaympg
    }])

    pred_usd = model.predict(input_df)[0]
    pred_idr = pred_usd * 16000  # konversi ke rupiah

    st.markdown(f"""
    <div class="result-box">
        <h3>Hasil Prediksi:</h3>
        <p><b>Harga (USD):</b> ${pred_usd:,.2f}</p>
        <p><b>Harga (IDR):</b> Rp {pred_idr:,.0f}</p>
    </div>
    """, unsafe_allow_html=True)
