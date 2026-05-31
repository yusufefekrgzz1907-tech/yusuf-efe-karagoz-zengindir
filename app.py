import streamlit as st
import pandas as pd
import joblib
import warnings

warnings.filterwarnings('ignore')

st.set_page_config(page_title="Ev Fiyatı Sınıflandırma", layout="wide")
st.title("🏡 Akıllı Ev Fiyat Sınıflandırma ICA 40 Lojistik Regresyon Tahmin")

@st.cache_resource
def load_models():
    scaler = joblib.load('deploy_scaler_secilmis.pkl')
    model = joblib.load('deploy_model_secilmis.pkl')
    return scaler, model

try:
    scaler, model = load_models()
except Exception as e:
    st.error("PKL dosyalari bulunamadi!")
    st.stop()

sutunlar = scaler.feature_names_in_

st.sidebar.header("En Kritik Ev Özelliklerini Girin")

girilen_degerler = {}

for sutun in sutunlar:
    girilen_degerler[sutun] = st.sidebar.number_input(f"{sutun}", value=0.0)

if st.button("🚀 Tahmini Getir", type="primary"):
    df = pd.DataFrame([girilen_degerler])
    
    X_scaled = scaler.transform(df)
    tahmin = model.predict(X_scaled)
    
    if tahmin[0] == 1:
        st.success("💎 Tahmin: Bu ev piyasa ortalamasının ÜZERİNDE (Pahalı)")
        st.balloons()
    else:
        st.success("🟢 Tahmin: Bu ev piyasa ortalamasının ALTINDA (Uygun)")