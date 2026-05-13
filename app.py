import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os
from scipy.stats import skew, kurtosis
from scipy.fftpack import fft

# Sayfa Yapılandırması
st.set_page_config(
    page_title="LANL Earthquake Prediction | Serdar ÖNAL",
    page_icon="🌍",
    layout="wide"
)

# Başlık ve Açıklama
st.title("🌍 Yapay Zeka Destekli Deprem Tahmin Sistemi")
st.markdown("""
    Bu uygulama, laboratuvar ortamında üretilmiş sismik akustik verileri analiz ederek 
    bir sonraki depreme kalan süreyi (**Time to Failure**) tahmin eder.
    *   **Model:** CatBoost Regressor (MAE: 2.1791)
""")


# MODEL YÜKLEME

@st.cache_resource
def model_yukle():
    model_yolu = 'catboost_deprem_modeli_v1.pkl'
    if os.path.exists(model_yolu):
        with open(model_yolu, 'rb') as f:
            return pickle.load(f)
    return None

cat_model = model_yukle()


# ÖZELLİK ÇIKARIMI 

def ozellik_olcer(signal):
    X = pd.DataFrame()
    # Sinyal verisi doğrudan dizin olarak geliyorsa 'values' kullanmaya gerek kalmaz
    xc = signal 
    
    # --- Zaman Domaini Özellikleri (SIRALAMA KRİTİKTİR) ---
    X['mean'] = [xc.mean()]
    X['std'] = [xc.std()]
    X['max'] = [xc.max()]
    X['min'] = [xc.min()]
    
    # HATA BURADAYDI: abs_max, skew'dan önce gelmeli
    X['abs_max'] = [np.abs(xc).max()] 
    X['skew'] = [skew(xc)]
    X['kurtosis'] = [kurtosis(xc)]
    
    # --- Frekans Domaini (FFT) Özellikleri ---
    zc = np.fft.fft(xc)
    realFFT = np.real(zc)
    imagFFT = np.imag(zc)
    
    X['Rmean'] = [realFFT.mean()]
    X['Rstd'] = [realFFT.std()]
    X['Imean'] = [imagFFT.mean()]
    X['Istd'] = [imagFFT.std()]
    
    return X


# KULLANICI ARAYÜZÜ VE TAHMİN

st.sidebar.header("📂 Veri Girişi")
yuklenen_dosya = st.sidebar.file_uploader("Sismik CSV Dosyası Yükleyin", type=["csv"])

if yuklenen_dosya is not None:
    # Veriyi Oku
    df = pd.read_csv(yuklenen_dosya)
    
    if 'acoustic_data' in df.columns:
        signal = df['acoustic_data'].values
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("📈 Sismik Sinyal Analizi")
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot(signal, color='#FF5733', alpha=0.8)
            ax.set_title("Akustik Veri (Ham Sinyal)")
            ax.set_xlabel("Zaman Serisi")
            ax.set_ylabel("Genlik")
            st.pyplot(fig)
            
            # FFT Görselleştirme
            st.subheader("📊 Frekans Spektrumu (FFT)")
            fft_v = np.abs(fft(signal))[:len(signal)//2] # Yarısını görselleştir
            fig2, ax2 = plt.subplots(figsize=(10, 4))
            ax2.plot(fft_v, color='#2ECC71')
            ax2.set_title("Hızlı Fourier Dönüşümü")
            st.pyplot(fig2)

        with col2:
            st.subheader("🤖 Model Tahmini")
            if cat_model is not None:
                # Özellikleri hesapla
                features = ozellik_olcer(signal)
                
                # Tahmin Yap
                tahmin = cat_model.predict(features)[0]
                
                # Sonuç Gösterimi
                st.metric(label="⏱️ Tahmini Deprem Zamanı (TTF)", value=f"{tahmin:.4f} sn")
                
                st.write("---")
                st.write("**Hesaplanan İstatistikler:**")
                st.dataframe(features.T.rename(columns={0: "Değer"}))
            else:
                st.error("Model dosyası bulunamadı! Lütfen '.pkl' dosyasının app.py ile aynı dizinde olduğundan emin olun.")
    else:
        st.error("CSV dosyası 'acoustic_data' sütununu içermelidir!")

else:
    st.info("Lütfen analiz etmek için sol panelden bir sismik veri dosyası (CSV) yükleyin.")

# Alt Bilgi
st.sidebar.markdown("---")
st.sidebar.write("🏗️ **Mühendislik Notu:** Bu sistem, sismik gürültü ve doku analizi üzerinden tahmin üretmektedir.")
st.sidebar.write("Hazırlayan : Serdar Önal İnşaat Mühendisi & Yapay Zeka Geliştiricisi")