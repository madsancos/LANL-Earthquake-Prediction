# 🌋 LANL Earthquake Prediction — Yapay Zeka Destekli Deprem Tahmin Sistemi

### 👨‍💻 Hazırlayan
**Serdar ÖNAL** — *İnşaat Mühendisi (20 Yıllık Mesleki Deneyim)*

<p align="left">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/CatBoost-FF6600?style=for-the-badge&logo=boost&logoColor=white" />
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" />
  <img src="https://img.shields.io/badge/Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white" />
</p>

---

## 📌 Proje Özeti
Bu proje, laboratuvar ortamında üretilmiş sismik akustik verileri kullanarak bir sonraki depreme kalan süreyi (**time_to_failure**) tahmin etmeyi amaçlayan ileri düzey bir makine öğrenmesi çalışmasıdır. 13. final projesi olarak tamamlanan bu çalışma, inşaat mühendisliği disiplini ile yapay zekayı birleştiren bir "Yapı Sağlığı İzleme" prototipidir.

# 🌍 LANL Earthquake Prediction

[![Hugging Face Space](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/sancos/LANL-Earthquake-Prediction-Public)

> **Canlı Uygulama:** [Buraya Tıklayarak Hugging Face Üzerinden Test Edebilirsiniz](https://huggingface.co/spaces/sancos/LANL-Earthquake-Prediction-Public)

**Çalışma Kapsamı:**
*   Büyük ölçekli zaman serisi verileri ve sinyal işleme teknikleri.
*   İstatistiksel ve frekans tabanlı (FFT) özellik mühendisliği.
*   CatBoost (Ana Model) ve LightGBM regresyon algoritmaları.
*   Özellik önem analizi ve gerçek değer/tahmin karşılaştırmaları.

---

## 🎯 Proje Hedefi
Akustik sensörlerden elde edilen yüksek frekanslı sismik sinyalleri analiz ederek yaklaşan depremi önceden tahmin edebilen veri odaklı bir sistem geliştirmek.

---

## 📊 Kullanılan Veri Seti
| Sütun Adı | Açıklama |
| :--- | :--- |
| **acoustic_data** | Sismik akustik sensör verisi |
| **time_to_failure** | Bir sonraki depreme kalan süre |

**Veri Optimizasyonu:** Büyük veri boyutu nedeniyle *Chunk-based processing* ve NumPy bellek optimizasyonu teknikleri kullanılmıştır.

---

## ⚙️ Kurulum ve Proje Yapısı

### 1. Dosya Yapısı
```text
project/
│
├── app.py                     # Streamlit arayüzü (Kestirimci Sistem)
├── requirements.txt           # Gerekli kütüphaneler
├── serdar_onal_model.pkl      # Kaydedilmiş en iyi CatBoost modeli
├── notebooks/
│   └── lanl-earthquake-prediction.ipynb
└── data/                      # Sismik veri dosyaları
```

### 2. Çalıştırma
# Repo klonlama ve kurulum
git clone <repo-url>
pip install -r requirements.txt

# Arayüzü başlatma
streamlit run app.py

## 🧠 Teknik Detaylar ve Modelleme

### 🛠️ Özellik Mühendisliği (Feature Engineering)
Modelin sismik veriyi anlamlandırabilmesi için üç ana boyutta özellik çıkarımı yapılmıştır:

*   **Zaman Domeni:** Ortalama (Mean), Standart Sapma (Std), Max/Min değerleri, Median ve RMS.
*   **İstatistiksel Analiz:** Veri dağılımını ölçmek için Çarpıklık (Skewness) ve Basıklık (Kurtosis).
*   **Frekans Domeni (FFT):** Hızlı Fourier Dönüşümü ile FFT Mean, FFT Std ve FFT Max değerleri.

### 🏆 Model Başarısı
| Parametre | Değer |
| :--- | :--- |
| **Kullanılan Model** | CatBoost Regressor |
| **Final Skoru** | **2.1791 MAE** |

> **🔍 Hata Analizi (Error Analysis):** Modelin, nesne formundan ziyade doku (texture) ve sismik gürültü karakteristiğine **%63 olasılıkla** daha duyarlı olduğu; su damlacıkları veya yapay kesik izleri gibi doku karmaşalarını analiz ederek mikro çatlak seslerini ayırt edebildiği gözlemlenmiştir.

---

## 🏗️ Mühendislik Perspektifi ve Sonuç
Bu çalışma, sadece bir veri işleme süreci değil; **Deprem Mühendisliği**, **Yapısal Güvenlik** ve **Erken Uyarı Mekanizmaları** alanlarında aktif olarak kullanılabilecek yapay zeka destekli bir **Karar Destek Sistemi**'dir.

---

### ✒️ Hazırlayan

**Serdar ÖNAL**  
*İnşaat Mühendisi (20 Yıllık Mesleki Deneyim) & Yapay Zeka Araştırmacısı*  

**Tarih:** 13 Mayıs 2026  
**Bağlantılar:** [GitHub](https://github.com/madsancos) | [Hugging Face](https://huggingface.co/sancos)

> *"Veri, geleceğin sismik dalgalarıdır; onları anlamak, güvenli yarınlar inşa etmektir."*
