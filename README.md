# 🛡️ Smart Vest: AI-Powered Fall Detection System

Bu proje, yaşlı bireylerin düşme anında hızlı müdahale alabilmesi için geliştirilmiş, **ESP32-S3** tabanlı ve **Yapay Zeka** destekli bir akıllı düşme önleme yeleği prototipidir. Sistem, ivmeölçer verilerini gerçek zamanlı olarak işleyerek düşme olayını milisaniyeler içinde tespit eder.

> **Başarı Notu:** Yapılan Leave-One-Subject-Out (LOSO) testlerinde **%98.15** genel doğruluk oranına ulaşılmıştır.

---

## 📋 İçindekiler

1. [Gereksinimler](#-gereksinimler)
2. [Google Colab ile Çalıştırma (Önerilen)](#-google-colab-ile-çalıştırma-önerilen)
3. [Yerel Ortamda Çalıştırma](#-yerel-ortamda-çalıştırma)
4. [Pipeline Aşamaları](#-pipeline-aşamaları)
5. [Algoritma ve Hibrit Yaklaşım](#-algoritma-ve-hibrit-yaklaşım)
6. [Klasör Yapısı](#-klasör-yapısı)

---

## 📦 Gereksinimler

### Python Kütüphaneleri

```bash
pip install pandas numpy scipy scikit-learn joblib matplotlib seaborn micromlgen kaggle
```

| Kütüphane | Kullanım Amacı |
|---|---|
| `pandas` / `numpy` | Veri okuma ve matris işlemleri |
| `scipy` | Butterworth dijital filtreleme |
| `scikit-learn` | Random Forest model eğitimi ve değerlendirme |
| `joblib` | Eğitilmiş modeli `.pkl` olarak kaydetme/yükleme |
| `matplotlib` / `seaborn` | Grafik ve ROC eğrisi görselleştirme |
| `micromlgen` | Eğitilmiş modeli ESP32 için C++ `.h` dosyasına dönüştürme |
| `kaggle` | SisFall veri setini otomatik indirme |

---

## ☁️ Google Colab ile Çalıştırma (Önerilen)

Projeyi en hızlı şekilde çalıştırmak için Google Colab kullanımı önerilir. Aşağıdaki adımları sırasıyla takip edin.

### Adım 1 — Google Drive'ı Bağlayın

```python
from google.colab import drive
drive.mount('/content/drive')
```

### Adım 2 — Çalışma Klasörünü Oluşturun

```python
import os

kalici_yol = '/content/drive/MyDrive/smart_vest_workspace'
os.makedirs(kalici_yol, exist_ok=True)

%cd /content/drive/MyDrive/smart_vest_workspace
```

### Adım 3 — Kaggle API Kimlik Bilgilerini Tanımlayın

Kaggle hesabınızdan API token'ı indirin (`kaggle.json`) ve bilgileri aşağıya girin:

```python
import os

os.environ['KAGGLE_USERNAME'] = "kaggle_kullanici_adiniz"
os.environ['KAGGLE_KEY']      = "kaggle_api_tokeniniz"

print("Kaggle API kimlik bilgileri başarıyla tanımlandı!")
```

> 💡 **Token nasıl alınır?** → [kaggle.com](https://www.kaggle.com) → Account → API → **Create New Token**

### Adım 4 — SisFall Veri Setini İndirin ve Çıkarın

```bash
!kaggle datasets download -d kushajm/sisfall-dataset-fall-detection
!unzip -q sisfall-dataset-fall-detection.zip -d dataset/
```

Beklenen klasör yapısı:

```
smart_vest_workspace/
└── dataset/
    └── SisFall_dataset/
        ├── SA01/
        │   ├── D01_SA01_R01.txt   ← Düşme verisi (D ile başlar)
        │   └── F01_SA01_R01.txt   ← Günlük aktivite verisi (F ile başlar)
        └── ...
```

### Adım 5 — Kütüphaneleri Yükleyin

```bash
!pip install pandas numpy scipy scikit-learn joblib matplotlib seaborn micromlgen kaggle
```

---

## 🖥️ Yerel Ortamda Çalıştırma

### Adım 1 — Depoyu Klonlayın

```bash
git clone https://github.com/besteaydogan/smart_vest.git
cd smart_vest
```

### Adım 2 — Sanal Ortam Kurun

```bash
# Sanal ortam oluşturma
python -m venv .venv

# Aktif etme — Windows
.venv\Scripts\activate

# Aktif etme — macOS / Linux
source .venv/bin/activate
```

### Adım 3 — Bağımlılıkları Yükleyin

```bash
pip install pandas numpy scipy scikit-learn joblib matplotlib seaborn micromlgen kaggle
```

### Adım 4 — Veri Setini Yerleştirin

SisFall veri setini [Kaggle](https://www.kaggle.com/datasets/kushajm/sisfall-dataset-fall-detection) üzerinden indirip aşağıdaki yapıya yerleştirin:

```
smart_vest/
└── veri/
    └── sisfall/
        └── SisFall_dataset/
            └── SA01/
                └── D01_SA01_R01.txt
```

---

## 🔄 Pipeline Aşamaları

Aşağıdaki betikler **sırasıyla** çalıştırılmalıdır. Her biri bir öncekinin çıktısını girdi olarak kullanır.

### Aşama 1 — Merkezi Kütüphane

```bash
python utils.py
```

> Veri okuma, Butterworth filtreleme ve özellik çıkarma fonksiyonları tek merkeze toplandı. Tüm diğer betikler bu dosyayı içe aktarır.

---

### Aşama 2 — Veri Ön İşleme

```bash
python preprocess.py
```

> Ham sensör kayıtlarını **1 saniyelik, %50 kaydırmalı** pencerelere böler. Çıktı: ~113.000 pencere örneği.

---

### Aşama 3 — Model Eğitimi

```bash
python train_model.py
```

> `StandardScaler` ile normalizasyon yapılır, Random Forest eğitilir ve `models/best_model.pkl` olarak kaydedilir.

---

### Aşama 4 — Model Değerlendirme

```bash
python evaluate.py
```

**Çıktılar:**
- ROC Eğrisi (AUC: 0.820)
- Karmaşıklık Matrisi — 6.076 düşme doğru yakalandı
- En kritik özellik: **Maksimum İvme** değeri

---

### Aşama 5 — FSM Optimizasyonu

```bash
python fsm_optimize.py
```

> "Süre Eşiği = 5 pencere" kuralıyla tek seferlik ani sarsıntılar filtrelenir; yanlış pozitifler bastırılır.

---

### Aşama 6 — Gerçek Zamanlı Simülasyon

```bash
python pencere_motoru.py
python realtime_classifier.py
```

> Akan sensör verisini ESP32 buffer mantığıyla işleyerek düşme anını tespit eder ve hava yastığı alarmını tetikler.

---

### Aşama 7 — Stres Testi

```bash
# Hızlı doğrulama (tek dosya)
python stres_testi_hizli.py

# Kapsamlı stres testi (tüm veri seti)
python stres_testi.py
```

---

### Aşama 8 — LOSO Testi

```bash
python loso_testi.py
```

> Leave-One-Subject-Out yöntemiyle kişiden bağımsız genelleme ölçülür. **%98.15** doğruluk bu aşamada elde edilmiştir.

---

### Aşama 9 — ESP32 için Model Dönüşümü

```bash
python model_translator.py
```

> `micromlgen` ile eğitilmiş `.pkl` modeli, ESP32-S3 Arduino projesine dahil edilebilir `models/model.h` C++ header dosyasına dönüştürülür.

---

### Aşama 10 — Rapor Üretimi

```bash
python rapor_uret.py
```

> Stres testi sonuçlarını `reports/` klasörüne CSV ve grafik olarak kaydeder.

---

## 🧠 Algoritma ve Hibrit Yaklaşım

Sistem, batarya ömrünü maksimumda tutmak ve yanlış alarmları en aza indirmek için üç aşamalı hibrit bir karar mekanizması kullanır:

1. **Hibrit Uyku Modu (Eşik Değer Kontrolü):** İvme vektörünün büyüklüğü **4.0 m/s²** eşiğini aşmadığı sürece AI modeli pasif bekler. İşlemci yükü ve batarya tüketimi azalır.

2. **Yapay Zeka Analizi (Random Forest):** Kritik eşik aşıldığında, son 1 saniyelik veri penceresinden **28 farklı zaman ve frekans domeni özelliği** çıkarılır (istatistiksel, FFT bazlı, çarpıklık/basıklık). Eğitilmiş model bu özellikleri analiz ederek **%85 güven eşiği** ile karar verir.

3. **FSM Filtresi:** Modelin "DÜŞME" kararı en az **5 ardışık pencerede** tutarlıysa gerçek alarm tetiklenir; tek seferlik yanlış pozitifler bastırılır.

---

## 📂 Klasör Yapısı

```
smart_vest/
│
├── models/
│   ├── best_model.pkl        # Eğitilmiş Random Forest modeli
│   ├── scaler.pkl            # StandardScaler nesnesi
│   └── model.h               # ESP32-S3 için C++ header (micromlgen çıktısı)
│
├── veri/
│   └── sisfall/              # SisFall ham veri seti (manuel olarak eklenmelidir)
│
├── reports/
│   ├── stres_sonuclari.csv   # Stres testi çıktıları
│   └── *.png                 # ROC eğrisi ve başarı grafikleri
│
├── utils.py                  # Filtreleme ve özellik çıkarma (merkezi kütüphane)
├── preprocess.py             # Pencere tabanlı veri hazırlama
├── train_model.py            # Model eğitimi
├── evaluate.py               # Değerlendirme ve görselleştirme
├── fsm_optimize.py           # FSM durum makinesi optimizasyonu
├── pencere_motoru.py         # Gerçek zamanlı karar motorunun Python simülasyonu
├── realtime_classifier.py    # ESP32 buffer mantıklı sınıflandırıcı
├── stres_testi_hizli.py      # Hızlı doğrulama betiği
├── stres_testi.py            # Kapsamlı stres testi
├── loso_testi.py             # Leave-One-Subject-Out değerlendirmesi
├── model_translator.py       # .pkl → C++ .h dönüştürücü (micromlgen)
├── esik_analizi.py           # Güven eşiği optimizasyonu
├── rapor_uret.py             # CSV ve grafik rapor üretimi
└── README.md                 # Proje dokümantasyonu
```
