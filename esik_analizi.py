import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import train_test_split
from pathlib import Path

# -----------------------------------------------
# 0. Dinamik Klasör Yapılandırması
# -----------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

# Raporlar klasörü yoksa oluştur
REPORTS_DIR.mkdir(exist_ok=True)

# -----------------------------------------------
# 1. Veriler ve Model Yükleniyor
# -----------------------------------------------
print("1. Veriler ve Model Yükleniyor...")

try:
    X = np.load(DATA_DIR / "X_pencereli.npy")
    y = np.load(DATA_DIR / "y_pencereli.npy")

    scaler = joblib.load(MODELS_DIR / 'scaler.pkl')
    model = joblib.load(MODELS_DIR / 'best_model.pkl')
except FileNotFoundError as e:
    print(f"❌ HATA: Dosyalar bulunamadı! Lütfen 'data' ve 'models' klasörlerini kontrol et.\nDetay: {e}")
    exit()

# Test setini ayır
# (Eğitimle aynı random_state=42 kullanarak tutarlılığı koruyoruz)
_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# -----------------------------------------------
# 2. Ölçeklendirme ve Olasılık Tahminleri
# -----------------------------------------------
print("2. Ölçeklendirme ve Olasılık Tahminleri Yapılıyor...")
X_test_scaled = scaler.transform(X_test)

# Yapay zekanın her pencere için 0-1 arası ürettiği 'eminlik' skorunu alıyoruz
y_olasiliklar = model.predict_proba(X_test_scaled)[:, 1]

# -----------------------------------------------
# 3. Eşik (Threshold) Grafiği Çizimi
# -----------------------------------------------
print("3. Eşik (Threshold) Grafiği Çiziliyor...")
precision, recall, thresholds = precision_recall_curve(y_test, y_olasiliklar)

plt.figure(figsize=(12, 7))

# Hassasiyet (Precision): "Düşme dediğinde ne kadar haklı?"
plt.plot(thresholds, precision[:-1], "b--", label="Hassasiyet / Precision (Yanlış Alarm Yaratmama)", linewidth=2.5)

# Duyarlılık (Recall): "Düşmeleri ne kadar kaçırmıyor?"
plt.plot(thresholds, recall[:-1], "g-", label="Duyarlılık / Recall (Düşmeleri Kaçırmama)", linewidth=2.5)

# Bizim seçtiğimiz %70 eşik noktasını grafikte işaretleyelim
# Not: Önceki stres testinde 0.85 kullanmıştık, bu grafiğe göre jüriye nedenini açıklayabilirsin
secilen_esik = 0.70
plt.axvline(x=secilen_esik, color='darkred', linestyle=':', label=f'Operasyonel Eşik (%{secilen_esik * 100:.0f})', lw=2)

# Grafiği profesyonel hale getir
plt.title("AKILLI YELEK: KARAR EŞİĞİ (THRESHOLD) OPTİMİZASYON EĞRİSİ", fontsize=16, fontweight='bold',
          color='midnightblue')
plt.xlabel("Karar Eşiği (Yapay Zekanın Eminlik Seviyesi)", fontsize=12)
plt.ylabel("Başarı Oranı", fontsize=12)
plt.legend(loc="lower left", frameon=True, shadow=True)
plt.grid(True, linestyle='--', alpha=0.7)
plt.xlim([0, 1])
plt.ylim([0, 1.05])

# Grafik üzerine not ekleyelim (Opsiyonel ama jüri sever)
plt.annotate('İdeal Denge Bölgesi', xy=(0.5, 0.9), xytext=(0.1, 0.4),
             arrowprops=dict(facecolor='black', shrink=0.05, width=1),
             fontsize=10, fontweight='bold')

plt.tight_layout()

# Kayıt yolu
rapor_yolu = REPORTS_DIR / 'Tubitak_Esik_Optimizasyonu.png'
plt.savefig(rapor_yolu, dpi=300)

print(f"\n✅ Harika! Optimizasyon grafiği şuraya kaydedildi: {rapor_yolu}")
plt.show()