import numpy as np
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import joblib
from pathlib import Path  # Sadece bu eklendi (Dinamik yollar için)

# -----------------------------------------------
# 1. Merkezi Kütüphaneden Fonksiyonları Çek
# -----------------------------------------------
from utils import sisfall_oku, butterworth_filtre, vektor_ivme

# -----------------------------------------------
# 2. Özellik Çıkarma
# (Not: Aşama 3'te 28 özelliğe çıkıp utils.py'ye taşınacak)
# -----------------------------------------------
def ozellik_cikar(ivme_f):
    return [
        np.mean(ivme_f),           # ortalama
        np.std(ivme_f),            # standart sapma
        np.max(ivme_f),            # maksimum
        np.min(ivme_f),            # minimum
        np.max(ivme_f) - np.min(ivme_f),  # aralik
        np.percentile(ivme_f, 75) - np.percentile(ivme_f, 25),  # IQR
        np.mean(np.abs(ivme_f)),   # ortalama mutlak deger
        np.sum(ivme_f**2) / len(ivme_f),  # enerji
    ]

# -----------------------------------------------
# 3. Veri Hazırlama (DOSYA YOLLARI REVİZE EDİLDİ)
# -----------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
VERI_DIR = BASE_DIR / "veri"
MODELS_DIR = BASE_DIR / "models"

# models klasörü yoksa otomatik oluşturur
MODELS_DIR.mkdir(exist_ok=True)

fs = 200

X = []  # özellikler
y = []  # etiketler (1=düşme, 0=normal)

# rglob ile veri klasöründeki tüm txt'leri buluyoruz (Alt klasörlerde olsa bile)
for dosya_yolu in VERI_DIR.rglob("*.txt"):
    dosya = dosya_yolu.name

    veri = sisfall_oku(dosya_yolu)

    if len(veri) == 0:
        continue

    ivme   = vektor_ivme(veri)
    ivme_f = butterworth_filtre(ivme, fs=fs)
    ozellik = ozellik_cikar(ivme_f)

    if dosya.startswith('F'):
        X.append(ozellik)
        y.append(1)   # düşme
    elif dosya.startswith('D'):
        X.append(ozellik)
        y.append(0)   # normal

X = np.array(X)
y = np.array(y)

print(f"Toplam veri sayisi: {len(X)}")
print(f"Dusme ornekleri:    {sum(y == 1)}")
print(f"Normal ornekleri:   {sum(y == 0)}")
print(f"Ozellik sayisi:     {X.shape[1]}")

# -----------------------------------------------
# 4. Eğitim / Test Ayrımı
# -----------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nEgitim seti: {len(X_train)} ornek")
print(f"Test seti:   {len(X_test)} ornek")

# -----------------------------------------------
# 5. Model Eğitimi
# -----------------------------------------------
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    max_depth=10
)

print("\nModel egitiliyor...")
model.fit(X_train, y_train)
print("Model egitimi tamamlandi!")

# -----------------------------------------------
# 6. Test ve Sonuçlar
# -----------------------------------------------
y_tahmin = model.predict(X_test)

print("\n========== MODEL PERFORMANSI ==========")
print(classification_report(y_test, y_tahmin, target_names=['Normal', 'Dusme']))

# -----------------------------------------------
# 7. Karmaşıklık Matrisi (Confusion Matrix)
# -----------------------------------------------
cm = confusion_matrix(y_test, y_tahmin)

fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm, cmap='Blues')

ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(['Normal', 'Dusme'])
ax.set_yticklabels(['Normal', 'Dusme'])
ax.set_xlabel('Tahmin')
ax.set_ylabel('Gercek')
ax.set_title('Karmasiklik Matrisi')

for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]),
                ha='center', va='center',
                fontsize=16, fontweight='bold',
                color='white' if cm[i, j] > cm.max()/2 else 'black')

plt.colorbar(im)
plt.tight_layout()
plt.show()

# -----------------------------------------------
# 8. Özellik Önemi Grafiği
# -----------------------------------------------
ozellik_isimleri = [
    'Ortalama', 'Std Sapma', 'Maksimum', 'Minimum',
    'Aralik', 'IQR', 'Ort Mutlak', 'Enerji'
]

onem = model.feature_importances_

fig, ax = plt.subplots(figsize=(8, 5))
renkler = ['steelblue' if o < max(onem) else 'darkred' for o in onem]
ax.barh(ozellik_isimleri, onem, color=renkler)
ax.set_title('Hangi Ozellik Daha Onemli?')
ax.set_xlabel('Onem Skoru')
ax.grid(True, axis='x')
plt.tight_layout()
plt.show()

# -----------------------------------------------
# 9. Modeli Kaydetme (YOL REVİZE EDİLDİ)
# -----------------------------------------------
model_yolu = MODELS_DIR / 'dusme_modeli.pkl'

joblib.dump(model, model_yolu)
print(f"\nModel kaydedildi: {model_yolu}")

model_yukle = joblib.load(model_yolu)
test_tahmini = model_yukle.predict(X_test)
print(f"Dogru tahmin sayisi: {sum(test_tahmini == y_test)}/{len(y_test)}")