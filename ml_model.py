import numpy as np
import os
from scipy.signal import butter, filtfilt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

# -----------------------------------------------
# Fonksiyonlar
# -----------------------------------------------
def sisfall_oku(dosya_yolu):
    veriler = []
    with open(dosya_yolu, 'r') as f:
        for satir in f:
            satir = satir.strip().replace(';', '')
            if satir == '':
                continue
            degerler = [float(x) for x in satir.split(',')]
            if len(degerler) == 9:
                veriler.append(degerler)
    return np.array(veriler)

def ham_cevir(ham):
    return (ham / 4096.0) * 9.8

def butterworth_filtre(veri, cutoff=10, fs=200, order=4):
    nyquist = fs / 2
    normal_cutoff = cutoff / nyquist
    b, a = butter(order, normal_cutoff, btype='low')
    return filtfilt(b, a, veri)

def vektor_ivme(veri):
    x = ham_cevir(veri[:, 3])
    y = ham_cevir(veri[:, 4])
    z = ham_cevir(veri[:, 5])
    toplam = np.sqrt(x**2 + y**2 + z**2)
    return toplam - np.mean(toplam)

def ozellik_cikar(ivme_f):
    # ML modeli ham veriyle değil, özelliklerle çalışır
    # Her dosyadan 8 özellik çıkarıyoruz
    return [
        np.mean(ivme_f),           # ortalama
        np.std(ivme_f),            # standart sapma
        np.max(ivme_f),            # maksimum
        np.min(ivme_f),            # minimum
        np.max(ivme_f) - np.min(ivme_f),  # aralık
        np.percentile(ivme_f, 75) - np.percentile(ivme_f, 25),  # IQR
        np.mean(np.abs(ivme_f)),   # ortalama mutlak değer
        np.sum(ivme_f**2) / len(ivme_f),  # enerji
    ]

# -----------------------------------------------
# Veri hazırlama
# -----------------------------------------------
ana_klasor = r"C:\Users\user\PycharmProjects\akilli_yelek\veri\sisfall\SisFall_dataset\SA01"
fs = 200

X = []  # özellikler
y = []  # etiketler (1=düşme, 0=normal)

for dosya in os.listdir(ana_klasor):
    if not dosya.endswith('.txt'):
        continue

    dosya_yolu = os.path.join(ana_klasor, dosya)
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
# Eğitim / Test ayrımı
# -----------------------------------------------
# %80 eğitim, %20 test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nEgitim seti: {len(X_train)} ornek")
print(f"Test seti:   {len(X_test)} ornek")

# -----------------------------------------------
# Model eğitimi
# -----------------------------------------------
model = RandomForestClassifier(
    n_estimators=100,   # 100 karar ağacı
    random_state=42,
    max_depth=10
)

print("\nModel egitiliyor...")
model.fit(X_train, y_train)
print("Model egitimi tamamlandi!")

# -----------------------------------------------
# Test ve sonuçlar
# -----------------------------------------------
y_tahmin = model.predict(X_test)

print("\n========== MODEL PERFORMANSI ==========")
print(classification_report(y_test, y_tahmin,
      target_names=['Normal', 'Dusme']))

# -----------------------------------------------
# Karmaşıklık matrisi (Confusion Matrix)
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
# Özellik önemi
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

import joblib

# Modeli kaydet
joblib.dump(model, 'dusme_modeli.pkl')
print("\nModel kaydedildi: dusme_modeli.pkl")

# Test: modeli tekrar yükle ve tahmin yap
model_yukle = joblib.load('dusme_modeli.pkl')
test_tahmini = model_yukle.predict(X_test)
print(f"Model yuklendi ve test edildi!")
print(f"Dogru tahmin sayisi: {sum(test_tahmini == y_test)}/{len(y_test)}")