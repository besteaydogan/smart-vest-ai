import numpy as np
import os
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import joblib

# -----------------------------------------------
# 1. Merkezi Kütüphaneden Fonksiyonları Çek
# -----------------------------------------------
# utils.py dosyanın bu kodla aynı klasörde olduğundan emin ol
try:
    from utils import sisfall_oku, butterworth_filtre, vektor_ivme
except ImportError:
    print("❌ HATA: 'utils.py' dosyası bulunamadı. Lütfen kodla aynı klasörde olduğundan emin ol.")
    exit()

# -----------------------------------------------
# 1.5. Dinamik Yolları Ayarla
# -----------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
VERI_DIR = BASE_DIR / "veri"
MODELS_DIR = BASE_DIR / "models"

# Modeller klasörü yoksa oluştur
MODELS_DIR.mkdir(exist_ok=True)

if not VERI_DIR.exists():
    print(f"❌ HATA: 'veri' klasörü bulunamadı! Aranan yol: {VERI_DIR}")
    exit()


# -----------------------------------------------
# 2. Özellik Çıkarımı
# -----------------------------------------------
def ozellik_cikar(ivme_f):
    ort = np.mean(ivme_f)
    std = np.std(ivme_f)
    maks = np.max(ivme_f)
    mini = np.min(ivme_f)
    aralik = maks - mini
    iqr = np.percentile(ivme_f, 75) - np.percentile(ivme_f, 25)
    ort_mut = np.mean(np.abs(ivme_f))
    enerji = np.sum(ivme_f ** 2) / len(ivme_f)

    carpiklik = float(np.mean((ivme_f - ort) ** 3) / (std ** 3 + 1e-10))
    basiklik = float(np.mean((ivme_f - ort) ** 4) / (std ** 4 + 1e-10))
    sifir_gec = float(np.sum(np.diff(np.sign(ivme_f)) != 0))
    rms = float(np.sqrt(np.mean(ivme_f ** 2)))
    p25 = float(np.percentile(ivme_f, 25))
    p75 = float(np.percentile(ivme_f, 75))
    p95 = float(np.percentile(ivme_f, 95))

    bolum = len(ivme_f) // 3
    maks1 = float(np.max(np.abs(ivme_f[:bolum])))
    maks2 = float(np.max(np.abs(ivme_f[bolum:2 * bolum])))
    maks3 = float(np.max(np.abs(ivme_f[2 * bolum:])))

    fark_std = float(np.std(np.diff(ivme_f)))

    return [
        ort, std, maks, mini, aralik, iqr, ort_mut, enerji,
        carpiklik, basiklik, sifir_gec, rms,
        p25, p75, p95,
        maks1, maks2, maks3,
        fark_std
    ]


# -----------------------------------------------
# 3. Tüm Verileri Oku (Dinamik Tarama)
# -----------------------------------------------
print("Veriler okunuyor, özellikler çıkarılıyor. Lütfen bekleyin...")
fs = 200
X, y = [], []
kisi_set = set()

# rglob ile veri klasörünün içindeki tüm txt dosyalarını otomatik bul
tum_dosyalar = list(VERI_DIR.rglob("*.txt"))

for dosya_yolu in tum_dosyalar:
    dosya_adi = dosya_yolu.name

    # Sadece F (Düşme) ve D (Normal) ile başlayan dosyaları al
    if not (dosya_adi.startswith('F') or dosya_adi.startswith('D')):
        continue

    # İsimden kişi numarasını bul (Örn: F01_SA01_R01.txt -> SA01)
    if "_SA" in dosya_adi:
        kisi_kodu = dosya_adi.split('_')[1]
        kisi_set.add(kisi_kodu)

    veri = sisfall_oku(dosya_yolu)
    if len(veri) < 50:
        continue

    ivme = vektor_ivme(veri)
    ivme_f = butterworth_filtre(ivme, fs=fs)
    ozellik = ozellik_cikar(ivme_f)

    if dosya_adi.startswith('F'):
        X.append(ozellik)
        y.append(1)
    elif dosya_adi.startswith('D'):
        X.append(ozellik)
        y.append(0)

X = np.array(X)
y = np.array(y)

print(f"\n✅ Veri Yükleme Tamamlandı!")
print(f"Toplam kisi sayisi: {len(kisi_set)}")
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

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# -----------------------------------------------
# 5. Farklı Modelleri Dene ve Karşılaştır
# -----------------------------------------------
modeller = {
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
    'SVM': SVC(kernel='rbf', probability=True, random_state=42)
    # probability=True eklendi (eşik analizi için lazım olabilir)
}

print("\n========== MODEL KARSILASTIRMASI ==========")
sonuclar = {}

for isim, model in modeller.items():
    # SVM verilerin ölçeklenmesine çok duyarlıdır, o yüzden ona ayrı set veriyoruz
    if isim == 'SVM':
        model.fit(X_train_s, y_train)
        skor = model.score(X_test_s, y_test) * 100
        cv = cross_val_score(model, X_train_s, y_train, cv=5).mean() * 100
    else:
        model.fit(X_train, y_train)
        skor = model.score(X_test, y_test) * 100
        cv = cross_val_score(model, X_train, y_train, cv=5).mean() * 100

    sonuclar[isim] = {'test': skor, 'cv': cv}
    print(f"{isim:25} Test: %{skor:.1f}   CV: %{cv:.1f}")

# -----------------------------------------------
# 6. En İyi Modeli Seç
# -----------------------------------------------
en_iyi_isim = max(sonuclar, key=lambda x: sonuclar[x]['test'])
en_iyi_model = modeller[en_iyi_isim]
print(f"\n🏆 En iyi model: {en_iyi_isim} (%{sonuclar[en_iyi_isim]['test']:.1f})")

if en_iyi_isim == 'SVM':
    y_tahmin = en_iyi_model.predict(X_test_s)
else:
    y_tahmin = en_iyi_model.predict(X_test)

print("\n========== DETAYLI RAPOR ==========")
print(classification_report(y_test, y_tahmin, target_names=['Normal', 'Dusme']))

# -----------------------------------------------
# 7. Karşılaştırma Grafiği
# -----------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

isimler = list(sonuclar.keys())
test_skorlar = [sonuclar[i]['test'] for i in isimler]
cv_skorlar = [sonuclar[i]['cv'] for i in isimler]

x = np.arange(len(isimler))
genislik = 0.35
ax1.bar(x - genislik / 2, test_skorlar, genislik, label='Test', color='steelblue')
ax1.bar(x + genislik / 2, cv_skorlar, genislik, label='CV', color='darkorange')
ax1.set_xticks(x)
ax1.set_xticklabels(isimler, rotation=10)
ax1.set_ylabel('Dogruluk (%)')
ax1.set_title('Model Karsilastirmasi')
ax1.set_ylim([80, 100])
ax1.legend()
ax1.grid(True, axis='y', linestyle='--', alpha=0.7)

for i, (t, c) in enumerate(zip(test_skorlar, cv_skorlar)):
    ax1.text(i - genislik / 2, t + 0.3, f'%{t:.1f}', ha='center', fontsize=10, fontweight='bold')
    ax1.text(i + genislik / 2, c + 0.3, f'%{c:.1f}', ha='center', fontsize=10, fontweight='bold')

cm = confusion_matrix(y_test, y_tahmin)
im = ax2.imshow(cm, cmap='Blues')
ax2.set_xticks([0, 1])
ax2.set_yticks([0, 1])
ax2.set_xticklabels(['Normal', 'Dusme'])
ax2.set_yticklabels(['Normal', 'Dusme'])
ax2.set_xlabel('Tahmin')
ax2.set_ylabel('Gercek')
ax2.set_title(f'Karmaşıklık Matrisi ({en_iyi_isim})')

for i in range(2):
    for j in range(2):
        ax2.text(j, i, str(cm[i, j]), ha='center', va='center',
                 fontsize=16, fontweight='bold',
                 color='white' if cm[i, j] > cm.max() / 2 else 'black')

plt.tight_layout()
plt.show()

# -----------------------------------------------
# 8. En İyi Modeli Kaydet (models Klasörüne)
# -----------------------------------------------
model_yolu = MODELS_DIR / 'guclu_dusme_modeli.pkl'
scaler_yolu = MODELS_DIR / 'scaler.pkl'

joblib.dump(en_iyi_model, model_yolu)
joblib.dump(scaler, scaler_yolu)

print(f"\n✅ İşlem Tamam!")
print(f"En iyi model şuraya kaydedildi: {model_yolu}")
print(f"Ölçekleyici şuraya kaydedildi: {scaler_yolu}")