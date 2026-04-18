import numpy as np
import os
import joblib
from pathlib import Path
from scipy.signal import butter, filtfilt
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# ============================================================
# 0. DINAMIK YOLLAR VE SABITLER
# ============================================================
BASE_DIR = Path(__file__).resolve().parent
# Senin klasör yapına göre (veri/sisfall/SisFall_dataset)
ANA_KLASOR = BASE_DIR / "veri" / "sisfall" / "SisFall_dataset"
FS = 200
MAX_DERINLIK = 5  # Arduino/ESP32 belleği için kritik sınır
MIN_ORNEK = 50


# ============================================================
# 1. YARDIMCI FONKSIYONLAR (Pipeline)
# ============================================================
def sisfall_oku(dosya_yolu: Path) -> np.ndarray:
    veriler = []
    with open(dosya_yolu, 'r') as f:
        for satir in f:
            satir = satir.strip().replace(';', '')
            if not satir: continue
            degerler = [float(x) for x in satir.split(',')]
            if len(degerler) == 9:
                veriler.append(degerler)
    return np.array(veriler)


def ham_cevir(ham: np.ndarray) -> np.ndarray:
    return (ham / 4096.0) * 9.8


def butterworth_filtre(veri: np.ndarray, cutoff=10, fs=200, order=4) -> np.ndarray:
    nyquist = fs / 2
    b, a = butter(order, cutoff / nyquist, btype='low')
    return filtfilt(b, a, veri)


def vektor_ivme(veri: np.ndarray) -> np.ndarray:
    x = ham_cevir(veri[:, 3])
    y = ham_cevir(veri[:, 4])
    z = ham_cevir(veri[:, 5])
    v = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    return v - np.mean(v)


def ozellik_cikar(ivme_f: np.ndarray) -> list:
    ort = np.mean(ivme_f)
    std = np.std(ivme_f)
    maks = np.max(ivme_f)
    mini = np.min(ivme_f)
    return [
        ort, std, maks, mini,
        maks - mini,
        np.percentile(ivme_f, 75) - np.percentile(ivme_f, 25),
        np.mean(np.abs(ivme_f)),
        np.sum(ivme_f ** 2) / len(ivme_f),
        float(np.mean((ivme_f - ort) ** 3) / (std ** 3 + 1e-10)),
        float(np.mean((ivme_f - ort) ** 4) / (std ** 4 + 1e-10)),
        float(np.sum(np.diff(np.sign(ivme_f)) != 0)),
        float(np.sqrt(np.mean(ivme_f ** 2))),
        float(np.percentile(ivme_f, 25)),
        float(np.percentile(ivme_f, 75)),
        float(np.percentile(ivme_f, 95)),
        float(np.max(np.abs(ivme_f[:len(ivme_f) // 3]))),
        float(np.max(np.abs(ivme_f[len(ivme_f) // 3:2 * len(ivme_f) // 3]))),
        float(np.max(np.abs(ivme_f[2 * len(ivme_f) // 3:]))),
        float(np.std(np.diff(ivme_f)))
    ]


# ============================================================
# 2. VERI YUKLEME
# ============================================================
print(f"🔄 Veri seti taranıyor: {ANA_KLASOR}")
X, y = [], []

if not ANA_KLASOR.exists():
    print(f"❌ HATA: Klasör bulunamadı! Lütfen yolu kontrol et: {ANA_KLASOR}")
    exit()

for klasor in ANA_KLASOR.glob("SA*"):
    print(f"  > {klasor.name} işleniyor...")
    for dosya in klasor.glob("*.txt"):
        veri = sisfall_oku(dosya)
        if len(veri) < MIN_ORNEK: continue

        ivme_f = butterworth_filtre(vektor_ivme(veri), fs=FS)
        X.append(ozellik_cikar(ivme_f))
        y.append(1 if dosya.name.startswith('F') else 0)

X, y = np.array(X), np.array(y)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# ============================================================
# 3. KUCUK MODEL EGITIMI
# ============================================================
kucuk_model = DecisionTreeClassifier(max_depth=MAX_DERINLIK, min_samples_leaf=10, class_weight='balanced')
kucuk_model.fit(X_train, y_train)


# ============================================================
# 4. C++ EXPORT (model.h)
# ============================================================
def agaci_cpp_cevir(agac, ozellik_isimleri: list) -> str:
    tree_ = agac.tree_
    satirlar = [
        "// Otomatik uretildi - Akilli Yelek Projesi",
        f"// Agac Derinligi: {agac.get_depth()}, Yaprak Sayisi: {agac.get_n_leaves()}",
        "#ifndef KUCUK_MODEL_H", "#define KUCUK_MODEL_H", "",
        "int dusme_tahmin(float* o) {"
    ]

    def dugum_yaz(dugum_idx, girinti):
        bosluk = "  " * girinti
        if tree_.feature[dugum_idx] < 0:
            sinif = np.argmax(tree_.value[dugum_idx])
            satirlar.append(f"{bosluk}return {sinif}; // {'DUSME' if sinif == 1 else 'normal'}")
        else:
            f_idx, esik = tree_.feature[dugum_idx], tree_.threshold[dugum_idx]
            satirlar.append(f"{bosluk}if (o[{f_idx}] <= {esik:.4f}f) {{ // {ozellik_isimleri[f_idx]}")
            dugum_yaz(tree_.children_left[dugum_idx], girinti + 1)
            satirlar.append(f"{bosluk}}} else {{")
            dugum_yaz(tree_.children_right[dugum_idx], girinti + 1)
            satirlar.append(f"{bosluk}}}")

    dugum_yaz(0, 1)
    satirlar.extend(["}", "", "#endif"])
    return '\n'.join(satirlar)


ozellik_isimleri = ['ort', 'std', 'maks', 'mini', 'aralik', 'iqr', 'ort_mut', 'enerji',
                    'carp', 'basik', 'sifir', 'rms', 'p25', 'p75', 'p95', 'm1', 'm2', 'm3', 'f_std']

cpp_kod = agaci_cpp_cevir(kucuk_model, ozellik_isimleri)

# HATA VEREN SATIR DUZELTILDI: Hesaplamayı f-string dışına aldık
satir_sayisi = cpp_kod.count('\n')

with open(BASE_DIR / 'kucuk_model.h', 'w', encoding='utf-8') as f:
    f.write(cpp_kod)

print("\n" + "=" * 50)
print(f"✅ 'kucuk_model.h' başarıyla kaydedildi.")
print(f"📊 Satır sayısı: {satir_sayisi}")
print(f"📍 Konum: {BASE_DIR / 'kucuk_model.h'}")
print("=" * 50)

# ============================================================
# 5. TEST VE GORSELLESTIRME
# ============================================================
y_tahmin = kucuk_model.predict(X_test)
print("\n===== MODEL PERFORMANSI =====")
print(classification_report(y_test, y_tahmin, target_names=['Normal', 'Dusme']))

joblib.dump(kucuk_model, BASE_DIR / 'kucuk_model.pkl')