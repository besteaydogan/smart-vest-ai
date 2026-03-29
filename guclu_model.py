import numpy as np
import os
from scipy.signal import butter, filtfilt
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import joblib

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

# -----------------------------------------------
# ADIM 2: Daha fazla özellik çıkar (8 → 20 özellik)
# -----------------------------------------------
def ozellik_cikar(ivme_f):
    # Temel istatistikler
    ort     = np.mean(ivme_f)
    std     = np.std(ivme_f)
    maks    = np.max(ivme_f)
    mini    = np.min(ivme_f)
    aralik  = maks - mini
    iqr     = np.percentile(ivme_f, 75) - np.percentile(ivme_f, 25)
    ort_mut = np.mean(np.abs(ivme_f))
    enerji  = np.sum(ivme_f**2) / len(ivme_f)

    # YENİ özellikler
    carpiklik  = float(np.mean((ivme_f - ort)**3) / (std**3 + 1e-10))  # çarpıklık
    basiklik   = float(np.mean((ivme_f - ort)**4) / (std**4 + 1e-10))  # basıklık
    sifir_gec  = float(np.sum(np.diff(np.sign(ivme_f)) != 0))          # sıfır geçiş sayısı
    rms        = float(np.sqrt(np.mean(ivme_f**2)))                     # RMS değeri
    p25        = float(np.percentile(ivme_f, 25))                       # 25. yüzdelik
    p75        = float(np.percentile(ivme_f, 75))                       # 75. yüzdelik
    p95        = float(np.percentile(ivme_f, 95))                       # 95. yüzdelik

    # Pencere bazlı özellikler (veriyi 3'e böl, her parçanın max'ını al)
    bolum = len(ivme_f) // 3
    maks1 = float(np.max(np.abs(ivme_f[:bolum])))
    maks2 = float(np.max(np.abs(ivme_f[bolum:2*bolum])))
    maks3 = float(np.max(np.abs(ivme_f[2*bolum:])))

    # Ani değişim (fark)
    fark_std = float(np.std(np.diff(ivme_f)))

    return [
        ort, std, maks, mini, aralik, iqr, ort_mut, enerji,
        carpiklik, basiklik, sifir_gec, rms,
        p25, p75, p95,
        maks1, maks2, maks3,
        fark_std
    ]

# -----------------------------------------------
# ADIM 1: Tüm kişilerin verisini oku
# -----------------------------------------------
ana_klasor = r"C:\Users\user\PycharmProjects\akilli_yelek\veri\sisfall\SisFall_dataset"
fs = 200

X = []
y = []

kisi_sayisi = 0
for klasor in sorted(os.listdir(ana_klasor)):
    klasor_yolu = os.path.join(ana_klasor, klasor)
    if not os.path.isdir(klasor_yolu):
        continue
    if not klasor.startswith('SA'):
        continue

    kisi_sayisi += 1
    for dosya in os.listdir(klasor_yolu):
        if not dosya.endswith('.txt'):
            continue

        dosya_yolu = os.path.join(klasor_yolu, dosya)
        veri = sisfall_oku(dosya_yolu)

        if len(veri) < 50:
            continue

        ivme   = vektor_ivme(veri)
        ivme_f = butterworth_filtre(ivme, fs=fs)
        ozellik = ozellik_cikar(ivme_f)

        if dosya.startswith('F'):
            X.append(ozellik)
            y.append(1)
        elif dosya.startswith('D'):
            X.append(ozellik)
            y.append(0)

X = np.array(X)
y = np.array(y)

print(f"Toplam kisi sayisi: {kisi_sayisi}")
print(f"Toplam veri sayisi: {len(X)}")
print(f"Dusme ornekleri:    {sum(y == 1)}")
print(f"Normal ornekleri:   {sum(y == 0)}")
print(f"Ozellik sayisi:     {X.shape[1]}")

# -----------------------------------------------
# Eğitim / Test ayrımı
# -----------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Ölçekleme (SVM için gerekli)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# -----------------------------------------------
# ADIM 3: Farklı modeller dene ve karşılaştır
# -----------------------------------------------
modeller = {
    'Random Forest':    RandomForestClassifier(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
    'SVM':              SVC(kernel='rbf', random_state=42)
}

print("\n========== MODEL KARSILASTIRMASI ==========")
sonuclar = {}

for isim, model in modeller.items():
    if isim == 'SVM':
        model.fit(X_train_s, y_train)
        skor = model.score(X_test_s, y_test) * 100
        cv   = cross_val_score(model, X_train_s, y_train, cv=5).mean() * 100
    else:
        model.fit(X_train, y_train)
        skor = model.score(X_test, y_test) * 100
        cv   = cross_val_score(model, X_train, y_train, cv=5).mean() * 100

    sonuclar[isim] = {'test': skor, 'cv': cv}
    print(f"{isim:25} Test: %{skor:.1f}   CV: %{cv:.1f}")

# -----------------------------------------------
# En iyi modeli seç
# -----------------------------------------------
en_iyi_isim = max(sonuclar, key=lambda x: sonuclar[x]['test'])
en_iyi_model = modeller[en_iyi_isim]
print(f"\nEn iyi model: {en_iyi_isim} (%{sonuclar[en_iyi_isim]['test']:.1f})")

# -----------------------------------------------
# En iyi modelin detaylı raporu
# -----------------------------------------------
if en_iyi_isim == 'SVM':
    y_tahmin = en_iyi_model.predict(X_test_s)
else:
    y_tahmin = en_iyi_model.predict(X_test)

print("\n========== DETAYLI RAPOR ==========")
print(classification_report(y_test, y_tahmin,
      target_names=['Normal', 'Dusme']))

# -----------------------------------------------
# Karşılaştırma grafiği
# -----------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Sol: Model karşılaştırması
isimler = list(sonuclar.keys())
test_skorlar = [sonuclar[i]['test'] for i in isimler]
cv_skorlar   = [sonuclar[i]['cv']   for i in isimler]

x = np.arange(len(isimler))
genislik = 0.35
ax1.bar(x - genislik/2, test_skorlar, genislik, label='Test', color='steelblue')
ax1.bar(x + genislik/2, cv_skorlar,   genislik, label='CV',   color='darkorange')
ax1.set_xticks(x)
ax1.set_xticklabels(isimler, rotation=10)
ax1.set_ylabel('Dogruluk (%)')
ax1.set_title('Model Karsilastirmasi')
ax1.set_ylim([80, 100])
ax1.legend()
ax1.grid(True, axis='y')

for i, (t, c) in enumerate(zip(test_skorlar, cv_skorlar)):
    ax1.text(i - genislik/2, t + 0.2, f'%{t:.1f}', ha='center', fontsize=9)
    ax1.text(i + genislik/2, c + 0.2, f'%{c:.1f}', ha='center', fontsize=9)

# Sağ: Karmaşıklık matrisi
cm = confusion_matrix(y_test, y_tahmin)
im = ax2.imshow(cm, cmap='Blues')
ax2.set_xticks([0, 1])
ax2.set_yticks([0, 1])
ax2.set_xticklabels(['Normal', 'Dusme'])
ax2.set_yticklabels(['Normal', 'Dusme'])
ax2.set_xlabel('Tahmin')
ax2.set_ylabel('Gercek')
ax2.set_title(f'En Iyi Model: {en_iyi_isim}')
for i in range(2):
    for j in range(2):
        ax2.text(j, i, str(cm[i, j]), ha='center', va='center',
                fontsize=16, fontweight='bold',
                color='white' if cm[i, j] > cm.max()/2 else 'black')
plt.colorbar(im, ax=ax2)

plt.tight_layout()
plt.show()

# -----------------------------------------------
# En iyi modeli kaydet
# -----------------------------------------------
joblib.dump(en_iyi_model, 'guclu_dusme_modeli.pkl')
joblib.dump(scaler, 'scaler.pkl')
print(f"\nModel kaydedildi: guclu_dusme_modeli.pkl")