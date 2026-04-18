import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
import os
from pathlib import Path

# -----------------------------------------------
# 0. Dinamik Klasör Yapılandırması
# -----------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

# Sadece ana 'veri' klasörünü hedefliyoruz.
# İçindeki alt klasörleri (sisfall, SisFall_dataset, SA01, SA02 vb.) kod otomatik tarayacak.
ana_klasor = BASE_DIR / "veri"

# Klasör kontrolü
if not ana_klasor.exists():
    print(f"❌ HATA: 'veri' klasörü bulunamadı!")
    print(f"Aranan konum: {ana_klasor}")
    print("Lütfen projenin içinde 'veri' klasörü olduğundan emin ol.")
    exit()

def sisfall_oku(dosya_yolu):
    veriler = []
    try:
        with open(dosya_yolu, 'r') as f:
            for satir in f:
                satir = satir.strip().replace(';', '')
                if not satir:
                    continue
                degerler = [float(x) for x in satir.split(',')]
                if len(degerler) == 9:
                    veriler.append(degerler)
    except Exception as e:
        print(f"Dosya okuma hatası ({dosya_yolu.name}): {e}")
    return np.array(veriler)

def ham_cevir(ham):
    return (ham / 4096.0) * 9.8

def butterworth_filtre(veri, cutoff=10, fs=200, order=4):
    nyquist = fs / 2
    normal_cutoff = cutoff / nyquist
    b, a = butter(order, normal_cutoff, btype='low')
    return filtfilt(b, a, veri)

def vektor_ivme(veri):
    # ADXL345 sensör verileri (3, 4, 5. sütunlar)
    x = ham_cevir(veri[:, 3])
    y = ham_cevir(veri[:, 4])
    z = ham_cevir(veri[:, 5])
    toplam = np.sqrt(x**2 + y**2 + z**2)
    return toplam - np.mean(toplam)

def fsm_dusme_tespit(ivme_f, fs=200, esik=10.0, sure_esigi=3):
    NORMAL, SUPHE, DUSME = 0, 1, 2
    durum = NORMAL
    suphe_sayaci = 0
    tespit_zamanlari = []
    durum_listesi = []

    for i in range(len(ivme_f)):
        deger = abs(ivme_f[i])

        if durum == NORMAL:
            if deger > esik:
                durum = SUPHE
                suphe_sayaci = 1
            durum_listesi.append(0)
        elif durum == SUPHE:
            if deger > esik:
                suphe_sayaci += 1
                if suphe_sayaci >= sure_esigi:
                    durum = DUSME
                    tespit_zamanlari.append(i / fs)
            else:
                durum = NORMAL
                suphe_sayaci = 0
            durum_listesi.append(1)
        elif durum == DUSME:
            durum_listesi.append(2)
            if deger < esik:
                durum = NORMAL
                suphe_sayaci = 0
    return tespit_zamanlari, durum_listesi

# -----------------------------------------------
# Dosyaları Listele ve Analiz Et
# -----------------------------------------------
fs, esik = 200, 10.0

# rglob kullanarak 'veri' klasörünün içindeki ve alt klasörlerindeki tüm dosyaları buluyoruz
dusme_dosyalar = list(ana_klasor.rglob("F*.txt"))
normal_dosyalar = list(ana_klasor.rglob("D*.txt"))

print(f"📁 Bulunan Toplam Dosyalar: {len(dusme_dosyalar)} Düşme, {len(normal_dosyalar)} Normal")

if len(dusme_dosyalar) == 0 and len(normal_dosyalar) == 0:
    print("⚠️ HATA: 'veri' klasörünün içinde (veya alt klasörlerinde) hiç .txt dosyası bulunamadı.")
    exit()

def test_et(dosya_listesi):
    dogru, yanlis = 0, 0
    for dosya in dosya_listesi:
        veri = sisfall_oku(dosya)
        if len(veri) == 0: continue
        ivme_f = butterworth_filtre(vektor_ivme(veri), fs=fs)
        tespitler, _ = fsm_dusme_tespit(ivme_f, fs=fs, esik=esik)
        if len(tespitler) > 0:
            dogru += 1
        else:
            yanlis += 1
    return dogru, yanlis

print("\nVeriler analiz ediliyor, lütfen bekleyin...")
d_dogru, d_kacan = test_et(dusme_dosyalar)
n_alarm, n_dogru = test_et(normal_dosyalar)

# -----------------------------------------------
# Sonuçlar
# -----------------------------------------------
print("\n========== FSM ANALİZ SONUÇLARI ==========")
print(f"Düşme Yakalama: {d_dogru}/{len(dusme_dosyalar)}")
print(f"Normal Hareket: {n_dogru}/{len(normal_dosyalar)}")
print(f"Yanlış Alarm:   {n_alarm}")

if len(dusme_dosyalar) > 0:
    # Grafik için rastgele ilk düşme dosyasını kullan
    ornek = dusme_dosyalar[0]
    ivme_f = butterworth_filtre(vektor_ivme(sisfall_oku(ornek)), fs=fs)
    t = np.arange(len(ivme_f)) / fs
    tespitler, durumlar = fsm_dusme_tespit(ivme_f, fs=fs, esik=esik)

    plt.figure(figsize=(12, 6))
    plt.subplot(2, 1, 1)
    plt.plot(t, ivme_f, 'r', label='Filtreli İvme')
    plt.axhline(y=esik, color='k', linestyle='--', label='Eşik')
    plt.title(f"Örnek Analiz: {ornek.name}")
    plt.legend()

    plt.subplot(2, 1, 2)
    plt.plot(t, durumlar, 'orange')
    plt.yticks([0, 1, 2], ['Normal', 'Şüphe', 'Düşme'])
    plt.xlabel("Zaman (sn)")
    plt.tight_layout()
    plt.show()