import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
import os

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
    # Yerçekimini çıkar
    dinamik = toplam - np.mean(toplam)
    return dinamik

def fsm_dusme_tespit(ivme_f, fs=200, esik=20.0, sure_esigi=3):
    NORMAL = 0
    SUPHE  = 1
    DUSME  = 2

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
# Ayarlar
# -----------------------------------------------
ana_klasor = r"C:\Users\user\PycharmProjects\akilli_yelek\veri\sisfall\SisFall_dataset\SA01"
fs   = 200
esik = 10.0

dusme_dosyalar  = []
normal_dosyalar = []

for dosya in os.listdir(ana_klasor):
    if dosya.endswith('.txt'):
        if dosya.startswith('F'):
            dusme_dosyalar.append(os.path.join(ana_klasor, dosya))
        elif dosya.startswith('D'):
            normal_dosyalar.append(os.path.join(ana_klasor, dosya))

print(f"Toplam dusme dosyasi:  {len(dusme_dosyalar)}")
print(f"Toplam normal dosyasi: {len(normal_dosyalar)}")

# -----------------------------------------------
# Düşme dosyalarını test et
# -----------------------------------------------
dusme_dogru   = 0
dusme_kacirdi = 0

for dosya in dusme_dosyalar:
    veri   = sisfall_oku(dosya)
    ivme   = vektor_ivme(veri)          # ✅ 3 eksen
    ivme_f = butterworth_filtre(ivme, fs=fs)
    tespitler, _ = fsm_dusme_tespit(ivme_f, fs=fs, esik=esik)

    if len(tespitler) > 0:
        dusme_dogru += 1
    else:
        dusme_kacirdi += 1

# -----------------------------------------------
# Normal dosyaları test et
# -----------------------------------------------
yanlis_alarm = 0
dogru_normal = 0

for dosya in normal_dosyalar:
    veri   = sisfall_oku(dosya)
    ivme   = vektor_ivme(veri)          # ✅ 3 eksen
    ivme_f = butterworth_filtre(ivme, fs=fs)
    tespitler, _ = fsm_dusme_tespit(ivme_f, fs=fs, esik=esik)

    if len(tespitler) > 0:
        yanlis_alarm += 1
    else:
        dogru_normal += 1

# -----------------------------------------------
# Sonuçlar
# -----------------------------------------------
toplam_dusme  = dusme_dogru + dusme_kacirdi
toplam_normal = yanlis_alarm + dogru_normal

duyarlilik = (dusme_dogru / toplam_dusme) * 100
ozgulluk   = (dogru_normal / toplam_normal) * 100
dogruluk   = ((dusme_dogru + dogru_normal) / (toplam_dusme + toplam_normal)) * 100

print("\n========== SONUCLAR ==========")
print(f"Dusme dosyalari:   {toplam_dusme}")
print(f"  Dogru tespit:    {dusme_dogru}")
print(f"  Kacirilan:       {dusme_kacirdi}")
print(f"\nNormal dosyalar:   {toplam_normal}")
print(f"  Dogru normal:    {dogru_normal}")
print(f"  Yanlis alarm:    {yanlis_alarm}")
print(f"\n--- PERFORMANS ---")
print(f"Duyarlilik:  {duyarlilik:.1f}%  (dusen kisiler dogru tespit)")
print(f"Ozgulluk:    {ozgulluk:.1f}%  (normal hareketleri dogru ayirt)")
print(f"Dogruluk:    {dogruluk:.1f}%  (genel basari)")

# -----------------------------------------------
# Grafik — ilk düşme dosyasını göster
# -----------------------------------------------
ornek_dosya = dusme_dosyalar[0]
veri   = sisfall_oku(ornek_dosya)
ivme   = vektor_ivme(veri)              # ✅ 3 eksen
ivme_f = butterworth_filtre(ivme, fs=fs)
t      = np.arange(len(ivme_f)) / fs
tespitler, durum_listesi = fsm_dusme_tespit(ivme_f, fs=fs, esik=esik)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

ax1.plot(t, ivme_f, color='red', linewidth=0.8, label='Filtrelenmis ivme (3 eksen)')
ax1.axhline(y=esik, color='black', linestyle='--', label=f'Esik +{esik}')
for an in tespitler:
    ax1.axvline(x=an, color='darkred', linewidth=2)
    ax1.annotate('TESPIT!', xy=(an, esik+1), fontsize=9,
                color='darkred', fontweight='bold')
ax1.set_title(f'FSM Algoritmasi (3 Eksen) — {os.path.basename(ornek_dosya)}')
ax1.set_ylabel('Ivme Buyuklugu (m/s2)')
ax1.legend()
ax1.grid(True)

ax2.plot(t, durum_listesi, color='darkorange', linewidth=1.5)
ax2.set_yticks([0, 1, 2])
ax2.set_yticklabels(['Normal', 'Suphe', 'Dusme!'])
ax2.set_title('FSM Durumu')
ax2.set_xlabel('Zaman (saniye)')
ax2.grid(True)

plt.tight_layout()
plt.show()