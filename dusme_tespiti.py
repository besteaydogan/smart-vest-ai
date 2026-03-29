import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt

# -----------------------------------------------
# Veriyi tekrar üret ve filtrele
# -----------------------------------------------
fs = 100
t = np.arange(0, 10, 1/fs)

yurume = np.sin(2 * np.pi * 2 * t) * 1.5
oturma = np.random.normal(0, 0.1, len(t))
dusme = np.zeros(len(t))
dusme[int(7*fs):int(7.5*fs)] = 8.0

ivme = np.zeros(len(t))
ivme[:int(4*fs)]          = yurume[:int(4*fs)]
ivme[int(4*fs):int(7*fs)] = oturma[int(4*fs):int(7*fs)]
ivme[int(7*fs):]          = dusme[int(7*fs):]

gurultu = np.random.normal(0, 0.2, len(t))
ivme_gurultulu = ivme + gurultu

def butterworth_filtre(veri, cutoff=10, fs=100, order=4):
    nyquist = fs / 2
    normal_cutoff = cutoff / nyquist
    b, a = butter(order, normal_cutoff, btype='low')
    return filtfilt(b, a, veri)

ivme_f = butterworth_filtre(ivme_gurultulu)

# -----------------------------------------------
# FSM (Sonlu Durum Makinesi) Düşme Tespiti
# -----------------------------------------------
# Nasıl çalışır?
# 1. Her veri noktasını sırayla incele
# 2. Eşik değerini aşarsa → düşme şüphesi başlar
# 3. Şüphe belirli süre devam ederse → DÜŞME tespit edildi!

ESIK = 4.0          # ivme bu değeri aşarsa şüphe başlar (m/s²)
SURE_ESIGI = 5      # kaç veri noktası üst üste aşmalı (5/100 = 0.05 sn)

# FSM durumları
NORMAL   = 0        # her şey normal
SUPHE    = 1        # şüphe var, izliyoruz
DUSME    = 2        # düşme tespit edildi!

durum = NORMAL
suphe_sayaci = 0
tespit_zamanlari = []   # düşme tespit edilen anlar

durum_listesi = []      # her anın durumunu kaydet (grafik için)

for i in range(len(t)):
    deger = abs(ivme_f[i])  # mutlak değer al (eksi olabilir)

    if durum == NORMAL:
        if deger > ESIK:
            durum = SUPHE       # eşik aşıldı, şüphe moduna geç
            suphe_sayaci = 1
        durum_listesi.append(0)

    elif durum == SUPHE:
        if deger > ESIK:
            suphe_sayaci += 1
            if suphe_sayaci >= SURE_ESIGI:
                durum = DUSME   # yeterince uzun sürdü → düşme!
                tespit_zamanlari.append(t[i])
                print(f"🚨 DÜŞME TESPİT EDİLDİ! Zaman: {t[i]:.2f} saniye")
            durum_listesi.append(1)
        else:
            durum = NORMAL      # kısa sürdü, yanlış alarm → normale dön
            suphe_sayaci = 0
            durum_listesi.append(0)

    elif durum == DUSME:
        durum_listesi.append(2)
        if deger < ESIK:
            durum = NORMAL      # ivme normale döndü, sistemi sıfırla
            suphe_sayaci = 0

# -----------------------------------------------
# Grafik
# -----------------------------------------------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

# Üst grafik: Filtrelenmiş ivme + eşik çizgisi
ax1.plot(t, ivme_f, color='steelblue', linewidth=1.2, label='Filtrelenmiş ivme')
ax1.axhline(y=ESIK,  color='red',    linestyle='--', linewidth=1.2, label=f'Eşik (+{ESIK})')
ax1.axhline(y=-ESIK, color='red',    linestyle='--', linewidth=1.2, label=f'Eşik (-{ESIK})')
ax1.axvspan(0, 4, alpha=0.1, color='green', label='Yürüme')
ax1.axvspan(4, 7, alpha=0.1, color='blue',  label='Oturma')
ax1.axvspan(7, 10, alpha=0.1, color='red',  label='Düşme')

# Tespit anlarını işaretle
for an in tespit_zamanlari:
    ax1.axvline(x=an, color='darkred', linewidth=2, linestyle='-')
    ax1.annotate('🚨 TESPİT!', xy=(an, ESIK+0.5),
                fontsize=9, color='darkred', fontweight='bold')

ax1.set_title('Filtrelenmiş İvme ve Düşme Eşiği')
ax1.set_ylabel('İvme (m/s²)')
ax1.legend(loc='upper right', fontsize=8)
ax1.grid(True)

# Alt grafik: FSM durumu
ax2.plot(t, durum_listesi, color='darkorange', linewidth=1.5, label='FSM Durumu')
ax2.set_yticks([0, 1, 2])
ax2.set_yticklabels(['Normal', 'Şüphe', 'Düşme!'])
ax2.set_title('Algoritma Durumu (FSM)')
ax2.set_xlabel('Zaman (saniye)')
ax2.set_ylabel('Durum')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.show()

# -----------------------------------------------
# Sonuç özeti
# -----------------------------------------------
print("\n--- SONUÇ ÖZETİ ---")
if tespit_zamanlari:
    print(f"Toplam düşme tespiti: {len(tespit_zamanlari)}")
    for i, an in enumerate(tespit_zamanlari):
        print(f"  Düşme {i+1}: {an:.2f}. saniyede tespit edildi")
    gercek_dusme = 7.0
    gecikme = tespit_zamanlari[0] - gercek_dusme
    print(f"Gecikme süresi: {gecikme:.2f} saniye")
    print(f"(Düşme aslında 7.00 saniyede oldu)")
else:
    print("Hiç düşme tespit edilmedi!")