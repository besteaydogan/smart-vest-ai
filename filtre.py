import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt

# -----------------------------------------------
# Daha önce ürettiğimiz veriyi tekrar üretelim
# -----------------------------------------------
fs = 100  # örnekleme frekansı (Hz)
t = np.arange(0, 10, 1/fs)

yurume = np.sin(2 * np.pi * 2 * t) * 1.5
oturma = np.random.normal(0, 0.1, len(t))
dusme = np.zeros(len(t))
dusme[int(7*fs):int(7.5*fs)] = 8.0

ivme = np.zeros(len(t))
ivme[:int(4*fs)]            = yurume[:int(4*fs)]
ivme[int(4*fs):int(7*fs)]   = oturma[int(4*fs):int(7*fs)]
ivme[int(7*fs):]            = dusme[int(7*fs):]

# Gürültü ekle
gurultu = np.random.normal(0, 0.2, len(t))
ivme_gurultulu = ivme + gurultu

# -----------------------------------------------
# Butterworth Filtresi
# -----------------------------------------------
# cutoff → bu frekansın üzerindeki gürültüyü temizle
# order  → filtrenin gücü (yüksek = daha sert temizleme)

def butterworth_filtre(veri, cutoff=10, fs=100, order=4):
    nyquist = fs / 2                        # Nyquist frekansı
    normal_cutoff = cutoff / nyquist        # normalize et
    b, a = butter(order, normal_cutoff, btype='low')  # filtre katsayıları
    filtered = filtfilt(b, a, veri)         # filtreyi uygula
    return filtered

ivme_filtrelenmis = butterworth_filtre(ivme_gurultulu)

# -----------------------------------------------
# Grafiği çiz — ham veri vs filtrelenmiş veri
# -----------------------------------------------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

# Üst grafik: Ham (gürültülü) veri
ax1.plot(t, ivme_gurultulu, color='gray', linewidth=0.7, label='Ham veri (gürültülü)')
ax1.axvspan(0, 4, alpha=0.1, color='green')
ax1.axvspan(4, 7, alpha=0.1, color='blue')
ax1.axvspan(7, 10, alpha=0.1, color='red')
ax1.set_title('Ham Veri (Gürültülü)')
ax1.set_ylabel('İvme (m/s²)')
ax1.legend()
ax1.grid(True)

# Alt grafik: Filtrelenmiş veri
ax2.plot(t, ivme_filtrelenmis, color='steelblue', linewidth=1.2, label='Filtrelenmiş veri')
ax2.axvspan(0, 4, alpha=0.1, color='green', label='Yürüme')
ax2.axvspan(4, 7, alpha=0.1, color='blue', label='Oturma')
ax2.axvspan(7, 10, alpha=0.1, color='red', label='Düşme')
ax2.set_title('Filtrelenmiş Veri (Butterworth)')
ax2.set_xlabel('Zaman (saniye)')
ax2.set_ylabel('İvme (m/s²)')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.show()

print("Filtre uygulandı!")
print(f"Ham veri maksimum değeri:         {max(ivme_gurultulu):.2f} m/s²")
print(f"Filtrelenmiş veri maksimum değeri: {max(ivme_filtrelenmis):.2f} m/s²")