import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt

# -----------------------------------------------
# Veriyi oku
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

# -----------------------------------------------
# Dosya yolları
# -----------------------------------------------
dusme_dosya = r"C:\Users\user\PycharmProjects\akilli_yelek\veri\sisfall\SisFall_dataset\SA01\F01_SA01_R01.txt"
normal_dosya = r"C:\Users\user\PycharmProjects\akilli_yelek\veri\sisfall\SisFall_dataset\SA01\D01_SA01_R01.txt"

dusme_veri  = sisfall_oku(dusme_dosya)
normal_veri = sisfall_oku(normal_dosya)

# -----------------------------------------------
# Sütun 4 (index 3) → en iyi düşme sinyali
# Ölçek: /4096 * 9.8
# -----------------------------------------------
def ham_cevir(ham):
    return (ham / 4096.0) * 9.8

dusme_ivme  = ham_cevir(dusme_veri[:, 3])
normal_ivme = ham_cevir(normal_veri[:, 3])

# -----------------------------------------------
# Butterworth filtresi
# -----------------------------------------------
def butterworth_filtre(veri, cutoff=10, fs=200, order=4):
    nyquist = fs / 2
    normal_cutoff = cutoff / nyquist
    b, a = butter(order, normal_cutoff, btype='low')
    return filtfilt(b, a, veri)

fs = 200

dusme_f  = butterworth_filtre(dusme_ivme,  fs=fs)
normal_f = butterworth_filtre(normal_ivme, fs=fs)

t_dusme  = np.arange(len(dusme_f))  / fs
t_normal = np.arange(len(normal_f)) / fs

# -----------------------------------------------
# Grafik
# -----------------------------------------------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

ax1.plot(t_dusme, dusme_f, color='red', linewidth=0.8)
ax1.set_title('GERCEK Dusme Verisi — F01_SA01_R01 (Sutun 4)')
ax1.set_xlabel('Zaman (saniye)')
ax1.set_ylabel('Ivme (m/s2)')
ax1.axhline(y=15.0,  color='black', linestyle='--', label='Esik +15.0')
ax1.axhline(y=-15.0, color='black', linestyle='--', label='Esik -15.0')
ax1.legend()
ax1.grid(True)

ax2.plot(t_normal, normal_f, color='green', linewidth=0.8)
ax2.set_title('GERCEK Normal Aktivite — D01_SA01_R01 (Sutun 4)')
ax2.set_xlabel('Zaman (saniye)')
ax2.set_ylabel('Ivme (m/s2)')
ax2.axhline(y=15.0,  color='black', linestyle='--', label='Esik +15.0')
ax2.axhline(y=-15.0, color='black', linestyle='--', label='Esik -15.0')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.show()

print(f"Dusme verisinde maksimum ivme:  {max(abs(dusme_f)):.2f} m/s2")
print(f"Normal veride maksimum ivme:    {max(abs(normal_f)):.2f} m/s2")