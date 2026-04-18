import numpy as np
import matplotlib.pyplot as plt
from utils import sisfall_oku, butterworth_filtre, vektor_ivme

# -----------------------------------------------
# 1. Dosyaları Oku (utils.py kullanılır)
# -----------------------------------------------
dusme_dosya = "/content/drive/MyDrive/smart_vest_workspace/dataset/SisFall_dataset/SA01/F01_SA01_R01.txt"
normal_dosya = "/content/drive/MyDrive/smart_vest_workspace/dataset/SisFall_dataset/SA01/D01_SA01_R01.txt"

dusme_veri  = sisfall_oku(dusme_dosya)
normal_veri = sisfall_oku(normal_dosya)

# -----------------------------------------------
# 2. 3 Eksenli Vektör Büyüklüğünü Hesapla (utils.py kullanılır)
# Yerçekimi çıkarılmış saf dinamik ivmeyi verir.
# -----------------------------------------------
dusme_ivme  = vektor_ivme(dusme_veri)
normal_ivme = vektor_ivme(normal_veri)

# -----------------------------------------------
# 3. Butterworth Filtresini Uygula (utils.py kullanılır)
# -----------------------------------------------
dusme_f  = butterworth_filtre(dusme_ivme)
normal_f = butterworth_filtre(normal_ivme)

fs = 200
t_dusme  = np.arange(len(dusme_f))  / fs
t_normal = np.arange(len(normal_f)) / fs

# -----------------------------------------------
# 4. Grafik Çizimi
# -----------------------------------------------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

ax1.plot(t_dusme, dusme_f, color='red', linewidth=0.8)
ax1.set_title('GERCEK Düşme Verisi — 3 Eksen Bileşkesi (Dinamik İvme)')
ax1.set_xlabel('Zaman (saniye)')
ax1.set_ylabel('İvme (m/s²)')
ax1.axhline(y=10.0,  color='black', linestyle='--', label='Eşik +10.0')
ax1.axhline(y=-10.0, color='black', linestyle='--', label='Eşik -10.0')
ax1.legend()
ax1.grid(True)

ax2.plot(t_normal, normal_f, color='green', linewidth=0.8)
ax2.set_title('GERCEK Normal Aktivite — 3 Eksen Bileşkesi (Dinamik İvme)')
ax2.set_xlabel('Zaman (saniye)')
ax2.set_ylabel('İvme (m/s²)')
ax2.axhline(y=10.0,  color='black', linestyle='--', label='Eşik +10.0')
ax2.axhline(y=-10.0, color='black', linestyle='--', label='Eşik -10.0')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.show()

print(f"Düşme verisinde maksimum dinamik ivme:  {max(abs(dusme_f)):.2f} m/s²")
print(f"Normal veride maksimum dinamik ivme:    {max(abs(normal_f)):.2f} m/s²")