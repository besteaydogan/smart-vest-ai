import numpy as np
import matplotlib.pyplot as plt

# Zaman ekseni oluştur (10 saniye, her 0.01 saniyede bir veri)
fs = 100  # örnekleme frekansı (Hz)
t = np.arange(0, 10, 1/fs)  # 0'dan 10 saniyeye kadar

# -----------------------------------------------
# 1. YÜRÜME verisi (0-4 saniye arası)
# -----------------------------------------------
# Yürürken ivmeölçer düzenli ve ritmik salınım yapar
yurume = np.sin(2 * np.pi * 2 * t) * 1.5  # 2 Hz ritim, 1.5 genlik

# -----------------------------------------------
# 2. OTURMA verisi (4-7 saniye arası)
# -----------------------------------------------
# Otururken ivmeölçer neredeyse sabit kalır (sadece küçük gürültü)
oturma = np.random.normal(0, 0.1, len(t))  # küçük gürültü

# -----------------------------------------------
# 3. DÜŞME verisi (7-8 saniye arası)
# -----------------------------------------------
# Düşerken ani ve çok büyük bir ivme değişimi olur
dusme = np.zeros(len(t))
dusme_baslangic = int(7 * fs)   # 7. saniyede başlar
dusme_bitis = int(7.5 * fs)     # 7.5 saniyede biter
dusme[dusme_baslangic:dusme_bitis] = 8.0  # ani yüksek ivme

# -----------------------------------------------
# Hepsini birleştir
# -----------------------------------------------
ivme = np.zeros(len(t))
ivme[:int(4*fs)] = yurume[:int(4*fs)]           # 0-4 sn: yürüme
ivme[int(4*fs):int(7*fs)] = oturma[int(4*fs):int(7*fs)]  # 4-7 sn: oturma
ivme[int(7*fs):] = dusme[int(7*fs):]            # 7-10 sn: düşme

# Gerçekçi gürültü ekle (sensörler mükemmel ölçüm yapamaz)
gurultu = np.random.normal(0, 0.2, len(t))
ivme = ivme + gurultu

# -----------------------------------------------
# Grafiği çiz
# -----------------------------------------------
plt.figure(figsize=(12, 5))
plt.plot(t, ivme, color='steelblue', linewidth=0.8)

# Bölgeleri renklendir
plt.axvspan(0, 4, alpha=0.1, color='green', label='Yürüme')
plt.axvspan(4, 7, alpha=0.1, color='blue', label='Oturma')
plt.axvspan(7, 10, alpha=0.1, color='red', label='Düşme')

plt.title('Sahte IMU Verisi — İvmeölçer (Z ekseni)')
plt.xlabel('Zaman (saniye)')
plt.ylabel('İvme (m/s²)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print("Veri üretildi!")
print(f"Toplam veri noktası: {len(t)}")
print(f"Örnekleme frekansı: {fs} Hz")