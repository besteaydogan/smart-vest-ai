import numpy as np
import matplotlib.pyplot as plt
import time
import os
import sys
from pathlib import Path

# Motoru ve yardımcı fonksiyonları içeri aktar
try:
    from pencere_motoru import AkilliYelekMotoru
    from utils import sisfall_oku, vektor_ivme
except ImportError:
    print("[HATA] Lütfen 'pencere_motoru.py' ve 'utils.py' dosyalarının bu klasörde olduğundan emin ol.")
    sys.exit()

# -----------------------------------------------
# 0. Dinamik Dosya Seçimi
# -----------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
VERI_DIR = BASE_DIR / "veri"

# 'veri' klasöründeki ilk düşme (F) dosyasını otomatik bul
dusme_dosyalari = list(VERI_DIR.rglob("F*.txt"))

if len(dusme_dosyalari) > 0:
    DOSYA_YOLU = dusme_dosyalari[0]  # Listeden ilk dosyayı çek
    print(f"[BİLGİ] Gerçek SisFall dosyası bulundu ve yükleniyor: {DOSYA_YOLU.name}")
    GERCEK_VERI_VAR = True
else:
    print(f"[UYARI] '{VERI_DIR}' içinde hiç düşme dosyası bulunamadı! Simülasyon SAHTE veri ile başlatılıyor...")
    GERCEK_VERI_VAR = False
    DOSYA_YOLU = None

FS = 200


# -----------------------------------------------
# 1. Simüle Edilmiş MQTT İstemcisi
# -----------------------------------------------
class MockMQTTClient:
    def __init__(self):
        self.bagli = False

    def connect(self):
        print("[MQTT] Sunucuya bağlanılıyor (Simülasyon)...")
        self.bagli = True
        print("[MQTT] Bağlantı başarılı!")

    def publish(self, topic, message):
        if self.bagli:
            print(f"\n>>>> [MQTT GÖNDERİLDİ] Topic: {topic} | Mesaj: {message} <<<<\n")


# --- SİSTEMİ BAŞLAT ---
motor = AkilliYelekMotoru(karar_sikligi=20)
mqtt = MockMQTTClient()
mqtt.connect()

if GERCEK_VERI_VAR:
    ham_veri = sisfall_oku(str(DOSYA_YOLU))
    ivme_akisi = vektor_ivme(ham_veri)
else:
    # DOSYA BULUNAMAZSA DEVREYE GİRECEK SAHTE VERİ
    t_sahte = np.arange(0, 15, 1 / FS)
    ivme_akisi = np.random.normal(0, 0.5, len(t_sahte))
    ivme_akisi[int(7.0 * FS):int(7.2 * FS)] = 8.5

toplam_veri_sayisi = len(ivme_akisi)
t_ekseni = np.arange(toplam_veri_sayisi) / FS

# --- MOTORU ARKA PLANDA ÇALIŞTIR ---
print("\n[MOTOR] Veriler işleniyor, lütfen bekleyin...")
basla = time.time()

y_durum_data = []
dusme_yakalandi = False
dusme_ani_sn = None

for i, ivme in enumerate(ivme_akisi):
    durum = motor.veri_ekle_ve_kontrol_et(ivme)

    if durum == 0 and len(y_durum_data) > 0:
        y_durum_data.append(y_durum_data[-1])
    elif durum == 0:
        y_durum_data.append(1)
    else:
        y_durum_data.append(durum)

    if durum == 2 and not dusme_yakalandi:
        dusme_yakalandi = True
        dusme_ani_sn = i / FS
        # MQTT ile uyarıyı fırlat
        mqtt.publish("akilli_yelek/alarm", f'{{"durum": "DUSME", "zaman_sn": {dusme_ani_sn:.2f}}}')

bitir = time.time()
print(f"[MOTOR] İşlem tamamlandı. (Süre: {(bitir - basla):.2f} saniye)")

# --- SONUCU ÇİZ ---
fig, (ax_sinyal, ax_durum) = plt.subplots(2, 1, figsize=(12, 7), gridspec_kw={'height_ratios': [3, 1]}, sharex=True)
fig.canvas.manager.set_window_title('Akıllı Yelek Simülasyon Sonucu')

ax_sinyal.plot(t_ekseni, ivme_akisi, color='steelblue', lw=1.5, label='Vektörel İvme')
ax_sinyal.axhline(4.0, color='orange', linestyle=':', alpha=0.8, label='Hibrit Uyku Eşiği (4.0)')
ax_sinyal.axhline(6.0, color='red', linestyle='--', alpha=0.5, label='Kritik Eşik (6.0)')

if dusme_yakalandi:
    ax_sinyal.axvline(dusme_ani_sn, color='darkred', lw=2, label=f'Alarm Anı ({dusme_ani_sn:.2f}s)')
    ax_sinyal.set_facecolor('#ffe6e6')
ax_sinyal.set_title(f"Sensör Akışı (Vektörel İvme) - {DOSYA_YOLU.name if GERCEK_VERI_VAR else 'SAHTE VERİ'}")
ax_sinyal.set_ylabel("İvme (m/s²)")
ax_sinyal.legend(loc='upper right')
ax_sinyal.grid(True, linestyle=':', alpha=0.6)

ax_durum.step(t_ekseni, y_durum_data, color='darkred' if dusme_yakalandi else 'green', lw=2)
ax_durum.set_ylim(0.5, 2.5)
ax_durum.set_yticks([1, 2])
ax_durum.set_yticklabels(['Normal (1)', 'DÜŞME! (2)'])
ax_durum.set_title("Yapay Zeka Karar Geçmişi")
ax_durum.set_xlabel("Zaman (saniye)")
ax_durum.grid(True, axis='y', linestyle=':', alpha=0.6)

plt.tight_layout()
plt.show()