import numpy as np
import joblib
from collections import deque
import time
from pathlib import Path

# Merkezden fonksiyonları çek
try:
    from utils import sisfall_oku, vektor_ivme, butterworth_filtre, ozellik_cikar
except ImportError:
    print("❌ HATA: 'utils.py' dosyası bulunamadı. Lütfen kodla aynı klasörde olduğundan emin ol.")
    exit()

# -----------------------------------------------
# 0. Dinamik Klasör Yapılandırması
# -----------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
VERI_DIR = BASE_DIR / "veri"


# -----------------------------------------------
# 1. Gerçek Zamanlı Karar Motoru Sınıfı (ESP32 Simülasyonu)
# -----------------------------------------------
class GercekZamanliDusmeTespitci:
    def __init__(self, model_yolu=MODELS_DIR / 'best_model.pkl', scaler_yolu=MODELS_DIR / 'scaler.pkl'):
        print("[SİSTEM] Yapay Zeka Beyni Yükleniyor...")

        # Modellerin varlığını kontrol et
        if not model_yolu.exists() or not scaler_yolu.exists():
            print(f"❌ HATA: Yapay Zeka modeli veya Ölçekleyici bulunamadı!")
            print(f"Şu yolları kontrol et:\n- {model_yolu}\n- {scaler_yolu}")
            exit()

        self.model = joblib.load(model_yolu)
        self.scaler = joblib.load(scaler_yolu)

        # 200 kapasiteli hareketli tampon (Sliding Window için)
        self.tampon = deque(maxlen=200)
        self.adim_sayaci = 0

    def yeni_veri_ekle(self, ivme_degeri):
        '''Sensörden gelen tek bir ivme verisini tampona ekler.'''
        self.tampon.append(ivme_degeri)
        self.adim_sayaci += 1

        # Tampon dolmadıysa veya kaydırma adımına (50 örnekte bir) gelmedikçe bekle
        if len(self.tampon) < 200 or self.adim_sayaci % 50 != 0:
            return "BEKLENIYOR"

        # Tampon doldu! Yapay Zekayı uyandır ve tahmin yap
        pencere_dizisi = np.array(self.tampon)

        # Sinyali filtrele ve 28 özelliği çıkar
        filtrelenmis = butterworth_filtre(pencere_dizisi)
        ozellikler = ozellik_cikar(filtrelenmis)

        # Veriyi yapay zekanın anlayacağı ölçeğe getir
        ozellik_scaled = self.scaler.transform([ozellikler])

        # Tahmin yap (1 = Düşme, 0 = Normal)
        tahmin = self.model.predict(ozellik_scaled)[0]

        return "DUSME_TESPIT_EDILDI" if tahmin == 1 else "NORMAL_HAREKET"


# -----------------------------------------------
# 2. Canlı Test (Gerçek Bir Düşme Dosyasını Saniye Saniye Oynat)
# -----------------------------------------------
if __name__ == '__main__':
    tespitci = GercekZamanliDusmeTespitci()

    # Test için 'veri' klasöründeki ilk düşme ('F') dosyasını dinamik olarak bul
    dusme_dosyalari = list(VERI_DIR.rglob("F*.txt"))

    if len(dusme_dosyalari) == 0:
        print(f"❌ HATA: '{VERI_DIR}' içinde test edilecek hiç düşme dosyası (F*.txt) bulunamadı!")
        exit()

    test_dosyasi = dusme_dosyalari[0]  # İlk dosyayı seç

    print(f"\n[TEST] '{test_dosyasi.name}' dosyası sensör akışı gibi oynatılıyor...\n")

    # Dosyayı oku ve vektörel ivmeye (dinamik ivme) çevir
    veri = sisfall_oku(test_dosyasi)
    dinamik_ivme_akisi = vektor_ivme(veri)

    baslangic_zamani = time.time()

    # Verileri sanki saniyede 200 defa sensörden geliyormuş gibi for döngüsüne sok
    for anlik_zaman_adimi, ivme_degeri in enumerate(dinamik_ivme_akisi):

        # Karar motoruna tek bir veri gönder
        durum = tespitci.yeni_veri_ekle(ivme_degeri)

        # Eğer yapay zeka DÜŞME derse alarm ver ve döngüyü durdur!
        if durum == "DUSME_TESPIT_EDILDI":
            gecen_saniye = anlik_zaman_adimi / 200.0
            print(f"🚨 DİKKAT! YERE ÇARPMA ANI YAKALANDI!")
            print(f"⏱️ Tespit Süresi: {gecen_saniye:.2f}. saniye")
            print("💥 HAVA YASTIĞI TETİKLENDİ 💥")
            break

    else:
        print("✅ Simülasyon bitti. Herhangi bir düşme tespit edilmedi.")