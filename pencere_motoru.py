import numpy as np
import joblib
from collections import deque
from pathlib import Path
import time

try:
    from utils import butterworth_filtre, ozellik_cikar
except ImportError:
    print("❌ HATA: 'utils.py' dosyası bulunamadı. Lütfen aynı klasörde olduğundan emin ol.")
    exit()

# -----------------------------------------------
# 0. Dinamik Klasör Yapılandırması
# -----------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"


class AkilliYelekMotoru:
    """
    ESP32'nin içinde çalışacak olan gerçek zamanlı karar mekanizmasının Python simülasyonu.
    Gelen sensör verilerini bir tamponda (buffer) biriktirir ve yeterli veriye ulaşınca
    Yapay Zeka (Random Forest) modeline sorup anlık karar üretir.
    """

    # Varsayılan yolları dinamik MODELS_DIR olarak ayarladık
    def __init__(self, model_yolu=MODELS_DIR / 'best_model.pkl', scaler_yolu=MODELS_DIR / 'scaler.pkl',
                 pencere_boyutu=200, karar_sikligi=10):
        print("[MOTOR] Akıllı Yelek Karar Motoru Başlatılıyor...")

        try:
            self.model = joblib.load(model_yolu)
            self.scaler = joblib.load(scaler_yolu)
            print("[MOTOR] Yapay Zeka modeli ve ölçekleyici başarıyla yüklendi.")
        except Exception as e:
            print(f"[HATA] Model yüklenemedi! Lütfen '{MODELS_DIR}' klasörünü kontrol et.\nDetay: {e}")
            exit()

        self.pencere_boyutu = pencere_boyutu
        self.karar_sikligi = karar_sikligi

        # ESP32'nin RAM'ini taklit eden dairesel tampon
        self.tampon = deque(maxlen=self.pencere_boyutu)
        self.toplam_adim = 0
        self.son_islem_suresi = 0.0

    def veri_ekle_ve_kontrol_et(self, ivme_degeri):
        """
        Her bir saniyenin 200'de 1'inde sensörden gelen tek bir ivme değerini alır.
        0: Veri birikiyor, 1: Normal Hareket, 2: DÜŞME TESPİT EDİLDİ
        """
        self.tampon.append(ivme_degeri)
        self.toplam_adim += 1

        if len(self.tampon) < self.pencere_boyutu:
            return 0

        if self.toplam_adim % self.karar_sikligi != 0:
            return 0

        basla_zaman = time.time()

        ham_pencere = np.array(self.tampon)
        filtrelenmis_pencere = butterworth_filtre(ham_pencere)

        # --- HİBRİT KORUMA (Batarya ve Yanlış Alarm Kurtarıcı) ---
        maks_ivme = np.max(np.abs(filtrelenmis_pencere))
        if maks_ivme < 4.0:
            self.son_islem_suresi = (time.time() - basla_zaman) * 1000
            return 1  # Direkt Normal de ve çık

        # 28 Özelliği çıkar
        ozellikler = ozellik_cikar(filtrelenmis_pencere)

        # Veriyi ölçeklendir
        ozellik_scaled = self.scaler.transform([ozellikler])

        # Yapay Zekaya Olasılık Sor
        olasiliklar = self.model.predict_proba(ozellik_scaled)[0]
        dusme_olasiligi = olasiliklar[1]

        self.son_islem_suresi = (time.time() - basla_zaman) * 1000

        # EŞİK KONTROLÜ (Eminlik %75'ten büyükse)
        if dusme_olasiligi > 0.75:
            return 2  # DÜŞME!
        else:
            return 1  # Normal


# Test Bloğu
if __name__ == "__main__":
    print("Motor test ediliyor...")
    motor = AkilliYelekMotoru()

    print("\nSensörden sahte veriler akıyor...")
    for i in range(250):
        sahte_ivme = np.random.normal(0, 0.5)
        durum = motor.veri_ekle_ve_kontrol_et(sahte_ivme)

        if durum != 0:
            print(
                f"Adım {i}: Yapay Zeka Kararı -> {'DÜŞME!' if durum == 2 else 'Normal'} (Hesap: {motor.son_islem_suresi:.2f} ms)")

    print("Motor testi başarıyla tamamlandı!")