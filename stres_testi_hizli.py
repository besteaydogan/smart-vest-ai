import os
import time
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

try:
    from utils import sisfall_oku, vektor_ivme, butterworth_filtre, ozellik_cikar
except ImportError:
    print("[HATA] Lütfen 'utils.py' dosyasının bu klasörde olduğundan emin ol.")
    exit()

# --- 0. DİNAMİK YOL YAPILANDIRMASI ---
BASE_DIR = Path(__file__).resolve().parent
# Senin yapına göre araya "sisfall" klasörünü ekledik:
VERI_SETI_DIR = BASE_DIR / "veri" / "sisfall" / "SisFall_dataset"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

# Rapor klasörü yoksa oluştur
REPORTS_DIR.mkdir(exist_ok=True)

# --- AYARLAR ---
FS = 200
PENCERE_BOYUTU = 200  # 1 saniye
ADIM_KAYMASI = 20  # Karar sıklığı (Simülasyonla uyumlu)

print("==================================================")
print("⚡ AKILLI YELEK - HIZLANDIRILMIŞ STRES TESTİ ⚡")
print("==================================================\n")

# --- 1. MODEL YÜKLEME ---
try:
    model = joblib.load(MODELS_DIR / 'best_model.pkl')
    scaler = joblib.load(MODELS_DIR / 'scaler.pkl')
    print(f"[BİLGİ] Yapay Zeka modeli '{MODELS_DIR}' klasöründen yüklendi.")
except Exception as e:
    print(f"[HATA] Model bulunamadı! Yol: {MODELS_DIR}\nDetay: {e}")
    exit()

test_uydulari = []
dogru_dusme, kacirilan, yanlis_alarm, dogru_normal = 0, 0, 0, 0

# SA ile başlayan tüm kişi klasörlerini bul
if not VERI_SETI_DIR.exists():
    print(f"[HATA] Veri seti klasörü bulunamadı: {VERI_SETI_DIR}")
    exit()

kisi_klasorleri = sorted([k for k in VERI_SETI_DIR.iterdir() if k.is_dir() and k.name.startswith('SA')])
toplam_kisi = len(kisi_klasorleri)

baslangic_zamani = time.time()

# --- 2. TOPLU TEST DÖNGÜSÜ ---
for idx, klasor_yolu in enumerate(kisi_klasorleri):
    print(f"[{idx + 1}/{toplam_kisi}] {klasor_yolu.name} kişisi işleniyor...")

    dosyalar = sorted([d for d in klasor_yolu.glob('*.txt')])

    for dosya_yolu in dosyalar:
        dosya_adi = dosya_yolu.name
        gercek_durum = "DUSME" if dosya_adi.startswith('F') else "NORMAL"

        try:
            ham_veri = sisfall_oku(str(dosya_yolu))
            if len(ham_veri) < PENCERE_BOYUTU: continue
            ivme_akisi = vektor_ivme(ham_veri)
        except:
            continue

        # 1. Veriyi pencerelere böl
        pencereler = []
        for i in range(0, len(ivme_akisi) - PENCERE_BOYUTU, ADIM_KAYMASI):
            pencereler.append(ivme_akisi[i:i + PENCERE_BOYUTU])

        if not pencereler: continue

        # 2. Hibrit Uyku Filtresi: Sadece şiddetli hareket olan pencereleri analiz et
        # İşlemi hızlandırmak için filtrelenmiş verinin max değerine bakıyoruz
        gecerli_pencereler = [p for p in pencereler if np.max(np.abs(butterworth_filtre(p))) >= 4.0]

        tespit_edildi = False

        if len(gecerli_pencereler) > 0:
            # 3. Özellikleri topluca çıkar ve ölçeklendir
            ozellik_matrisi = [ozellik_cikar(butterworth_filtre(p)) for p in gecerli_pencereler]
            ozellik_scaled = scaler.transform(ozellik_matrisi)

            # 4. Yapay Zekaya toplu sorgu gönder
            olasiliklar = model.predict_proba(ozellik_scaled)[:, 1]

            # 5. Herhangi bir pencere %85 güven eşiğini aştı mı?
            if np.any(olasiliklar > 0.85):
                tespit_edildi = True

        # --- 3. İSTATİSTİKSEL DEĞERLENDİRME ---
        durum_kodu = ""
        if gercek_durum == "DUSME" and tespit_edildi:
            dogru_dusme += 1;
            durum_kodu = "TP"
        elif gercek_durum == "DUSME" and not tespit_edildi:
            kacirilan += 1;
            durum_kodu = "FN"
        elif gercek_durum == "NORMAL" and tespit_edildi:
            yanlis_alarm += 1;
            durum_kodu = "FP"
        elif gercek_durum == "NORMAL" and not tespit_edildi:
            dogru_normal += 1;
            durum_kodu = "TN"

        test_uydulari.append({
            "Kisi": klasor_yolu.name, "Dosya": dosya_adi, "Gercek_Durum": gercek_durum,
            "Sonuc": durum_kodu
        })

bitis_zamani = time.time()

# --- 4. RAPORLAMA VE KAYIT ---
csv_yolu = REPORTS_DIR / "stres_testi_sonuclari_hizli.csv"
df = pd.DataFrame(test_uydulari)
df.to_csv(csv_yolu, index=False)

toplam_dosya = dogru_dusme + kacirilan + yanlis_alarm + dogru_normal
duyarlilik = (dogru_dusme / (dogru_dusme + kacirilan)) * 100 if (dogru_dusme + kacirilan) > 0 else 0
ozgulluk = (dogru_normal / (dogru_normal + yanlis_alarm)) * 100 if (dogru_normal + yanlis_alarm) > 0 else 0

print("\n==================================================")
print("📊 HIZLI STRES TESTİ TAMAMLANDI!")
print(f"⏱️ Toplam Süre: {(bitis_zamani - baslangic_zamani):.1f} saniye")
print(f"📁 İncelenen Toplam Dosya: {toplam_dosya}")
print(f"📄 Rapor Kaydedildi: {csv_yolu}")
print("==================================================")
print(f"✅ Doğru Yakalanan Düşme (TP): {dogru_dusme}")
print(f"❌ Kaçırılan Düşme (FN)       : {kacirilan}")
print(f"✅ Doğru Normal Hareket (TN) : {dogru_normal}")
print(f"⚠️ Yanlış Alarm (FP)         : {yanlis_alarm}")
print("--------------------------------------------------")
print(f"🎯 Duyarlılık (Düşenleri Yakalama) : %{duyarlilik:.1f}")
print(f"🛡️ Özgüllük (Normali Ayırt Etme)   : %{ozgulluk:.1f}")
print("==================================================")