import os
import time
import numpy as np
import pandas as pd
from pathlib import Path
import sys

# Motoru ve yardımcı fonksiyonları içeri aktar
try:
    from pencere_motoru import AkilliYelekMotoru
    from utils import sisfall_oku, vektor_ivme
except ImportError:
    print("[HATA] Lütfen 'pencere_motoru.py' ve 'utils.py' dosyalarının bu klasörde olduğundan emin ol.")
    sys.exit()

# --- 0. DİNAMİK YOL YAPILANDIRMASI ---
BASE_DIR = Path(__file__).resolve().parent
# Senin yapına göre klasör yolu:
ANA_KLASOR = BASE_DIR / "veri" / "sisfall" / "SisFall_dataset"
REPORTS_DIR = BASE_DIR / "reports"

# Rapor klasörü yoksa oluştur
REPORTS_DIR.mkdir(exist_ok=True)

if not ANA_KLASOR.exists():
    print(f"[HATA] Veri seti klasörü bulunamadı: {ANA_KLASOR}")
    sys.exit()

# --- AYARLAR ---
FS = 200  # Örnekleme frekansı

print("==================================================")
print("🚀 AKILLI YELEK - OTOMATİK STRES TESTİ BAŞLIYOR 🚀")
print("==================================================\n")

# Motoru SADECE BİR KERE başlatıyoruz
# Modelleri models/ klasöründen otomatik çekecektir (pencere_motoru içindeki ayar sayesinde)
motor = AkilliYelekMotoru(karar_sikligi=20)

test_uydulari = []
dogru_dusme = 0  # TP
kacirilan = 0  # FN
yanlis_alarm = 0  # FP
dogru_normal = 0  # TN

# Klasörleri tara (SA01, SA02...)
kisi_klasorleri = sorted([k for k in ANA_KLASOR.iterdir() if k.is_dir() and k.name.startswith('SA')])
toplam_kisi = len(kisi_klasorleri)

baslangic_zamani = time.time()

for idx, klasor_yolu in enumerate(kisi_klasorleri):
    klasor_adi = klasor_yolu.name
    print(f"[{idx + 1}/{toplam_kisi}] {klasor_adi} kişisinin verileri test ediliyor...")

    dosyalar = sorted([d for d in klasor_yolu.glob('*.txt')])

    for dosya_yolu in dosyalar:
        dosya_adi = dosya_yolu.name
        gercek_durum = "DUSME" if dosya_adi.startswith('F') else "NORMAL"

        # 1. Dosyayı oku
        try:
            ham_veri = sisfall_oku(str(dosya_yolu))
            if len(ham_veri) < 500: continue
            ivme_akisi = vektor_ivme(ham_veri)
        except Exception:
            continue

        # 2. MOTORU SIFIRLA! (Çok kritik: Önceki dosyanın verisi tamponda kalmasın)
        motor.tampon.clear()
        motor.toplam_adim = 0

        # 3. Dosyayı saniye saniye motora yedir
        tespit_edildi = False
        tespit_adimi = 0

        for adim, ivme in enumerate(ivme_akisi):
            karar = motor.veri_ekle_ve_kontrol_et(ivme)

            if karar == 2:  # DÜŞME TESPİT EDİLDİ
                tespit_edildi = True
                tespit_adimi = adim
                break

                # 4. Sonuçları Değerlendir
        durum_kodu = ""
        gecikme_ms = 0.0

        if gercek_durum == "DUSME" and tespit_edildi:
            dogru_dusme += 1;
            durum_kodu = "TP"
            # Gecikme hesabı (Eşik aşımı ile karar anı arasındaki fark)
            esigi_astigi_adim = 0
            for i, val in enumerate(motor.tampon):
                if abs(val) > 6.0:
                    esigi_astigi_adim = adim - len(motor.tampon) + i
                    break
            gecikme_ms = ((adim - esigi_astigi_adim) / FS) * 1000 if esigi_astigi_adim > 0 else 0

        elif gercek_durum == "DUSME" and not tespit_edildi:
            kacirilan += 1;
            durum_kodu = "FN"

        elif gercek_durum == "NORMAL" and tespit_edildi:
            yanlis_alarm += 1;
            durum_kodu = "FP"

        elif gercek_durum == "NORMAL" and not tespit_edildi:
            dogru_normal += 1;
            durum_kodu = "TN"

        # Rapor için kaydet
        test_uydulari.append({
            "Kisi": klasor_adi,
            "Dosya": dosya_adi,
            "Gercek_Durum": gercek_durum,
            "Yapay_Zeka_Karari": "DUSME" if tespit_edildi else "NORMAL",
            "Sonuc": durum_kodu,
            "Tepki_Suresi_sn": tespit_adimi / FS if tespit_edildi else None,
            "Gecikme_ms": gecikme_ms if tespit_edildi else None
        })

bitis_zamani = time.time()

# --- RAPORLAMA ---
csv_yolu = REPORTS_DIR / "stres_testi_sonuclari.csv"
df = pd.DataFrame(test_uydulari)
df.to_csv(csv_yolu, index=False)

toplam_dosya = dogru_dusme + kacirilan + yanlis_alarm + dogru_normal
duyarlilik = (dogru_dusme / (dogru_dusme + kacirilan)) * 100 if (dogru_dusme + kacirilan) > 0 else 0
ozgulluk = (dogru_normal / (dogru_normal + yanlis_alarm)) * 100 if (dogru_normal + yanlis_alarm) > 0 else 0

print("\n==================================================")
print("📊 STRES TESTİ TAMAMLANDI!")
print(f"⏱️ Toplam Süre: {(bitis_zamani - baslangic_zamani):.1f} saniye")
print(f"📁 İncelenen Toplam Dosya: {toplam_dosya}")
print("==================================================")
print(f"✅ Doğru Yakalanan Düşme (TP): {dogru_dusme}")
print(f"❌ Kaçırılan Düşme (FN)       : {kacirilan}")
print(f"✅ Doğru Normal Hareket (TN) : {dogru_normal}")
print(f"⚠️ Yanlış Alarm (FP)         : {yanlis_alarm}")
print("--------------------------------------------------")
print(f"🎯 Duyarlılık (Düşenleri Yakalama) : %{duyarlilik:.1f}")
print(f"🛡️ Özgüllük (Normali Ayırt Etme)   : %{ozgulluk:.1f}")
print("==================================================")
print(f"📄 Detaylı sonuçlar şuraya kaydedildi: {csv_yolu}")