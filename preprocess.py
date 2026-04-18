import numpy as np
import os
from pathlib import Path

# Merkezden tüm fonksiyonları (28 özellik çıkaran yeni fonksiyon dahil) çekiyoruz
try:
    from utils import sisfall_oku, vektor_ivme, butterworth_filtre, ozellik_cikar
except ImportError:
    print("❌ HATA: 'utils.py' dosyası bulunamadı. Lütfen kodla aynı klasörde olduğundan emin ol.")
    exit()

# -----------------------------------------------
# 0. Dinamik Klasör Yapılandırması
# -----------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
VERI_DIR = BASE_DIR / "veri"  # Ham txt dosyalarının aranacağı ana klasör
DATA_DIR = BASE_DIR / "data"  # İşlenmiş npy dosyalarının kaydedileceği klasör

# İşlenmiş veriler için 'data' klasörünü oluştur (yoksa)
DATA_DIR.mkdir(exist_ok=True)

if not VERI_DIR.exists():
    print(f"❌ HATA: 'veri' klasörü bulunamadı! Aranan yol: {VERI_DIR}")
    exit()

# -----------------------------------------------
# Kayan Pencere Parametreleri
# -----------------------------------------------
WINDOW_SIZE = 200  # 1 saniye (@ 200Hz)
WINDOW_STEP = 100  # 0.5 saniye kaydır (%50 overlap)
MIN_SAMPLES = 300  # Bu sayının altındaki çok kısa dosyaları atla


def dosyadan_pencereler(dosya_yolu: str, dosya_tipi_dusme_mi: bool, kisi_id: int):
    '''Tek bir SisFall dosyasından pencereli örnekler üretir ve DİNAMİK etiketler.'''
    veri = sisfall_oku(dosya_yolu)
    if len(veri) < MIN_SAMPLES:
        return [], [], []

    ivme = vektor_ivme(veri)
    ivme_f = butterworth_filtre(ivme)

    # GERÇEK ÇARPMA ANINI BUL (Sadece düşme dosyaları için)
    # Düşme anı, ivmenin (G kuvvetinin) en şiddetli olduğu andır (Tepe noktası)
    carpma_indeksi = np.argmax(ivme_f) if dosya_tipi_dusme_mi else -1

    X_pencere, y_pencere, kisi_pencere = [], [], []

    # Veriyi 1 saniyelik pencerelere bölerek kaydır
    for start in range(0, len(ivme_f) - WINDOW_SIZE, WINDOW_STEP):
        end = start + WINDOW_SIZE
        pencere = ivme_f[start:end]
        ozellik = ozellik_cikar(pencere)

        # --- ZAMAN DAMGALI DİNAMİK ETİKETLEME ---
        dinamik_etiket = 0

        if dosya_tipi_dusme_mi:
            # Eğer gerçek çarpma anı, bu pencerenin İÇİNEYSE veya çok yakınındaysa, o zaman bu pencere DÜŞMEDİR.
            # (Çarpma anının +- 50 örnek yakınına tolerans tanıyoruz)
            if (start - 50) <= carpma_indeksi <= (end + 50):
                dinamik_etiket = 1
            else:
                # Dosya düşme dosyası olsa bile, teyze şu an sadece yürüyor veya yatıyor!
                dinamik_etiket = 0
        else:
            dinamik_etiket = 0  # Zaten normal hareket (ADL) dosyası

        X_pencere.append(ozellik)
        y_pencere.append(dinamik_etiket)  # Bütün dosya yerine sadece çarpma anı 1 oldu!
        kisi_pencere.append(kisi_id)

    return X_pencere, y_pencere, kisi_pencere


def sisfall_isle(veri_klasoru):
    '''Tüm SisFall klasörünü pencereli özellik ve kimlik matrisine dönüştürür.'''
    X_tum, y_tum, kisi_tum = [], [], []

    print("Veriler ZAMAN DAMGALI etiketleniyor ve Kimlikler Kaydediliyor. Lütfen bekleyin...")

    # RGLOB ile veri klasörü ve altındaki tüm txt dosyalarını otomatik buluruz
    tum_dosyalar = list(veri_klasoru.rglob("*.txt"))

    for dosya_yolu in tum_dosyalar:
        dosya_adi = dosya_yolu.name

        # Sadece F (Düşme) ve D (Normal) ile başlayan dosyaları al
        if not (dosya_adi.startswith('F') or dosya_adi.startswith('D')):
            continue

        # İsimden kişi numarasını bul (Örn: F01_SA01_R01.txt -> SA01 -> 1)
        try:
            kisi_kodu = dosya_adi.split('_')[1]
            su_anki_kisi = int(kisi_kodu[2:])
        except:
            continue

        # Bu bir düşme dosyası mı? (True / False)
        dosya_tipi_dusme_mi = dosya_adi.startswith('F')

        # Dosya yolunu string'e çevirip pencerelere yolluyoruz
        X, y, kisi = dosyadan_pencereler(str(dosya_yolu), dosya_tipi_dusme_mi, su_anki_kisi)
        X_tum.extend(X)
        y_tum.extend(y)
        kisi_tum.extend(kisi)

    return np.array(X_tum), np.array(y_tum), np.array(kisi_tum)


# -----------------------------------------------
# Çalıştırma ve Kaydetme
# -----------------------------------------------
if __name__ == '__main__':
    X, y, k = sisfall_isle(VERI_DIR)

    print(f"\n--- İŞLEM TAMAMLANDI ---")
    print(f"Oluşturulan toplam pencere (örnek) sayısı: {len(X)}")
    print(f"GERÇEK Çarpma Anı (Düşme) Pencereleri:   {sum(y == 1)}")
    print(f"Normal Hareket (Yürüme/Yatma) Pencereleri: {sum(y == 0)}")

    # Dosyaları proje ana dizinindeki 'data' klasörüne kaydet
    np.save(DATA_DIR / "X_pencereli.npy", X)
    np.save(DATA_DIR / "y_pencereli.npy", y)
    np.save(DATA_DIR / "kisi_id_pencereli.npy", k)

    print(f"\n✅ MÜKEMMEL TEMİZLİKTEKİ Veriler ve LOSO Kimlikleri '{DATA_DIR}' klasörüne kaydedildi!")