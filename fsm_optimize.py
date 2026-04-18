import numpy as np
import os
import itertools
import time
from pathlib import Path

# Merkezden fonksiyonları çek
try:
    from utils import sisfall_oku, vektor_ivme, butterworth_filtre
except ImportError:
    print("❌ HATA: 'utils.py' dosyası bulunamadı. Lütfen kodla aynı klasörde olduğundan emin ol.")
    exit()

# -----------------------------------------------
# 1. FSM (Durum Makinesi) Algoritması
# -----------------------------------------------
def fsm_dusme_tespit(ivme_f, esik, sure_esigi):
    durum = 0
    sayac = 0
    for ivme in ivme_f:
        if abs(ivme) > esik:
            if durum == 0:
                durum = 1
                sayac = 1
            elif durum == 1:
                sayac += 1
                if sayac >= sure_esigi:
                    return True
        else:
            durum = 0
            sayac = 0
    return False

# -----------------------------------------------
# 2. Dinamik Yollar ve Dosya Bulma
# -----------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
VERI_DIR = BASE_DIR / "veri"

if not VERI_DIR.exists():
    print(f"❌ HATA: 'veri' klasörü bulunamadı!")
    exit()

dusme_dosyalar = list(VERI_DIR.rglob("F*.txt"))
normal_dosyalar = list(VERI_DIR.rglob("D*.txt"))

print(f"📁 Bulunan Dosyalar: {len(dusme_dosyalar)} Düşme, {len(normal_dosyalar)} Normal\n")

# -----------------------------------------------
# 3. YENİ: VERİLERİ SADECE 1 KERE OKU VE RAM'E AL (HIZLANDIRICI ADIM)
# -----------------------------------------------
print("🚀 Aşama 1: Dosyalar okunup filtreleniyor (Bu sadece 1 kez yapılacak)...")
basla_okuma = time.time()

hazir_dusme_verileri = []
for dosya_yolu in dusme_dosyalar:
    veri = sisfall_oku(dosya_yolu)
    if len(veri) > 0:
        ivme_f = butterworth_filtre(vektor_ivme(veri))
        hazir_dusme_verileri.append(ivme_f)

hazir_normal_verileri = []
for dosya_yolu in normal_dosyalar:
    veri = sisfall_oku(dosya_yolu)
    if len(veri) > 0:
        ivme_f = butterworth_filtre(vektor_ivme(veri))
        hazir_normal_verileri.append(ivme_f)

print(f"✅ Okuma bitti! ({time.time() - basla_okuma:.1f} saniye)")

# -----------------------------------------------
# 4. Grid Search (Artık Çok Hızlı)
# -----------------------------------------------
ESIK_ARALIGI = np.arange(5.0, 20.0, 1.0)
SURE_ARALIGI = range(1, 6)

en_iyi_f1 = 0
en_iyi_params = (0, 0)

print("\n⚡ Aşama 2: Kombinasyonlar Hafıza (RAM) üzerinden deneniyor...")
basla_grid = time.time()

for esik, sure in itertools.product(ESIK_ARALIGI, SURE_ARALIGI):
    tp = fp = fn = tn = 0

    # Dosya okumak yerine RAM'deki hazır filtrelenmiş listeyi geziyoruz!
    for ivme_f in hazir_dusme_verileri:
        if fsm_dusme_tespit(ivme_f, esik, sure): tp += 1
        else: fn += 1

    for ivme_f in hazir_normal_verileri:
        if fsm_dusme_tespit(ivme_f, esik, sure): fp += 1
        else: tn += 1

    precision = tp / (tp + fp + 1e-10)
    recall    = tp / (tp + fn + 1e-10)
    f1        = 2 * precision * recall / (precision + recall + 1e-10)

    if f1 > en_iyi_f1:
        en_iyi_f1 = f1
        en_iyi_params = (esik, sure)
        print(f"🏆 Yeni Rekor! -> Eşik: {esik} | Süre: {sure} | F1-Skor: {f1:.4f}") # Hassasiyeti 4 haneye çıkardık

print(f"\n========== NİHAİ OPTİMİZASYON SONUCU ==========")
print(f"⏱️ Optimizasyon Süresi: {time.time() - basla_grid:.1f} saniye")
print(f"Akıllı Yelek için En Güvenli İvme Eşiği: {en_iyi_params[0]} m/s²")
print(f"Akıllı Yelek için En Güvenli Süre Eşiği: {en_iyi_params[1]} pencere")
print(f"Bu değerlerle elde edilen doğruluk: %{en_iyi_f1*100:.1f}")
print("===============================================")