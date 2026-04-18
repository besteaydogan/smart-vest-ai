import numpy as np
import scipy.io as sio
from pathlib import Path

# Merkezden fonksiyonları çek
try:
    from utils import sisfall_oku, vektor_ivme, butterworth_filtre
except ImportError:
    print("❌ HATA: 'utils.py' dosyası bulunamadı. Lütfen kodla aynı klasörde olduğundan emin ol.")
    exit()

# -----------------------------------------------
# 0. Dinamik Klasör Yapılandırması
# -----------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
VERI_DIR = BASE_DIR / "veri"
DATA_DIR = BASE_DIR / "data"

# Çıktı için data klasörü yoksa oluştur
DATA_DIR.mkdir(exist_ok=True)

if not VERI_DIR.exists():
    print(f"❌ HATA: 'veri' klasörü bulunamadı! Lütfen yolları kontrol et.")
    exit()

# -----------------------------------------------
# 1. Simülasyon İçin Örnek Dosyaları Dinamik Bul
# -----------------------------------------------
print("Simulink için veriler hazırlanıyor...")

# veri klasöründeki ilk F ve D dosyalarını otomatik bul
dusme_dosyalar = list(VERI_DIR.rglob("F*.txt"))
normal_dosyalar = list(VERI_DIR.rglob("D*.txt"))

if not dusme_dosyalar or not normal_dosyalar:
    print(f"❌ HATA: '{VERI_DIR}' içinde test edilecek düşme (F) veya normal (D) dosyası bulunamadı!")
    exit()

# Listeden ilk dosyaları seçiyoruz
dusme_dosya  = dusme_dosyalar[0]
normal_dosya = normal_dosyalar[0]

print(f"Seçilen Düşme Dosyası: {dusme_dosya.name}")
print(f"Seçilen Normal Dosya:  {normal_dosya.name}")

dusme_veri  = sisfall_oku(dusme_dosya)
normal_veri = sisfall_oku(normal_dosya)

# -----------------------------------------------
# 2. Vektörel İvme ve Filtreleme (Sinyali Temizle)
# -----------------------------------------------
dusme_f  = butterworth_filtre(vektor_ivme(dusme_veri))
normal_f = butterworth_filtre(vektor_ivme(normal_veri))

# -----------------------------------------------
# 3. Zaman Eksenini Oluştur (200 Hz'e göre)
# -----------------------------------------------
fs = 200
t_dusme  = np.arange(len(dusme_f))  / fs
t_normal = np.arange(len(normal_f)) / fs

# -----------------------------------------------
# 4. Simulink'in Beklediği [Zaman, Sinyal] Matrisini Hazırla
# -----------------------------------------------
# Simulink "From Workspace" bloku N satır, 2 sütun bekler.
dusme_ts  = np.column_stack([t_dusme, dusme_f])
normal_ts = np.column_stack([t_normal, normal_f])

# -----------------------------------------------
# 5. MAT Dosyası Olarak Kaydet (.mat)
# -----------------------------------------------
export_data = {
    'dusme_signal':  dusme_ts,
    'normal_signal': normal_ts,
    'fs':            200,
    'optimal_esik':  6.0,  # FSM Grid Search'ten bulduğumuz altın değer!
    'optimal_sure':  5     # FSM Grid Search'ten bulduğumuz altın değer!
}

# MAT dosyasını projenin data klasörüne kaydediyoruz
cikis_yolu = DATA_DIR / 'sisfall_simulink.mat'
sio.savemat(cikis_yolu, export_data)

print(f"\n✅ BAŞARILI! Simulink export dosyası oluşturuldu.")
print(f"📍 Dosya Konumu: {cikis_yolu}")
print("Bu dosyayı MATLAB/Simulink ortamına rahatlıkla yükleyebilirsiniz.")