import joblib
from pathlib import Path

# micromlgen kütüphanesinin yüklü olduğundan emin ol (pip install micromlgen)
try:
    from micromlgen import port
except ImportError:
    print("❌ HATA: 'micromlgen' kütüphanesi bulunamadı!")
    print("Lütfen terminale şunu yazarak yükle: pip install micromlgen")
    exit()

# -----------------------------------------------
# 0. Dinamik Klasör Yapılandırması
# -----------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

# -----------------------------------------------
# 1. Modeli Yerel Klasörden Yükle
# -----------------------------------------------
model_yolu = MODELS_DIR / "best_model.pkl"

if not model_yolu.exists():
    print(f"❌ HATA: Model dosyası bulunamadı! Aranan yol: {model_yolu}")
    print("Lütfen önce modeli eğiten scripti çalıştır.")
    exit()

print(f"[İŞLEM] {model_yolu.name} yükleniyor...")
model = joblib.load(model_yolu)

# -----------------------------------------------
# 2. Modeli C++ (Arduino/ESP32) Koduna Çevir
# -----------------------------------------------
print("[İŞLEM] Model C++ koduna (microml) dönüştürülüyor...")
# Bu işlem modelin karmaşıklığına göre birkaç saniye sürebilir
c_kodu = port(model)

# -----------------------------------------------
# 3. model.h Dosyasını Kaydet
# -----------------------------------------------
kayit_yolu = MODELS_DIR / "model.h"

with open(kayit_yolu, "w", encoding="utf-8") as f:
    f.write(c_kodu)

print("\n" + "="*40)
print("🎉 TEBRİKLER! ESP32 için 'model.h' oluşturuldu.")
print(f"📍 Konum: {kayit_yolu}")
print("="*40)
print("\n👉 Sırada Ne Var?")
print("1. Arduino IDE veya PlatformIO projesini aç.")
print("2. Bu ürettiğimiz 'model.h' dosyasını proje klasörüne kopyala.")
print("3. Kodunun başına #include \"model.h\" ekleyerek tahmin yapmaya başla!")