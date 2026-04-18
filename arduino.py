import serial
import time

# --- AYARLAR ---
ser = serial.Serial('COM1', 115200) # Portu açmayı unutmamalıyız
# Buraya sağ tıkladığında kopyaladığın yolu yapıştır:
dosya_yolu = r"C:\Users\beste\PycharmProjects\smart_vest/veri/sisfall/SisFall_dataset/SA18/D01_SA18_R01.txt"

print(f"📡 Dosya okunuyor: {dosya_yolu}")
print("🚀 Gerçek veri akışı başlıyor...")

try:
    with open(dosya_yolu, 'r') as f:
        for satir in f:
            veri = satir.strip() + "\n"
            ser.write(veri.encode())
            print(f"📤 Gönderilen: {satir.strip()}")
            time.sleep(0.01) # 20Hz hızında gönderim
except FileNotFoundError:
    print("❌ HATA: Dosya hala bulunamadı! Lütfen dosya yolunu tekrar kontrol et.")
except Exception as e:
    print(f"❌ Beklenmedik hata: {e}")
finally:
    ser.close()
    print("🛑 Bağlantı kapatıldı.")