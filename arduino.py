import serial
import time
import math

# AYARLAR
PORT = "COM1"  # Proteus'un bağlı olduğu port
DOSYA_YOLU = r"C:\Users\beste\PycharmProjects\smart_vest\veri\sisfall\SisFall_dataset\SA01\F15_SA01_R01.txt"

try:
    ser = serial.Serial(PORT, 115200, timeout=1)
    print(f"Bağlantı kuruldu: {PORT}")

    with open(DOSYA_YOLU, 'r') as f:
        for satir in f:
            # Veriyi temizle (SisFall formatı: X, Y, Z;)
            parcalar = satir.strip().replace(';', '').split(',')
            if len(parcalar) >= 3:
                # SisFall verileri genellikle ham ADC değeridir, g'ye çevrilmelidir (Örn: / 256.0)
                # Eğer veriler zaten g cinsindeyse bu bölmeyi kaldırın
                x = float(parcalar[0]) / 256.0
                y = float(parcalar[1]) / 256.0
                z = float(parcalar[2]) / 256.0

                veri_paketi = f"{x:.2f},{y:.2f},{z:.2f}\n"
                ser.write(veri_paketi.encode())

                # Gerçek zamanlı simülasyon hızı
                time.sleep(0.01)  # 100Hz

except Exception as e:
    print(f"Hata: {e}")
finally:
    if 'ser' in locals(): ser.close()