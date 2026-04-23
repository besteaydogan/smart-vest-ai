import serial
import time
import math

# --- AYARLAR ---
SERIAL_PORT = 'COM1'
BAUD_RATE = 115200


def kusursuz_senaryoyu_baslat():
    print("=" * 50)
    print(" 🎬 AKILLI YELEK KUSURSUZ FİLM SENARYOSU 🎬 ")
    print("=" * 50)
    print("Senaryo Akışı:")
    print(" 0-5 sn  : Ayakta Durma")
    print(" 5-10 sn : Tempolu Yürüyüş")
    print(" 10. sn  : ŞİDDETLİ DÜŞME!")
    print(" 11-15 sn: Yerde Hareketsiz Kalma\n")

    input("👉 Başlamak için ENTER'a basın...")

    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
        print(f"\n✅ {SERIAL_PORT} Portuna Bağlanıldı. Aksiyon Başlıyor!\n")

        # 15 saniyelik senaryo (Saniyede 10 veri = 150 döngü)
        for i in range(150):
            saniye = i / 10.0

            # 1. SAHNE: DURMA (Sadece 1g yerçekimi)
            if saniye < 5.0:
                x, y, z = 0.0, 0.0, 1.0
                sahne_bilgisi = "🧍 DURUYOR"

            # 2. SAHNE: YÜRÜME (Sinüs dalgası ile kolların sallanmasını taklit ediyoruz)
            elif saniye < 10.0:
                x = 0.5 * math.sin(saniye * 5)
                y = 0.5 * math.cos(saniye * 5)
                z = 1.0 + 0.8 * math.sin(saniye * 8)
                sahne_bilgisi = "🚶 YÜRÜYOR"

            # 3. SAHNE: DÜŞME ANI (Çok şiddetli anlık ivme fırlaması)
            elif 10.0 <= saniye < 11.0:
                x, y, z = 2.5, -2.5, 4.5
                sahne_bilgisi = "💥 DÜŞÜYOR !!!"

            # 4. SAHNE: YERDE YATMA (Yine 1g yerçekimi)
            else:
                x, y, z = 0.0, 1.0, 0.0  # Yüzüstü yatıyor (Yerçekimi artık Y ekseninde)
                sahne_bilgisi = "🛌 YERDE YATIYOR"

            # Veriyi Arduino'ya Gönder
            mesaj = f"{x:.2f},{y:.2f},{z:.2f}\n"
            ser.write(mesaj.encode('utf-8'))

            # Ekrana da yazdıralım ki Proteus ile eşzamanlı takip et
            print(f"[{saniye:04.1f}s] {sahne_bilgisi:15} | X:{x:5.2f} Y:{y:5.2f} Z:{z:5.2f}")

            time.sleep(0.1)  # 10Hz hız

        print("\n✅ Senaryo Başarıyla Tamamlandı!")

    except serial.SerialException as e:
        print(f"\n❌ Port Hatası: VSPD açık mı? Hata: {e}")
    finally:
        if 'ser' in locals() and ser.is_open:
            ser.close()


if __name__ == "__main__":
    kusursuz_senaryoyu_baslat()