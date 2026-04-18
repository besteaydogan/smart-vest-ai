// Otomatik uretildi - Akilli Yelek Projesi
// Agac Derinligi: 5, Yaprak Sayisi: 28
#ifndef KUCUK_MODEL_H
#define KUCUK_MODEL_H

int dusme_tahmin(float* o) {
  if (o[2] <= 7.3418f) { // maks
    if (o[5] <= 0.1596f) { // iqr
      if (o[11] <= 0.9339f) { // rms
        if (o[18] <= 0.0342f) { // f_std
          if (o[2] <= 3.2244f) { // maks
            return 0; // normal
          } else {
            return 1; // DUSME
          }
        } else {
          if (o[15] <= 3.0696f) { // m1
            return 0; // normal
          } else {
            return 0; // normal
          }
        }
      } else {
        if (o[18] <= 0.0555f) { // f_std
          if (o[9] <= 14.0829f) { // basik
            return 1; // DUSME
          } else {
            return 1; // DUSME
          }
        } else {
          return 0; // normal
        }
      }
    } else {
      if (o[16] <= 6.3589f) { // m2
        if (o[8] <= 2.7313f) { // carp
          if (o[5] <= 1.4186f) { // iqr
            return 0; // normal
          } else {
            return 0; // normal
          }
        } else {
          if (o[6] <= 0.6422f) { // ort_mut
            return 0; // normal
          } else {
            return 0; // normal
          }
        }
      } else {
        if (o[18] <= 0.0548f) { // f_std
          if (o[10] <= 13.0000f) { // sifir
            return 0; // normal
          } else {
            return 1; // DUSME
          }
        } else {
          if (o[5] <= 0.9365f) { // iqr
            return 0; // normal
          } else {
            return 0; // normal
          }
        }
      }
    }
  } else {
    if (o[9] <= 9.3084f) { // basik
      if (o[15] <= 6.4815f) { // m1
        if (o[16] <= 8.4169f) { // m2
          return 1; // DUSME
        } else {
          return 1; // DUSME
        }
      } else {
        if (o[9] <= 7.4417f) { // basik
          if (o[14] <= 4.1375f) { // p95
            return 0; // normal
          } else {
            return 0; // normal
          }
        } else {
          return 0; // normal
        }
      }
    } else {
      if (o[11] <= 1.0790f) { // rms
        if (o[18] <= 0.0626f) { // f_std
          if (o[1] <= 0.8744f) { // std
            return 0; // normal
          } else {
            return 1; // DUSME
          }
        } else {
          if (o[1] <= 0.9396f) { // std
            return 0; // normal
          } else {
            return 0; // normal
          }
        }
      } else {
        if (o[17] <= 1.6629f) { // m3
          if (o[10] <= 63.0000f) { // sifir
            return 1; // DUSME
          } else {
            return 1; // DUSME
          }
        } else {
          if (o[10] <= 23.0000f) { // sifir
            return 0; // normal
          } else {
            return 1; // DUSME
          }
        }
      }
    }
  }
}

#endif