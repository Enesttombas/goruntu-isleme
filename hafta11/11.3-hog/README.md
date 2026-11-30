# 11.3 — HOG Öznitelik Vektörü ve Yön Görselleştirmesi

[Kod](hog_vektor_yon.py) · [HOG yön haritası PNG](cikti/hog_yon_haritasi.png) · [İnceleme panosu](cikti/hog_inceleme.png) · [Vektör (.npy)](cikti/hog_vektor.npy)

## Yöntem

- Dalal ve Triggs’in (2005) HOG yaklaşımını temel alan uygulama, gradyanı `[-1, 0, 1]` merkez farkıyla hesaplar. Hücre boyutunun katı olmayan görüntülere sağ ve alt kenarı kopyalayarak dolgu ekler.
- İşaretsiz `[0°, 180°)` yön aralığı `9` sepete bölünür. Her pikselin gradyan büyüklüğü, kendi `8×8` hücresinde en yakın iki yön sepetine doğrusal ağırlıkla dağıtılır.
- Örtüşen `2×2` hücre blokları (`63×63 = 3.969` blok, her blok `36` boyutlu) üzerinde `L2-Hys` (`clip=0,2`) normalizasyonu uygulanarak toplam **`142.884`** boyutlu `float32` HOG vektörü elde edilir.

## `kamera.png` Üzerindeki İnceleme

- Vektör istatistikleri: boyut `142.884` (`float32`, ~558,1 KiB), değer aralığı `[0,0000, 0,7007]`, ortalama `0,1393`, toplam L2 normu `63,00` (`√3969 = 63` kuramsal değeriyle birebir örtüşür).
- En baskın gradyan açı aralığı `%14,0` pay ile `0–20°` (dikey kenarlar: tripod ayakları, kule, palto sırtı) ve `%13,1` ile `160–180°`, ardından `%12,5` ile `80–100°` (yatay ufuk ve bina hatları) şeklindedir.
- Yön görselleştirmesinde (`hog_yon_haritasi.png`) hücre içi çizgi yıldızları kenar doğrultusuna hizalanmıştır; düz gökyüzü sıfıra yakın yanıt verirken kameraman silüeti, vizör, tripod ayakları ve arka plandaki kule/kubbe keskin geometrik çizgilerle ortaya çıkar.

![HOG incelemesi](cikti/hog_inceleme.png)

## Çalıştırma

```powershell
python hafta11/11.3-hog/hog_vektor_yon.py
python hafta11/11.3-hog/hog_vektor_yon.py --girdi baska_goruntu.png --hucre 8
```
