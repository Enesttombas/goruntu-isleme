# 12.3 — NumPy ile SSD ve NCC

[Ölçüm betiği](numpy_eslestirme.py) · [NumPy fonksiyonları](../eslestirme.py) · [Piksel farkı ve süre tablosu](cikti/sonuclar.md)

SSD'de şablon ile pencere arasındaki farkların kareleri toplanıyor. NCC'de iki tarafın ortalaması çıkarılıyor ve çarpım toplamı iki tarafın enerjisine bölünüyor. Her pencerenin toplamı integral diziyle, çapraz çarpımlar FFT ile hesaplandı. OpenCV karşılığı sırasıyla `TM_SQDIFF` ve `TM_CCOEFF_NORMED`.

İki fikstürde de NumPy ve OpenCV aynı en iyi konumu verdi. Ölçümde SSD'nin en büyük piksel farkı 4 skor birimi, NCC'ninki yaklaşık 0,00005 oldu. Süreler ısınma çalıştırmasından sonraki beş tekrarın medyanı. Bu ölçümde OpenCV daha hızlı çalıştı.

B'de her iki yöntem de (506, 286) sol üst konumunu seçti. Pencerenin ortalamasını ve ölçeğini çıkaran NCC, karanlık taraftaki parçaları karşılaştırmada daha dayanıklı. SSD, şekil aynı kalsa bile ışık farkını piksel hatası olarak topluyor. NCC'nin bu avantajı pencere içindeki ışık değişimi büyüdüğünde azalır.

![A ve B için NumPy skorları](cikti/numpy_skor_haritalari.png)

```powershell
python hafta12/12.3-numpy-ssd-ncc/numpy_eslestirme.py
```
