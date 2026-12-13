# 12.3 — NumPy ile SSD ve NCC

[Ölçüm betiği](numpy_eslestirme.py) · [NumPy fonksiyonları](../eslestirme.py) · [Piksel farkı ve süre tablosu](cikti/sonuclar.md)

SSD için her pikseldeki farkın karesini alıp topladım. NCC için önce şablondan ve pencereden kendi ortalamalarını çıkardım. Sonra karşılıklı piksellerin çarpımlarını topladım ve sonucu iki dizinin L2 normlarının çarpımına böldüm. Pencere toplamlarını integral görüntüyle, çapraz çarpımları FFT ile hesapladım. Karşılaştırmada SSD için `TM_SQDIFF`, NCC için `TM_CCOEFF_NORMED` kullandım.

İki fikstürde de NumPy ve OpenCV aynı en iyi konumu verdi. Ölçümde SSD'nin en büyük piksel farkı 4 skor birimi, NCC'ninki yaklaşık 0,00005 oldu. Süreler ısınma çalıştırmasından sonraki beş tekrarın medyanı. Bu ölçümde OpenCV daha hızlı çalıştı.

B'de SSD ve NCC aynı yeri seçti. İkisinde de şablonun sol üst köşesi (506, 286) çıktı. Farkı karanlık ceplerde görmek daha kolay. Parçanın şekli aynı kalsa da parlaklık farkı SSD'yi büyütüyor. NCC'de ortalamayı çıkarmak ve normlara bölmek bu etkiyi azaltıyor. Işık tek bir pencerenin içinde çok değişirse NCC de etkileniyor.

![A ve B için NumPy skorları](cikti/numpy_skor_haritalari.png)

```powershell
python hafta12/12.3-numpy-ssd-ncc/numpy_eslestirme.py
```
