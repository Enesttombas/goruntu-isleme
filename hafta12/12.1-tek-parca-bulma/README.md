# 12.1 — Fikstürde Tek Parça Bulma

[Kod](tek_parca.py) · [Konum ve skor tablosu](cikti/sonuclar.md) · [İşaretli görüntüler](cikti/)

`fikstur_A.png` üzerinde `sablon_parca.png` altı yöntemle arandı. `minMaxLoc` sonucunda SQDIFF için minimum, diğerleri için maksimum kullanıldı. Kırmızı işaret, şablonun sol üst köşesini gösteriyor.

![Altı skor haritası](cikti/skor_haritalari.png)

Altı yöntem de doğru yönlü bir parçayı buldu. SQDIFF, SQDIFF_NORMED ve CCOEFF_NORMED (100, 430) merkezinde birleşti. CCORR (430, 210), CCORR_NORMED (100, 320), CCOEFF ise (210, 210) merkezini seçti. A'da aynı parçadan birden fazla var ve ışık düzenli. Cepler arasındaki küçük parlaklık ve gürültü farkları birinci sırayı değiştiriyor. Ham CCORR parlak pencereye daha yüksek skor verebilir. Burada seçtiği pencere de dolu ve doğru yönlü.

```powershell
python hafta12/12.1-tek-parca-bulma/tek_parca.py
```
