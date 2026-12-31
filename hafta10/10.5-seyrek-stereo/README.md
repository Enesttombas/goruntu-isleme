# 10.5 — Seyrek ve yoğun stereo eşleştirme

[Kod](soru5_seyrek_stereo.py) · [Fark haritaları](cikti/soru5_seyrek_stereo_cikti.png) · [Ölçümler](cikti/olcumler.csv)

[Tsukuba](https://vision.middlebury.edu/stereo/data/scenes2001/data/tsukuba/) dizisindeki 1. ve 3. resimleri kullandım. Doğru fark haritası 3. resme ait olduğu için sağ resmi referans aldım. Görüntüler hizalı olduğundan her noktanın karşılığını sol resimde aynı satırda, sağa doğru 0–31 piksel arasında aradım.

Yoğun yöntemde 10.3'teki blok eşleştirmeyi kullandım. Seyrek yöntemde önce Canny ile kenarları buldum. Sadece kenar piksellerinde 7×7 pencerelerin mutlak farklarını topladım. Toplamın en küçük olduğu kaymayı seçtim.

| Yöntem | Hatanın ölçüldüğü bölge | Piksel | Ortalama mutlak hata | 1 pikseli aşan hata | Süre |
|---|---|---:|---:|---:|---:|
| Yoğun | Tüm geçerli alan | 87.696 | 1,729 px | %23,79 | 32,37 ms |
| Yoğun | Ortak kenarlar | 9.974 | 1,786 px | %23,21 | 32,37 ms |
| Seyrek | Ortak kenarlar | 9.974 | 1,786 px | %23,21 | 26,85 ms |

İki yöntemin ortak kenarlardaki hatası aynı çıktı. Seyrek yöntem bu denemede 5,52 ms daha kısa sürdü ancak kenarların dışında fark değeri üretmedi. Yüzeyin tamamı gerekiyorsa yoğun yöntem daha uygun.

Referans haritasında sıfırlar değerlendirme dışında kaldı. İki kamera adımı için piksel farkını ham değeri 8'e bölerek aldım. Süreler bir hazırlık çalıştırmasından sonraki beş ölçümün ortanca değeridir. Seyrek yöntemde Canny süreye dahildir. Dosya okuma ve çizim süreye dahil değildir.

![Sağ görüntü, Canny kenarları, yoğun ve seyrek fark haritaları](cikti/soru5_seyrek_stereo_cikti.png)

[Tsukuba arşivini](https://vision.middlebury.edu/stereo/data/scenes2001/data/tsukuba/tsukuba.zip) `hafta10/girdi/` klasörüne açıp depo kökünden çalıştırın.

```powershell
python hafta10/10.5-seyrek-stereo/soru5_seyrek_stereo.py
```
