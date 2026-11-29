# 10.2 — Kendi blok eşleştirme fonksiyonumuz

[Kod](stereo_eslestirme_odev.py) · [OpenCV StereoBM ile karşılaştırma](cikti/stereo_odev_cikti.png)

`soru2_kendi_blok_eslestirme`, her aday `d` için sol görüntüdeki blokla sağdaki `x − d` merkezli bloğu karşılaştırır. İntegral görüntü, bir bloktaki farkları dört tablo erişimiyle toplar. Her piksel için maliyeti en küçük yapan kayma seçilir. Tam pencere iki görüntüye de sığmalıdır. Fonksiyon NumPy ile çalışır ve OpenCV StereoBM yalnızca karşılaştırma çıktısında çağrılır.

[Veri ve çalıştırma adımları](../README.md#çalıştırma)
