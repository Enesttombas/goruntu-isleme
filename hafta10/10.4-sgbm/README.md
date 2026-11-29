# 10.4 — Sıfırdan SGBC / SGBM

[Kod](soru4_sgbm_sifirdan.py) · [Smoothness karşılaştırması](cikti/soru4_sgbm_smoothness_cikti.png)

Ödevdeki SGBC için blok SAD kullanan yarı küresel eşleştirme uygulandı. Önce her `(y, x, d)` için ortalama SAD maliyeti hesaplanır. Ardından maliyet, varsayılan olarak sekiz yönde dinamik programlamayla biriktirilir. Son olarak yönlerin toplam maliyetini en aza indiren `d` seçilir. [Hirschmüller'in SGM makalesi](https://elib.dlr.de/55367/)

- `P1`, komşu pikseller arasındaki **1 px** kayma değişimini cezalandırır. Küçük bir `P1` eğimli yüzeylerdeki kademeli değişimlere izin verir.
- `P2`, **1 px'ten büyük** sıçramaları cezalandırır. `P2 ≥ P1` koşulu uygulanır. İkisi sıfır olunca her blok kaymasını bağımsız seçer.
- Daha büyük cezalar komşu tahminleri daha tutarlı yapar, ancak gerçek derinlik sınırlarının silinmesine de yol açabilir.

Tsukuba çiftinde ortak iç bölgede (`[10:-10, 40:-10]`), yatay ve dikey komşular arasında **1 px’i aşan sıçrama oranı** `(0, 0)` için %14,30, `(10, 120)` için %2,27 ve `(50, 480)` için %2,18 oldu. En yüksek cezalı haritada lambanın ince uzantısı kısmen kayboluyor. Bu oran yumuşaklığı ölçer. Piksel doğruluğunun ölçümü için referans disparity gerekir.

[Veri ve çalıştırma adımları](../README.md#çalıştırma)
