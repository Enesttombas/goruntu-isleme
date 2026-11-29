# 10.3 — SAD, SSD ve ZNCC

[Kod](soru3_sad_ssd_zncc.py) · [Tsukuba karşılaştırması](cikti/soru3_sad_ssd_zncc_cikti.png)

| Yöntem | Blok maliyeti | Avantaj | Dezavantaj |
|---|---|---|---|
| SAD | `Σ abs(L − R)` | Basit, büyük tekil hatalara SSD'den daha az ağırlık verir. | İki kamera arasındaki parlaklık ve kontrast değişimlerine duyarlıdır. |
| SSD | `Σ (L − R)²` | Büyük uyumsuzlukları daha güçlü cezalandırır. | Aykırı piksel değerleri ve aydınlatma değişiklikleri maliyeti büyütebilir. |
| ZNCC | `1 − corr(L, R)`, ortalamalar çıkarıldıktan sonra | Kırpma olmadığında pozitif doğrusal kontrast ve parlaklık değişimlerine dayanıklıdır. | Daha fazla hesap gerektirir. Varyansı sıfır olan blokta tanımsızdır. |

Üç Python fonksiyonu aynı `(left, right_shifted, block_size)` imzasını kullanır. `blok_eslestirme` bunları `Callable` olarak alır. C++ uygulamasında bu seçim, üç fonksiyonun aynı türde bir fonksiyon pointer’ına atanmasıyla yapılabilir.

[Sentetik deneyde](../test_stereo.py) gerçek kayma 6 px, blok boyutu 5×5 ve arama aralığı 0–15 px. Aynı 5.152 iç piksel ölçüldü. İkinci koşulda sağ görüntüye yuvarlanmış `1,5 × I + 35` dönüşümü uygulandı. Bu deney, yöntemlerin belirli bir parlaklık ve kontrast değişimine verdiği tepkiyi ölçer.

| Yöntem | Aynı parlaklıkta tam 6 px | Değişim sonrası tam 6 px | Değişim sonrası ortalama mutlak hata |
|---|---:|---:|---:|
| SAD | %100 | %19,18 (988 / 5.152) | 3,93 px |
| SSD | %100 | %72,67 (3.744 / 5.152) | 1,57 px |
| ZNCC | %100 | %100 (5.152 / 5.152) | 0,00 px |

[Veri ve çalıştırma adımları](../README.md#çalıştırma)
