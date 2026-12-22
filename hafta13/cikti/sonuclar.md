# Caltech-101 test sonuçları

Birleşik vektörde en yüksek sonuç **SVM Doğrusal ve SVM RBF** ile **139/147** (%94.56).

## Özniteliklere göre doğruluk (%)

| Model | Renk | LBP | HoG | Hepsi |
|---|---:|---:|---:|---:|
| Kendi k-NN (k=1) | 48.30 | 66.67 | 91.84 | 79.59 |
| OpenCV k-NN (k=1) | 48.30 | 66.67 | 91.84 | 79.59 |
| Kendi k-NN (k=3) | 52.38 | 65.31 | 89.80 | 78.91 |
| OpenCV k-NN (k=3) | 52.38 | 65.31 | 89.80 | 78.91 |
| Kendi k-NN (k=5) | 48.30 | 65.31 | 91.84 | 78.91 |
| OpenCV k-NN (k=5) | 48.30 | 65.31 | 91.84 | 78.91 |
| SVM Doğrusal | 42.86 | 81.63 | 95.24 | 94.56 |
| SVM RBF | 55.10 | 84.35 | 95.92 | 94.56 |
| RTrees | 61.22 | 74.15 | 92.52 | 93.20 |

## Karışıklık matrisleri

Satırlar gerçek sınıfı, sütunlar tahmini gösterir. Her matriste üç öznitelik birlikte kullanıldı.

### Kendi k-NN (k=1) · 117/147

| Gerçek / Tahmin | airplanes | Motorbikes | watch | bonsai | butterfly |
|---|---:|---:|---:|---:|---:|
| airplanes | 26 | 1 | 0 | 2 | 1 |
| Motorbikes | 0 | 29 | 0 | 1 | 0 |
| watch | 0 | 1 | 18 | 5 | 6 |
| bonsai | 1 | 0 | 2 | 26 | 1 |
| butterfly | 1 | 0 | 4 | 4 | 18 |

### OpenCV k-NN (k=1) · 117/147

| Gerçek / Tahmin | airplanes | Motorbikes | watch | bonsai | butterfly |
|---|---:|---:|---:|---:|---:|
| airplanes | 26 | 1 | 0 | 2 | 1 |
| Motorbikes | 0 | 29 | 0 | 1 | 0 |
| watch | 0 | 1 | 18 | 5 | 6 |
| bonsai | 1 | 0 | 2 | 26 | 1 |
| butterfly | 1 | 0 | 4 | 4 | 18 |

### Kendi k-NN (k=3) · 116/147

| Gerçek / Tahmin | airplanes | Motorbikes | watch | bonsai | butterfly |
|---|---:|---:|---:|---:|---:|
| airplanes | 27 | 1 | 1 | 1 | 0 |
| Motorbikes | 1 | 29 | 0 | 0 | 0 |
| watch | 1 | 1 | 21 | 4 | 3 |
| bonsai | 1 | 0 | 3 | 26 | 0 |
| butterfly | 2 | 1 | 4 | 7 | 13 |

### OpenCV k-NN (k=3) · 116/147

| Gerçek / Tahmin | airplanes | Motorbikes | watch | bonsai | butterfly |
|---|---:|---:|---:|---:|---:|
| airplanes | 27 | 1 | 1 | 1 | 0 |
| Motorbikes | 1 | 29 | 0 | 0 | 0 |
| watch | 1 | 1 | 21 | 4 | 3 |
| bonsai | 1 | 0 | 3 | 26 | 0 |
| butterfly | 2 | 1 | 4 | 7 | 13 |

### Kendi k-NN (k=5) · 116/147

| Gerçek / Tahmin | airplanes | Motorbikes | watch | bonsai | butterfly |
|---|---:|---:|---:|---:|---:|
| airplanes | 26 | 3 | 0 | 1 | 0 |
| Motorbikes | 0 | 30 | 0 | 0 | 0 |
| watch | 0 | 1 | 22 | 6 | 1 |
| bonsai | 0 | 1 | 2 | 27 | 0 |
| butterfly | 1 | 1 | 6 | 8 | 11 |

### OpenCV k-NN (k=5) · 116/147

| Gerçek / Tahmin | airplanes | Motorbikes | watch | bonsai | butterfly |
|---|---:|---:|---:|---:|---:|
| airplanes | 26 | 3 | 0 | 1 | 0 |
| Motorbikes | 0 | 30 | 0 | 0 | 0 |
| watch | 0 | 1 | 22 | 6 | 1 |
| bonsai | 0 | 1 | 2 | 27 | 0 |
| butterfly | 1 | 1 | 6 | 8 | 11 |

### SVM Doğrusal · 139/147

| Gerçek / Tahmin | airplanes | Motorbikes | watch | bonsai | butterfly |
|---|---:|---:|---:|---:|---:|
| airplanes | 30 | 0 | 0 | 0 | 0 |
| Motorbikes | 1 | 29 | 0 | 0 | 0 |
| watch | 0 | 0 | 27 | 0 | 3 |
| bonsai | 0 | 0 | 0 | 29 | 1 |
| butterfly | 0 | 0 | 1 | 2 | 24 |

### SVM RBF · 139/147

| Gerçek / Tahmin | airplanes | Motorbikes | watch | bonsai | butterfly |
|---|---:|---:|---:|---:|---:|
| airplanes | 30 | 0 | 0 | 0 | 0 |
| Motorbikes | 0 | 30 | 0 | 0 | 0 |
| watch | 0 | 0 | 27 | 0 | 3 |
| bonsai | 0 | 0 | 0 | 29 | 1 |
| butterfly | 0 | 0 | 2 | 2 | 23 |

### RTrees · 137/147

| Gerçek / Tahmin | airplanes | Motorbikes | watch | bonsai | butterfly |
|---|---:|---:|---:|---:|---:|
| airplanes | 30 | 0 | 0 | 0 | 0 |
| Motorbikes | 1 | 29 | 0 | 0 | 0 |
| watch | 0 | 1 | 24 | 0 | 5 |
| bonsai | 0 | 0 | 0 | 28 | 2 |
| butterfly | 0 | 1 | 0 | 0 | 26 |

## Yanlış sınıflandırılan örnekler · SVM Doğrusal

[Beş hata için olası nedenler](../README.md#hata-analizi)

| Görüntü | Gerçek | Tahmin | Dosya |
|---|---|---|---|
| ![Örnek 1](hata_1.jpg) | Motorbikes | airplanes | image_0267.jpg |
| ![Örnek 2](hata_2.jpg) | watch | butterfly | image_0103.jpg |
| ![Örnek 3](hata_3.jpg) | watch | butterfly | image_0215.jpg |
| ![Örnek 4](hata_4.jpg) | watch | butterfly | image_0236.jpg |
| ![Örnek 5](hata_5.jpg) | butterfly | watch | image_0020.jpg |
