# 11.4 — SIFT Anahtar Noktaları ve Tanımlayıcıları

[Kod](sift_oznitelik.py) · [Zengin anahtar noktalar PNG](cikti/sift_anahtar_noktalar.png) · [İnceleme panosu](cikti/sift_tanimlayici_inceleme.png) · [Tanımlayıcılar (.npy)](cikti/sift_tanimlayicilar.npy)

## Yöntem

- OpenCV `cv2.SIFT_create()` ile Gauss farkı (DoG) ölçek uzayında yerel tepe ve dip noktaları bulunur. Düşük kontrastlı ve kenar üzerindeki kararsız adaylar elenir. Yerel gradyan histogramı baskın yönü belirler ve `4×4 × 8 = 128` boyutlu `float32` tanımlayıcı hesaplanır (Lowe, 2004).

## `kamera.png` Üzerindeki İnceleme

- Toplam **`791`** anahtar nokta ve **`(791, 128)`** boyutunda `float32` tanımlayıcı matrisi elde edilmiştir (`395,5 KiB`, nokta başına `512` bayt; ortalama L2 normu `512,02`).
- Ölçek çapları `1,80 px` ile `161,23 px` arasında geniş bir aralığa yayılır (medyan `2,65 px`, ortalama `4,82 px`): küçük ölçekli noktalar çimenlik dokusu ve uzak binalarda, büyük ölçekli noktalar ise palto–gökyüzü ve kamera gövdesi gibi geniş kontrast bölgelerinde konumlanır.
- Baskın yönelim açıları `0–360°` aralığına yayılır. Dağılımda `270°` civarında belirgin bir tepe görülür.

![SIFT incelemesi](cikti/sift_tanimlayici_inceleme.png)

## Çalıştırma

```powershell
python hafta11/11.4-sift/sift_oznitelik.py
python hafta11/11.4-sift/sift_oznitelik.py --girdi baska_goruntu.png --nfeatures 500
```
