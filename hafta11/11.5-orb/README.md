# 11.5 — ORB Anahtar Noktaları ve Tanımlayıcıları

[Kod](orb_oznitelik.py) · [Anahtar noktalar PNG](cikti/orb_anahtar_noktalar.png) · [İnceleme panosu](cikti/orb_tanimlayici_inceleme.png) · [Tanımlayıcılar (.npy)](cikti/orb_tanimlayicilar.npy)

## Yöntem

- OpenCV `cv2.ORB_create(nfeatures=500, scaleFactor=1.2, nlevels=8)` ile 8 katmanlı ölçek piramidinde yönelimli FAST (`oFAST`) noktaları Harris köşe skoruna göre sıralanır ve döndürülmüş ikili testlerle (`rBRIEF`) her nokta için **`256`-bit (`32 × uint8`)** tanımlayıcı üretilir (Rublee vd., 2011).
- Görüntünün tamamını kapatmamak için çıktı görselinde tüm `500` nokta konumu yeşil işaretçiyle, en yüksek tepkili `80` noktanın ölçek ve yönelim çemberleri ise altın-turuncu çizimle gösterilmiştir.

## `kamera.png` Üzerindeki İnceleme

- Hedef üst sınır olan **`500`** anahtar nokta ve **`(500, 32)`** `uint8` tanımlayıcı matrisi üretilmiştir (`15,62 KiB`, nokta başına `32` bayt = `256` bit; SIFT'in nokta başı `512` baytlık ayak izinin `1/16`'sı).
- Tanımlayıcı matrisindeki bitlerin **%53,13**'ü `1` değerindedir. Eşleştirmede Hamming uzaklığı iki tanımlayıcı arasında farklı olan bitleri sayar.
- SIFT'e kıyasla noktalar çimenlikte dağınık durmak yerine yüksek köşe tepkisi veren kameraman yakası, kulak, kamera gövdesi ve tripod eklemleri çevresinde kümelenir ve `0..7` arasındaki tüm piramit katmanlarına azalan biçimde yayılır.

![ORB incelemesi](cikti/orb_tanimlayici_inceleme.png)

## Çalıştırma

```powershell
python hafta11/11.5-orb/orb_oznitelik.py
python hafta11/11.5-orb/orb_oznitelik.py --girdi baska_goruntu.png --nfeatures 1000
```
