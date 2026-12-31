# Hafta 13 · Öznitelik Vektörü Oluşturma

[Kod](oznitelik_vektoru.py) · [Otomatik testler](test_oznitelik_vektoru.py) · [Ölçümler (JSON)](cikti/olcumler.json) · [Vektörler (NPZ)](cikti/vektorler.npz)

![ROI bölgeleri ve yakınlık matrisi](cikti/roi_karsilastirma.png)

## 1. ROI seçimi ve öznitelik çıkarımı

Örnek görüntü olarak depodaki gerçek renkli fotoğraf (`hafta5/girdi/astronot.png`, 512×512) kullanıldı. Varsayılan olarak dört anlamlı ROI kırpılır. Kullanıcı `--roi ad:x,y,w,h` (veya `--roi x,y,w,h`) ile kendi bölgelerini verebilir.

| ROI | Kutu `(x, y, w, h)` | Bölge |
|---|---|---|
| `yuz` | `(176, 48, 118, 132)` | Astronot yüzü |
| `kiyafet_ust` | `(36, 266, 86, 104)` | Turuncu kıyafet (üst kol) |
| `kiyafet_alt` | `(36, 400, 86, 96)` | Turuncu kıyafet (alt kol) |
| `mekik` | `(358, 36, 106, 214)` | Arka plandaki uzay mekiği |

Her kırpılmış ROI karşılaştırılabilir boyut için `128×128` ölçeğine getirilir ve önceki haftaların yardımcıları yeniden kullanılarak 4 öznitelik bloğu çıkarılır.

1. **Renk histogramı (96 boyut)** `hafta5/5.1` içindeki `kendi_calchist` ile B, G, R kanalları 32'şer sepete indirgenir.
2. **LBP histogramı (256 boyut)** `hafta11/11.2` içindeki `lbp_3x3_hesapla` çıktısından 256 sepetli doku histogramı alınır.
3. **HoG (1764 boyut)** `hafta11/11.3` içindeki `hog_hesapla(gri, hucre_boyutu=16)` ile şekil/kenar yönelim vektörü üretilir.
4. **Ek öznitelik — Baskın parlaklık sepeti (8 boyut)** `hafta11/11.1` içindeki `baskin_parlaklik_sepeti(gri, n=5)` ile 5×5 komşuluktaki 8 baskın parlaklık sepetinin histogramı çıkarılır.

Birleşik öznitelik vektörü toplam **2124** boyutlu `float32` dizidir.

## 2. Normalizasyon

Farklı boyut ve ölçeklerdeki blokların birbirini bastırmaması için her blok önce kendi yazdığımız `l2_normalize` ile ayrı ayrı birim L2 norma (`1.0`) indirgenir, ardından uç uca eklenip birleşik vektör tekrar L2 normalize edilir. Böylece 4 öznitelik bloğu birleşik vektöre eşit ağırlıkla katılır.

## 3. Yakınlık ölçütü ve sonuç yorumu

Normalize vektörler arasındaki yakınlık hazır uzaklık kütüphanesi kullanılmadan saf NumPy ile yazılan **Öklid uzaklığı** (`oklid_uzakligi`) ve **kosinüs benzerliği** (`kosinus_benzerligi`) ile ölçüldü. Öklid uzaklığı sıfıra, kosinüs benzerliği bire yaklaştıkça bölgelerin öznitelikleri birbirine daha çok benzer.

| ROI 1 | ROI 2 | Öklid (`d`) | Kosinüs (`cos`) |
|---|---|---:|---:|
| `kiyafet_ust` | `kiyafet_alt` | **0.6078** | **0.8153** |
| `yuz` | `mekik` | 0.6411 | 0.7945 |
| `yuz` | `kiyafet_ust` | 0.7942 | 0.6846 |
| `yuz` | `kiyafet_alt` | 0.8194 | 0.6643 |
| `kiyafet_ust` | `mekik` | 0.9466 | 0.5520 |
| `kiyafet_alt` | `mekik` | **1.0338** | **0.4656** |

**Sonuçlar**

- Kıyafetin üst ve alt bölgeleri birbirine en yakın çifttir. İkisinde de turuncu kumaş baskındır. Renk ve parlaklık uzaklıkları sırasıyla 0,411 ve 0,322 çıktı.
- Kıyafetin alt bölgesi ile mekik en uzak çifttir. Renk farkına ek olarak mekiğin düz kenarları kumaşın kıvrımlarından ayrılıyor.
- Yüz ile mekikte parlaklık uzaklığı 0,335 iken HoG uzaklığı 0,936 oldu. Benzer parlaklığa sahip bölgelerde kenar yönleri şekil farkını ortaya çıkarabiliyor.

## Çalıştırma ve test

Örnek çıktıları Python 3.13, NumPy 2.4.6, OpenCV 4.14.0 ve Matplotlib 3.11.2 ile ürettim. OpenCV sürümü değiştiğinde yeniden boyutlandırma nedeniyle sayısal sonuçlarda küçük farklar oluşabilir. Aşağıdaki komutları depo veya ZIP kökünde çalıştırın.

```bash
# Varsayılan 4 ROI ile çalıştırma
python oznitelik-vektoru/oznitelik_vektoru.py

# Kullanıcı tanımlı ROI'ler ile çalıştırma
python oznitelik-vektoru/oznitelik_vektoru.py \
  --roi yuz:176,48,118,132 \
  --roi mekik:358,36,106,214 --cikti ornek-cikti

# Otomatik testler
python -m unittest discover -s oznitelik-vektoru -p 'test_*.py' -v
```
