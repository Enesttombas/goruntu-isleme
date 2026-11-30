# 11.2 — 3×3 Yerel İkili Örüntü (LBP) Kod Resmi

[Kod](lbp_3x3.py) · [3×3 LBP kod PNG](cikti/lbp_kod_3x3.png) · [İnceleme panosu](cikti/lbp_inceleme.png)

## Yöntem

- **Komşuluk Sıralaması:** Her piksel için kenar kopyalamalı (`edge replication`) `3×3` komşulukta saat yönünde sol-üstten `(-1,-1)` başlayarak `8` komşu `g_p >= g_c` koşuluyla ikili (`0/1`) kodlanır ve `1, 2, 4, 8, 16, 32, 64, 128` bit ağırlıklarıyla toplanarak `0..255` aralığında `uint8` LBP kod resmi elde edilir.
- Sıralamayı koruyan kesin artan bir parlaklık dönüşümü, komşu ve merkez karşılaştırmalarını değiştirmez. Gürültü, nicemleme veya kırpma bu sıralamayı değiştirebilir.

## `kamera.png` Üzerindeki İnceleme

- Tüm `256` kod değerinin tamamı (`256/256`) görüntüde gözlenmiştir. Dairesel `0↔1` bit geçiş sayısı `U ≤ 2` olan **uniform örüntülerin** oranı `%73,58`'dir (Ojala vd., 2002 kuramıyla uyumlu biçimde dokunun büyük çoğunluğu az sayıda uniform kodda yoğunlaşır).
- En sık görülen kod `255` (`49.806` piksel, ~%19,0) ve `0` (`11.682` piksel, ~%4,5) değerleridir. Gökyüzü gibi düzgün bölgelerde çok küçük (`±1` seviyeli) sensör/nicemleme farkları bile eşiği tersine çevirdiğinden ham `3×3` LBP haritası düz alanlarda ince benekli mikro-örgü üretir; palto kenarları, yüz ve tripod bacakları ise belirgin yönlü kod geçişleriyle ayrılır.

![3x3 LBP incelemesi](cikti/lbp_inceleme.png)

## Çalıştırma

```powershell
python hafta11/11.2-lbp/lbp_3x3.py
python hafta11/11.2-lbp/lbp_3x3.py --girdi baska_goruntu.png
```
