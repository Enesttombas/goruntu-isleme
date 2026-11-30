# 11.1 — n×n Komşulukta 8 Eşit Parlaklık Sepeti Baskın Haritası

[Kod](parlaklik_sepeti.py) · [ID×32 PNG çıktı](cikti/parlaklik_sepeti_n5.png) · [İnceleme panosu](cikti/parlaklik_sepeti_inceleme.png)

## Yöntem ve Kurallar

- **8 Eşit Sepet:** 8-bit gri ton `[0, 255]` aralığı `32` genişlikli 8 eşit sepete bölünür (`sepet_id = piksel // 32`, `0..7`).
- **Komşuluk ve Kenar:** Tek pozitif pencere boyutu `n` (varsayılan `5`) için kenar pikseller kopyalanarak (`edge replication`) her pikselin `n×n` komşuluğundaki sepet sayımları hesaplanır.
- **Eşitlik Kuralı:** Birden fazla sepet aynı en yüksek sayıma ulaşırsa **en küçük sepet ID'si** seçilir (`np.argmax` ilk tepe indeksi döndürür).
- **Çıktı Ölçekleme:** Baskın sepet kimliği `ID × 32` ile `[0, 32, 64, 96, 128, 160, 192, 224]` aralığına eşlenip `uint8` PNG olarak kaydedilir.
- **Bağımsız Referans Doğrulama:** Hızlı integral-görüntü (`cumsum`) uygulaması, doğrudan iç içe döngüyle yazılmış `referans_baskin_parlaklik` fonksiyonuyla hem sentetik eşitlik/sınır testinde (`n=1, 3, 5`) hem de girdi görüntüsünün `48×48` yaması üzerinde birebir sınanır.

## `kamera.png` Üzerindeki İnceleme (`n=5`)

- Çıktı piksel değerleri yalnızca beklenen `{0, 32, 64, 96, 128, 160, 192, 224}` kümesindedir; ortalama mutlak nicemleme farkı (MAE) `18,67` gri seviyedir.
- `5×5` pencere çimenlik ve gökyüzündeki küçük ton bölgelerini birleştirir. Görüntünün tamamında `ID 4` payı %21,87'den %27,34'e yükselirken `ID 5` payı %12,38'den %8,26'ya düşer. Koyu palto ve açık gökyüzü farklı seviyelerde kalır.
- İnce şeritler (örneğin tripod ayakları ve ufuktaki ince anten/bina kenarları), `5×5` pencerenin çoğunluk baskısı nedeniyle yer yer daralır veya komşu baskın sepete yutulur; eşitlik durumunda en küçük ID kuralı ise sınır geçişlerini hafifçe daha koyu sepet yönüne kaydırır.

![5x5 baskın parlaklık sepeti incelemesi](cikti/parlaklik_sepeti_inceleme.png)

## Çalıştırma

```powershell
python hafta11/11.1-parlaklik-sepeti/parlaklik_sepeti.py
python hafta11/11.1-parlaklik-sepeti/parlaklik_sepeti.py --girdi baska_goruntu.png -n 7
```
