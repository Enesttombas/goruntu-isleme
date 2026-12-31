# Hafta 14 · Caltech-101 ile nesne sınıflandırma

Sanal Kampüs’te bu ödev 14. haftada yer alıyor. Önceki bağlantıların çalışması için klasör adı `hafta13` olarak korundu.

[Deney kodu](siniflandirma.py) · [Eğitim ve test listesi](cikti/bolunme.csv) · [Sonuçlar ve hata görselleri](cikti/sonuclar.md)

## 1. Veri ayrımı

[Caltech-101](https://data.caltech.edu/records/mzrjq-6wc02) içinden 42 tohumuyla her sınıfta dosyaları karıştırıp en fazla 100 görüntü seçtim. airplanes, Motorbikes, watch ve bonsai sınıflarının her birinde 70 eğitim ve 30 test görüntüsü var. butterfly sınıfındaki 91 örneğin 64'ü eğitim, 27'si test için ayrıldı. Böylece 344 eğitim ve 147 test görüntüsü elde ettim.

## 2. Öznitelikler

Görüntünün tamamını 128×128 boyutuna getirdim. 5. haftanın kanal histogramlarını kanal başına 32 sepete indirdim. 11. haftanın 3×3 LBP kodlarından 256 elemanlı histogram, HoG hesabından 16×16 piksellik hücrelerle 1764 değer elde ettim. Üç bloğu ayrı ayrı L2 ile normalize edip birleştirdim. Her satırda 2116 değer var. Matrisler float32 (CV_32F), sınıf etiketleri int32 (CV_32S). OpenCV k-NN çağrısı için etiketlerin float32 kopyasını kullandım.

## 3. En yakın komşu

Her satır için [13. haftada kullanılan Öklid uzaklığının](../oznitelik-vektoru/) karesini (SSD) hesapladım. Karekök sıralamayı değiştirmediği için komşuları doğrudan SSD ile sıraladım. En küçük kare farkları toplamına sahip k komşu oy verdi. Eşitlikte küçük sınıf numarasını seçtim. k = 1, 3 ve 5 için kendi yöntemim ve OpenCV aynı doğrulukları verdi.

## 4. Eğitim ve test

Dört öznitelik seçeneğinin her biri için modelleri ayrı eğittim. SVM parametrelerini yalnız eğitim verisinde beş katlı trainAuto ile seçtim. Birleşik vektörde doğrusal SVM için C = 1, RBF için C = 100 ve γ = 0,01 çıktı. RTrees için 150 ağaç kullandım. OpenCV modellerini modeller/ altında kaydedip test için yeniden yükledim.

## 5. Sonuçlar

Birleşik vektörde iki SVM de 139/147 doğru tahminle %94,56'ya ulaştı. Yalnız HoG ile RBF SVM 141/147 (%95,92) elde etti. Bu ayrımda renk ve doku eklemek iki tahmin kaybettirdi. Tüm seçenekler testten önce eğitildi.

### Hata analizi

[Doğrusal SVM'nin beş hatası](cikti/sonuclar.md) için olası nedenler görsel sırasıyla aşağıda.

1. Motosikletin uzun yatay gövdesi ve arkadaki eşyalar tekerleklerin belirginliğini azaltmış, uçak gövdesine benzer bir kenar dağılımı oluşturmuş olabilir.
2. Altın saatin iki yana açılan simetrik metal kayışı ve ortadaki parlak kadran kelebek siluetine benziyor.
3. Siyah kayışın beyaz zemin üzerinde iki yana kıvrılması, kadranın ince çizgilerinden daha baskın görünüyor.
4. Kadrajın sağındaki kare saat kasası ve soldaki yoğun kayış dokusu tipik merkezî yuvarlak saat örüntüsünü bozuyor.
5. Kelebeği çevreleyen oval sınır saat kadranını andırıyor. Koyu kenarlar kanat uçlarını arka planla birleştiriyor.

## Çalıştırma

Bu klasörde Python 3.13 ile çalıştırın. Veri arşivi ve üretilen modeller Git dışında tutulur.

```bash
python -m pip install opencv-python==4.14.0.94 numpy==2.5.5 matplotlib==3.11.2
mkdir -p girdi
curl -fL 'https://data.caltech.edu/records/mzrjq-6wc02/files/caltech-101.zip?download=1' -o girdi/caltech.zip
unzip -p girdi/caltech.zip caltech-101/101_ObjectCategories.tar.gz | tar -xzf - -C girdi
python siniflandirma.py
python -m unittest -v test_hafta13
```
