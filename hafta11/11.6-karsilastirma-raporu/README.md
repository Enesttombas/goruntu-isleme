# 11.6 — Yerel ve Küresel Öznitelik Yöntemleri: Türkçe Kaynaklı Karşılaştırma Raporu

[Rapor Üretici Kodu](rapor_uret.py) · [5 Sayfalık PDF Raporu (11.1–11.6)](cikti/hafta11_raporu.pdf) · [Ölçüm Grafiği](cikti/yontem_olcumleri.png)

> **Deney Ortamı ve Ölçüm Protokolü:** Python `3.13.17`, OpenCV `5.1.0`, NumPy `2.5.5` · Girdi: `hafta4/girdi/kamera.png (512x512, uint8)` (Renk Histogramı için `hafta9/girdi/renkli.bmp (512×512×3)`) · `cv2.setNumThreads(1), 3 isinma + 20 tekrar medyani`. (Not: Tek başına `BRIEF` tanımlayıcısı `opencv-contrib-python` / `xfeatures2d` gerektirdiğinden kurulu standart `opencv-python` paketinde yer almaz; ikili test tanımlayıcısı ölçümü ORB içindeki `rBRIEF` üzerinden gözlenmiştir.)

---

## 1. Hafta 11 Deneysel Bulgular Özeti (11.1–11.5 ve Ek Ölçümler)

| Yöntem / Soru | Rol | Çıktı / Şekil | Ölçülen Süre (ms) | Bellek Ayak İzi | Öne Çıkan Sayısal Bulgu |
|---|---|---|---:|---:|---|
| [11.1 — 5×5 Parlaklık Sepeti](../11.1-parlaklik-sepeti/) | Bölgesel nicemleme / mod filtresi | `512×512 uint8` (`0..224`) | 34.93 | 256.0 KiB | `MAE = 18.67`, küçük ID eşitlik kuralı, referans test geçti |
| [11.2 — 3×3 LBP](../11.2-lbp/) | Mikro doku kodlayıcı | `512×512 uint8` (`0..255`) | 1.54 | 256.0 KiB | `256/256` kod, uniform (`U≤2`) oranı `%73.58` |
| [11.3 — HOG](../11.3-hog/) | Yoğun gradyan yön vektörü | `142,884` `float32` | 20.71 | 558.1 KiB | `64×64` hücre, `63×63` blok (`L2-Hys`), `L2 norm = 63.00` |
| [11.4 — SIFT](../11.4-sift/) | Ölçek/dönme değişmez nokta + tanımlayıcı | `(791, 128)` `float32` | 38.86 | 395.5 KiB | Ölçek `[1.80, 161.23] px` (`512` B/nokta) |
| [11.5 — ORB](../11.5-orb/) | Hızlı yönelimli nokta + ikili tanımlayıcı | `(500, 32)` `uint8` | 3.53 | 15.62 KiB | `256` bit/nokta (`32` B), `1`-bit yoğunluğu `%53.13` |
| FAST (OpenCV ek ölçüm) | Köşe tespitçi | `6155` anahtar nokta | 0.61 | — | Tanımlayıcı üretmez; tüm yöntemler içinde en hızlı tespit |
| Renk Histogramı (ek ölçüm) | Küresel renk dağılımı | `8×8×8 = 512` `float32` | 0.32 | 2.00 KiB | `512` sepetin `179` tanesi dolu; konumsal bilgi yok |

![Deneysel ölçüm grafiği](cikti/yontem_olcumleri.png)

---

## 2. Yedi Yöntemin Karşılaştırmalı Matrisi

| Yöntem | Kategori / Rol | Çıktı Türü & Tipik Boyut | Uzaklık / Eşleştirme | Ölçek Değişmezliği | Dönme Değişmezliği | Aydınlatma Dayanımı | Donanım / Hız Sınıfı |
|---|---|---|---|---|---|---|---|
| **FAST** [1] | Yalnızca **tespitçi** (köşe) | `(x, y, tepki)` koordinatları | Doğrudan eşleştirme yok (tanımlayıcı gerekir) | Yok (piramit gerekir) | Yok (yön bileşeni yok) | Orta (sabit `±t` eşik farkına duyarlı) | Çok yüksek (karar ağacı, milisaniye altı) |
| **BRIEF** [2] | Yalnızca **ikili tanımlayıcı** | `128 / 256 / 512` bit ikili dizi | **Hamming** (`XOR + POPCNT`) | Yok | Yok (`~10–15°` sonrası düşer) | İyi (sıralı ikili yoğunluk karşılaştırması) | Çok yüksek (yalnız piksel çifti karşılaştırması) |
| **ORB** [3] | **Tespitçi + İkili tanımlayıcı** | `256`-bit (`32 bayt`) ikili vektör | **Hamming** (`XOR + POPCNT`) | Kısmi / Ayrık (görüntü piramidi) | **Var** (`oFAST` ağırlık merkezi + `rBRIEF`) | İyi (ikili testler + piramit) | Yüksek (gerçek zamanlı mobil / SLAM) |
| **HOG** [4] | **Yoğun şekil tanımlayıcı** | Pencere/ızgara başı yüksek boyutlu `float` vektör | Öklid / Kosinüs / Doğrusal SVM | Yok (kaydırmalı piramit gerekir) | Yok (yönler mutlak ızgaraya bağlı) | Yüksek (`L2-Hys` yerel blok normalizasyonu) | Orta (yoğun ızgara hesabı) |
| **SIFT** [5] | **Tespitçi + Kayan noktalı tanımlayıcı** | `128 × float32` (`512 bayt` / nokta) | **Öklid ($L_2$)** + oran testi | **Yüksek** (sürekli DoG ölçek uzayı) | **Var** (baskın gradyan yönelimi) | Yüksek (birim normalize + `0,2` kırpma) | Düşük–Orta (DoG + kayan nokta eşleştirme) |
| **LBP** [6] | **Mikro doku tanımlayıcı** | Piksel kod haritası + histogram (`59` / `256` sepet) | $\chi^2$ / Histogram kesişimi | Yok (çoklu $(P,R)$ gerekir) | $LBP_{P,R}^{riu2}$ ile **var**; ham 3×3'te yok | **Çok yüksek** (monoton gri dönüşüm değişmez) | Çok yüksek (yalnız komşu karşılaştırması) |
| **Renk Histogramı** [7] | **Küresel renk tanımlayıcı** | `N`-sepet dağılım vektörü (ör. `512`) | **Histogram kesişimi** / Bhattacharyya | **Yüksek** (normalize edilince) | **Tam** (2B düzlem dönmesine duyarsız) | Düşük–Orta (renk sabitliği yoksa ışık rengine duyarlı) | Çok yüksek (tek taramalı sayım) |

---

## 3. Her Yöntemin Ayrıntılı Avantaj ve Dezavantaj Analizi

### 3.1 FAST (*Features from Accelerated Segment Test*) [1]
- **Temel Fikir:** Aday piksel çevresindeki 16 piksellik Bresenham çemberinde ardışık $N$ pikselin merkezden `+t` kadar daha parlak veya `-t` kadar daha koyu olup olmadığını makine öğrenmesi (karar ağacı) ile en az piksel okuyarak test eder; ardından köşe tepkisiyle yerel maksimum olmayanları bastırır.
- **Avantajları:**
  - Çok düşük hesaplama maliyeti (`kamera.png`'de `0.61 ms`); yüksek kare hızlı video, SLAM ve gömülü sistemlerde gerçek zamanlı çalışır.
  - FAST-ER karar ağacı iyileştirmesi, farklı 3B bakış açılarında tekrarlanabilirliği artırırken hızı korur.
- **Dezavantajları:**
  - Tanımlayıcı üretmez; tek başına görüntü eşleştirme yapamaz (BRIEF, FREAK veya rBRIEF gibi bir tanımlayıcıya ihtiyaç duyar).
  - Yerleşik ölçek ve dönme değişmezliği yoktur; yoğun kenar çizgileri boyunca da çok sayıda nokta (`6155` adet) üretebilir ve mutlak eşik `t` aydınlatma/gürültü değişiminde yeniden ayarlanmalıdır.

### 3.2 BRIEF (*Binary Robust Independent Elementary Features*) [2]
- **Temel Fikir:** Anahtar nokta çevresindeki Gauss ile yumuşatılmış yama içinde seçilen $(p_i, q_i)$ piksel çiftlerinin parlaklıklarını karşılaştırarak `1` veya `0` bitlerinden oluşan kompakt bir ikili dize (128, 256 veya 512 bit) oluşturur.
- **Avantajları:**
  - Kayan noktalı gradyan histogramları yerine doğrudan bit üretimi yaptığı için çok hızlı hesaplanır ve nokta başına yalnızca `16–64` bayt bellek tüketir.
  - Eşleştirme sırasında $L_2$ uzaklığı yerine donanımsal `XOR + POPCNT` destekli **Hamming uzaklığı** kullanıldığından veritabanı taraması katbekat hızlıdır.
- **Dezavantajları:**
  - Döndürmeye ve ölçek değişimine karşı değişmez değildir; düzlem içi dönme ~10–15°'yi aştığında bit eşleşmeleri hızla bozulur.
  - Kendi anahtar nokta tespitçisi yoktur; ayrıca tek piksel gürültüsüne duyarlı olduğu için ön yumuşatma (`Gaussian` / kutu filtre) olmadan ayırt ediciliği düşer.

### 3.3 ORB (*Oriented FAST and Rotated BRIEF*) [3]
- **Temel Fikir:** Çok ölçekli görüntü piramidinde FAST köşelerini bulur, Harris skoruna göre sıralar ve yoğunluk ağırlık merkezinden yönelim çıkarır. Bu yönelime göre döndürdüğü BRIEF testlerinde düşük korelasyonlu piksel çiftleri kullanır (`rBRIEF`).
- **Avantajları:**
  - Gerçek zamanlı iş akışlarında kullanılabilir. Bu çalışmada `kamera.png` için `500` nokta ve tanımlayıcısı `3.53 ms` medyan sürede çıkarıldı.
  - `256` bitlik tanımlayıcılar nokta başına `32` bayt kullanır. Bu örnekteki SIFT tanımlayıcılarının bellek maliyetinin `1/16`'sıdır. Eşleştirmede Hamming uzaklığı farklı bitleri sayar.
- **Dezavantajları:**
  - Ölçek değişmezliği DoG gibi sürekli değil, ayrık piramit katmanlarıyla (`8` oktav) sınırlıdır; büyük ölçek farklarında SIFT kadar kararlı değildir.
  - Harris skoru noktaları yüksek kontrastlı köşelerde (kamera gövdesi, yaka, tripod eklemleri) kümelendirme eğilimindedir; şiddetli perspektif/afin bozulmalarda eşleştirme oranı SIFT'in gerisinde kalır.

### 3.4 HOG (*Histograms of Oriented Gradients*) [4]
- **Temel Fikir:** Görüntüyü küçük hücrelere (`8×8` px) bölerek yerel gradyan yönelimlerini (`9` işaretsiz sepet) biriktirir; ardından örtüşen bloklar (`2×2` hücre) üzerinde `L2-Hys` kontrast normalizasyonu uygulayarak nesne silüetini kodlayan yoğun bir vektör üretir.
- **Avantajları:**
  - Nesne dış hatlarını ve yapısal silüeti (örneğin `11.3` görselindeki kameraman ve tripod geometrisini) gürültü ve küçük konum kaymalarına rağmen net biçimde yakalar.
  - Yerel blok normalizasyonu sayesinde gölge ve küresel aydınlatma değişimlerine karşı yüksek dayanım sağlar.
- **Dezavantajları:**
  - Ölçek ve dönme değişmezliği yoktur; farklı boyutlardaki nesneleri aramak için çok ölçekli kaydırmalı pencere piramidi gerekir.
  - Vektör boyutu büyüktür (`512×512` görüntü için `142,884` `float32`, `558.1 KiB`); seyrek anahtar nokta eşleştirmesi veya ağır kısmi örtülme (*occlusion*) problemleri için uygun değildir.

### 3.5 SIFT (*Scale-Invariant Feature Transform*) [5]
- **Temel Fikir:** Gauss farkı (DoG) piramidinde konum ve ölçek boyunca yerel ekstremumları bulur. Düşük kontrastlı ve kararsız kenar adaylarını eler. Baskın yönelimden sonra `4×4` alt bölgede `8` yönlü `128` boyutlu normalize gradyan tanımlayıcısı üretir.
- **Avantajları:**
  - Sürekli ölçek ve yönelim kestirimi sayesinde büyük ölçek farklarına (`kamera.png`'de `1,80–161,23 px`), düzlem içi dönmeye, orta düzey 3B bakış açısı değişimlerine ve kısmi örtülmeye karşı çok yüksek ayırt edicilik sağlar.
  - Birim normalizasyon ve `0,2` doygunluk kırpması doğrusal olmayan aydınlatma değişimlerine karşı dayanıklılık kazandırır.
- **Dezavantajları:**
  - DoG piramidi ve `128`-B kayan nokta tanımlayıcı hesabı hem daha yavaştır (`38.86 ms`) hem de nokta başına `512` bayt (`791` nokta için `395.5 KiB`) bellek gerektirir; $L_2$ eşleştirme maliyeti ikili yöntemlerden yüksektir.
  - Düz veya düşük dokulu yüzeylerde az anahtar nokta üretir. Tekrarlayan ince dokulardaki benzer tanımlayıcılar belirsiz eşleşmelere yol açabilir.

### 3.6 LBP (*Local Binary Patterns*) [6]
- **Temel Fikir:** Merkez pikseli çevresindeki $R$ yarıçaplı $P$ komşuyla karşılaştırarak yerel ikili desen kodu üretir; Ojala vd. (2002) dairesel bit geçişi `U ≤ 2` olan *uniform* örüntülerle ($LBP_{P,R}^{riu2}$) dönme değişmezliğini ve kompakt histogram temsilini formalleştirmiştir.
- **Avantajları:**
  - Çok hızlıdır (`512×512` NumPy uygulaması yalnızca `1.54 ms`).
  - Kesin artan parlaklık dönüşümleri piksel sıralamasını koruduğundan LBP kodu değişmez. `kamera.png` üzerindeki kodların `%73.58`'i uniform örüntüdür.
- **Dezavantajları:**
  - Ham `3×3` LBP, gökyüzü gibi düzgün bölgelerdeki `±1` nicemleme/sensör gürültüsüne duyarlıdır ve dönme değişmezliği için `riu2` gruplaması şarttır.
  - Küresel konum ve geometri bilgisini doğrudan taşımaz; yüz veya sahne tanıma gibi görevlerde görüntüyü alt ızgaralara bölüp histogramları birleştirmek gerekir.

### 3.7 Renk Histogramı (*Color Indexing*) [7]
- **Temel Fikir:** Görüntüdeki piksellerin renk kanallarındaki dağılımını sepetlere sayarak küresel bir yoğunluk histogramı çıkarır; iki görüntüyü *Histogram Intersection* ile kıyaslar ve *Histogram Backprojection* ile hedef nesnenin konumunu yerelleştirir.
- **Avantajları:**
  - Hesaplaması ve eşleştirmesi son derece hızlıdır (`512×512×3` için `0.32 ms`, `512` sepet = `2.00 KiB`); 2B döndürme, öteleme ve şekil bozulmasına tam değişmez, kısmi örtülmeye ise dirençlidir.
- **Dezavantajları:**
  - **Konumsal düzeni tamamen yok sayar:** aynı renk oranlarına sahip iki tamamen farklı sahne aynı histogramı üretir.
  - `kamera.png` gibi tek kanallı gri görüntülerde renk ayrımı yapılamaz; ayrıca ışık kaynağı rengi (beyaz dengesi) veya gölge değişimlerinde normalizasyon/renk uzayı dönüşümü (HSV, kromatiklik) yapılmazsa başarım düşer.

---

## 4. Hangi Problemde Hangisi Seçilmeli?

| Problem Senaryosu | Önerilen Yöntem | Neden? |
|---|---|---|
| Gerçek zamanlı SLAM, mobil takip, düşük bellek | **ORB** (veya **FAST + BRIEF**) | `32 bayt`/nokta, milisaniye düzeyinde Hamming eşleştirme ve dönme desteği |
| Geniş ölçek farkı, yüksek doğruluklu panorama / 3B rekonstrüksiyon | **SIFT** | Sürekli DoG ölçek uzayı ve 128-B tanımlayıcı ile en yüksek geometrik dayanım |
| Sabit pencereli yaya / şekil / silüet tespiti | **HOG** | Kenar geometrisini ve yerel kontrastı blok normalizasyonuyla kompakt yakalar |
| Yüzey, kumaş, medikal doku sınıflandırma (değişken ışık) | **LBP ($LBP_{P,R}^{riu2}$)** | Monoton aydınlatma değişmezliği ve çok düşük hesaplama maliyeti |
| Renk tabanlı hızlı ürün/nesne geri getirme ve baskın renk arama | **Renk Histogramı** | Şekil bozulmasına ve dönmeye duyarsız, çok hızlı küresel özet |

---

## 5. Kaynaklar

1. **[FAST]** Rosten, E., Porter, R., & Drummond, T. (2008/2010). *Faster and better: a machine learning approach to corner detection*. IEEE TPAMI / arXiv:0810.2434. [https://arxiv.org/abs/0810.2434](https://arxiv.org/abs/0810.2434)
2. **[BRIEF]** Calonder, M., Lepetit, V., Strecha, C., & Fua, P. (2010). *BRIEF: Binary Robust Independent Elementary Features*. ECCV 2010, LNCS 6314. [https://doi.org/10.1007/978-3-642-15561-1_56](https://doi.org/10.1007/978-3-642-15561-1_56)
3. **[ORB]** Rublee, E., Rabaud, V., Konolige, K., & Bradski, G. (2011). *ORB: An efficient alternative to SIFT or SURF*. IEEE ICCV 2011. [https://doi.org/10.1109/ICCV.2011.6126544](https://doi.org/10.1109/ICCV.2011.6126544)
4. **[HOG]** Dalal, N., & Triggs, B. (2005). *Histograms of Oriented Gradients for Human Detection*. IEEE CVPR 2005. [https://lear.inrialpes.fr/people/triggs/pubs/Dalal-cvpr05.pdf](https://lear.inrialpes.fr/people/triggs/pubs/Dalal-cvpr05.pdf)
5. **[SIFT]** Lowe, D. G. (2004). *Distinctive Image Features from Scale-Invariant Keypoints*. International Journal of Computer Vision, 60(2), 91–110. [https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf)
6. **[LBP]** Ojala, T., Pietikäinen, M., & Mäenpää, T. (2002). *Multiresolution Gray-Scale and Rotation Invariant Texture Classification with Local Binary Patterns*. IEEE TPAMI, 24(7), 971–987. [https://doi.org/10.1109/TPAMI.2002.1017623](https://doi.org/10.1109/TPAMI.2002.1017623)
7. **[Color Histogram]** Swain, M. J., & Ballard, D. H. (1991). *Color Indexing*. International Journal of Computer Vision, 7(1), 11–32. [https://www.cs.utexas.edu/~dana/Swain1.pdf](https://www.cs.utexas.edu/~dana/Swain1.pdf)
