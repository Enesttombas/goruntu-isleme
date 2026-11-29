# 10.1 — OpenCV StereoBM ve StereoSGBM

[Kod](stereo_eslestirme.py) · [Tsukuba karşılaştırması](cikti/stereo_comparison.png)

Rektifiye edilmiş görüntülerde eşleşme aynı satırda aranır. Sol pikselin yatay konumu `xₗ`, sağdaki eşinin konumu `xᵣ` ise fark (disparity) `d = xₗ − xᵣ` piksel olur. OpenCV çıktısının sabit noktalı değeri 16'ya bölünür ve piksel cinsinden `.npy` olarak kaydedilir. [OpenCV stereo belgeleri](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html#gad8069d31d2ed0de4cfc60815a5b2438b)

Varsayılan arama aralığı iki haritada da 0–31 pikseldir. **Mavi** küçük kaymayı ve genellikle uzak bölgeleri, **yeşil ve sarı** orta değerleri, **kırmızı** büyük kaymayı ve genellikle yakın bölgeleri gösterir. **Siyah**, eşleşme değeri üretilmemiş pikselleri gösterir. Sayısal haritada bu pikseller `-1` ile tutulur. Örnekte lamba sıcak renklerde, arka raflar soğuk renklerdedir. StereoBM piksellerin %72,06'sına, StereoSGBM %87,89'una değer atadı. Bu oran, eşleşmenin ne kadar alana yayıldığını gösterir. Doğruluk için her tahmini hizalı referansla karşılaştırmak gerekir.

Harita piksel cinsinden kaymaya dayalı göreli derinlik verir. Fiziksel uzaklık için kalibrasyon gerekir. Yatay rektifikasyon ve aynı yatay asal nokta varsayımıyla `Z = fₓ B / d` kullanılır. Burada `fₓ` piksel cinsinden odak uzunluğu, `B` kameralar arası mesafedir. Örneğin `B` metre verilirse `Z` de metre çıkar. `d = 0` veya geçersiz eşleşmeler için bu formülden sonlu bir mesafe alınamaz. [OpenCV stereo kalibrasyon belgeleri](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)

![StereoBM ve StereoSGBM ile Tsukuba fark haritaları](cikti/stereo_comparison.png)

[Veri ve çalıştırma adımları](../README.md#çalıştırma)
