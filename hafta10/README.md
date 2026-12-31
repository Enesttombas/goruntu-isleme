# Hafta 10 · Stereo eşleştirme

| Ödev | Çıktı |
|---|---|
| [10.1 — OpenCV StereoBM ve StereoSGBM](10.1-stereo-opencv/) | [stereo_comparison.png](10.1-stereo-opencv/cikti/stereo_comparison.png) |
| [10.2 — Kendi blok eşleştirme fonksiyonumuz](10.2-blok-eslestirme/) | [stereo_odev_cikti.png](10.2-blok-eslestirme/cikti/stereo_odev_cikti.png) |
| [10.3 — SAD, SSD ve ZNCC](10.3-sad-ssd-zncc/) | [soru3_sad_ssd_zncc_cikti.png](10.3-sad-ssd-zncc/cikti/soru3_sad_ssd_zncc_cikti.png) |
| [10.4 — Sıfırdan SGBC / SGBM](10.4-sgbm/) | [soru4_sgbm_smoothness_cikti.png](10.4-sgbm/cikti/soru4_sgbm_smoothness_cikti.png) |
| [10.5 — Kenarlarda seyrek stereo ve yoğun stereo](10.5-seyrek-stereo/) | [Fark haritaları, süre ve hata ölçümleri](10.5-seyrek-stereo/cikti/) |

## Çalıştırma

Aşağıdaki komutları depo kökünde çalıştırın. Resmî Tsukuba arşivinden çıkan `scene1.row3.col1.ppm` (sol) ve `scene1.row3.col3.ppm` (sağ) görüntülerinin ikisi de 384 × 288 pikseldir. Arşivdeki `truedisp.row3.col3.pgm` sağ görüntüye hizalı olduğu için 10.1–10.4 arasındaki sol referanslı haritalarda kullanılmaz. 10.5’te sağ görüntüyü referans alarak doğruluğu ölçtüm. [Middlebury Tsukuba veri dizini](https://vision.middlebury.edu/stereo/data/scenes2001/data/tsukuba/)

```powershell
python -m pip install numpy opencv-python matplotlib
New-Item -ItemType Directory -Force hafta10/girdi
curl.exe -fsSL "https://vision.middlebury.edu/stereo/data/scenes2001/data/tsukuba/tsukuba.zip" -o hafta10/girdi/tsukuba.zip
python -m zipfile -e hafta10/girdi/tsukuba.zip hafta10/girdi
python hafta10/10.1-stereo-opencv/stereo_eslestirme.py
python hafta10/10.2-blok-eslestirme/stereo_eslestirme_odev.py
python hafta10/10.3-sad-ssd-zncc/soru3_sad_ssd_zncc.py
python hafta10/10.4-sgbm/soru4_sgbm_sifirdan.py
python hafta10/10.5-seyrek-stereo/soru5_seyrek_stereo.py
python -m unittest -v hafta10.test_stereo
```

10.5 için arşivdeki `truedisp.row3.col3.pgm` dosyası da aynı dizinde bulunmalıdır.

`--left` ve `--right` ile başka bir rektifiye görüntü çifti verebilirsiniz. Daha önce `tsukuba/` altında indirdiğiniz görüntüler de otomatik bulunur. Varsayılan `outputs/` dizininde gri ve renkli PNG'ler, karşılaştırma panoları ve piksel cinsinden `.npy` dizileri oluşur.

Testler yerel stereo görüntülere gerek duymadan 6 px kaymayı, blok sınırlarını, ZNCC ve SGM cezalarını sınar.
