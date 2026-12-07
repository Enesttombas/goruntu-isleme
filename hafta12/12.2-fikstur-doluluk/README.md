# 12.2 — Fikstür Doluluk Kontrolü

[Kod](fikstur_doluluk.py) · [Eşik tablosu](cikti/sonuclar.md) · [Cep bazında CSV ve görüntüler](cikti/)

Tam görüntüde `TM_CCOEFF_NORMED` ile skor haritası çıkarıldı. Eşiği geçen yerel tepeler kutuya çevrildi ve `cv2.dnn.NMSBoxes` örtüşen adayları eledi. Her cepte düz şablon döndürülmüş örneklerle karşılaştırıldı. Koyu merkez ile çevresindeki halkanın kontrastı kusurlu parçayı ayırmak için kullanıldı.

| Fikstür | Doğru | Boş | Ters/eğik | Kusurlu | Referansla aynı |
|---|---:|---:|---:|---:|---:|
| A | 20 | 3 | 1 | 0 | 24/24 |
| B | 17 | 4 | 2 | 1 | 24/24 |

B'de eşik 0,6 iken 19 düz şablon adayı kalıyor. Eşik 0,8 olunca (540, 430) merkezindeki deliksiz parça 0,6829 skorla eleniyor ve aday sayısı 18 oluyor. (430, 100) merkezindeki 6° eğik parça her iki eşiği de geçiyor. Döndürülmüş şablon bu cebe daha iyi oturduğu için sınıfı `ters/eğik`. 35° eğik parçanın açısı 3° adımla yaklaşık 36° bulundu. İki eşikte de son cep sınıfları referansla aynı.

![Fikstür B, eşik 0,8](cikti/fikstur_B_esik08.png)

```powershell
python hafta12/12.2-fikstur-doluluk/fikstur_doluluk.py
```
