# 12.4 — Konveyörde Parça Sayımı

[Kod](konveyor_sayimi.py) · [Sayım tablosu](cikti/sonuclar.md) · [Kolay video](cikti/konveyor_kolay_sayim.mp4) · [Zor video](cikti/konveyor_zor_sayim.mp4)

Her kare `sablon_konveyor.png` ile eşleştirildi. Bir önceki konum ve hızdan beklenen merkeze en yakın kutu aynı kimliği koruyor. Merkezi x = 480 çizgisini soldan sağa geçen kimlik, bir kez sayılıyor. Sayım çizgisi, kutu ve kimlikler videoda görünüyor.

0,80 eşikle kolay videoda 19, zor videoda 14 hedef sayıldı. Geçişlerin türünü ve kare numarasını karşılaştırmak için referans JSON'da ±3 kare toleransı kullanıldı. Bu tolerans eşlemenin merkezinde oluşan birkaç piksellik kaymayı kapsıyor. Referans etiketleri video sayacına girdi olarak verilmedi.

```powershell
python hafta12/12.4-konveyor-sayimi/konveyor_sayimi.py
```
