# 12.5 — Eşik ve Şablon Analizi

[Kod](esik_analizi.py) · [Eşik tablosu](cikti/sonuclar.md) · [CSV](cikti/esik_sayim.csv)

Zor videoda eşiği 0,01 adımla değiştirdim. Her geçişi cevap dosyasındaki kare ve parça türüyle karşılaştırdım. Sayının değiştiği yerleri aşağıya aldım.

| Eşik | Sayaç | Hedef | Kaçan | Kare pul | Somun |
|---|---:|---:|---:|---:|---:|
| 0,50 | 21 | 14 | 0 | 4 | 3 |
| 0,59 | 19 | 14 | 0 | 4 | 1 |
| 0,60 | 18 | 14 | 0 | 4 | 0 |
| 0,70 | 18 | 14 | 0 | 4 | 0 |
| 0,71 | 14 | 14 | 0 | 0 | 0 |
| 0,80 | 14 | 14 | 0 | 0 | 0 |
| 0,88 | 14 | 14 | 0 | 0 | 0 |
| 0,89 | 10 | 10 | 4 | 0 | 0 |
| 0,90 | 10 | 10 | 4 | 0 | 0 |

0,70'ten 0,71'e çıkınca dört kare pul da sayımdan çıktı. Somunları görmek için eşiği 0,59'a kadar düşürmem gerekti. 0,71 ile 0,88 arasında 14 hedefi de doğru saydım. 0,89'da birden dört parça kaçtı. Videoyu kaydederken bu yüzden 0,80 kullandım.

Fikstür şablonu 0,80'de hiçbir geçiş saymadı. Videodaki en yüksek NCC skoru 0,7448'de kaldı. Banttan kırpılan şablon 0,9798'e ulaştı. Bu videoda fikstür şablonu için eşik 0,50'ye indirilince 14 hedef de bulundu. Fikstür ve bant görüntülerinde şablonun ölçeği, arka planı ve görüntüleme koşulları farklı. Şablonu aynı sahneden kırpmak skoru yükseltiyor ve eşiği daha rahat seçmeyi sağlıyor.

```powershell
python hafta12/12.5-esik-sablon-analizi/esik_analizi.py
```
