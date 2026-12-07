# 12.5 — Eşik ve Şablon Analizi

[Kod](esik_analizi.py) · [Eşik tablosu](cikti/sonuclar.md) · [CSV](cikti/esik_sayim.csv)

Zor video 0,50–0,90 arasında 0,01 adımla tarandı. Her eşik için hedef, kaçan hedef, kare pul ve altıgen somun ayrı sayıldı. Sayımlar her karenin nesne merkezleri ve referans geçiş kareleriyle karşılaştırıldı.

Eşik düşürülürken ilk kare pul 0,70'te, ilk altıgen somun 0,59'da sayıldı. Eşik yükseltilirken ilk hedef kaybı 0,89'da görüldü. Videodaki dönme ve ışık değişimi bazı hedeflerin skorunu düşürüyor. 0,71–0,88 aralığında 14 hedefin tamamı sayıldı ve yanlış geçiş olmadı. Sayım videosu için bu aralıktan 0,80 seçildi.

Fikstür şablonu 0,80'de hiçbir geçiş saymadı. Videodaki en yüksek NCC skoru 0,7448'de kaldı. Banttan kırpılan şablon 0,9798'e ulaştı. Bu videoda fikstür şablonu için eşik 0,50'ye indirilince 14 hedef de bulundu. Fikstür ve bant görüntülerinde şablonun ölçeği, arka planı ve görüntüleme koşulları farklı. Şablonu aynı sahneden kırpmak skoru yükseltiyor ve eşiği daha rahat seçmeyi sağlıyor.

```powershell
python hafta12/12.5-esik-sablon-analizi/esik_analizi.py
```
