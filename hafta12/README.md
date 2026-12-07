# Hafta 12 · Şablon Eşleştirme

| Ödev | İçerik | Çıktı |
|---|---|---|
| [12.1 — Tek parça bulma](12.1-tek-parca-bulma/) | Altı OpenCV yöntemi ve en iyi konumlar | [Skor haritaları](12.1-tek-parca-bulma/cikti/skor_haritalari.png) |
| [12.2 — Fikstür doluluğu](12.2-fikstur-doluluk/) | 48 cep, iki eşik, referans karşılaştırması | [A ve B sonuçları](12.2-fikstur-doluluk/cikti/sonuclar.md) |
| [12.3 — NumPy SSD ve NCC](12.3-numpy-ssd-ncc/) | Piksel farkı, süre ve en iyi konum | [Ölçümler](12.3-numpy-ssd-ncc/cikti/sonuclar.md) |
| [12.4 — Konveyör sayımı](12.4-konveyor-sayimi/) | x = 480 çizgisinde tekil parça sayımı | [Kolay](12.4-konveyor-sayimi/cikti/konveyor_kolay_sayim.mp4) · [Zor](12.4-konveyor-sayimi/cikti/konveyor_zor_sayim.mp4) |
| [12.5 — Eşik ve şablon](12.5-esik-sablon-analizi/) | Zor videoda 0,50–0,90 arası eşik taraması | [Tam tablo](12.5-esik-sablon-analizi/cikti/sonuclar.md) |

## Çalıştırma

Dersle verilen `template_matching_veri_seti.zip` içindeki PNG, MP4 ve JSON dosyalarını `hafta12/girdi/` klasörüne çıkarın. Betiklere başka bir veri klasörü için `--girdi`, farklı bir çıktı klasörü için `--cikti` verilebilir.

```powershell
python -m pip install numpy opencv-python matplotlib pytest
python hafta12/12.1-tek-parca-bulma/tek_parca.py
python hafta12/12.2-fikstur-doluluk/fikstur_doluluk.py
python hafta12/12.3-numpy-ssd-ncc/numpy_eslestirme.py
python hafta12/12.4-konveyor-sayimi/konveyor_sayimi.py
python hafta12/12.5-esik-sablon-analizi/esik_analizi.py
python -m pytest -q hafta12/test_hafta12.py
```
