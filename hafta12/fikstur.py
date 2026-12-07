import cv2
import numpy as np

from eslestirme import kutulari_bul


def cepleri_kontrol_et(goruntu, sablon, cepler, esik):
    h, w = sablon.shape
    harita = cv2.matchTemplate(goruntu, sablon, cv2.TM_CCOEFF_NORMED)
    kutular = kutulari_bul(harita, sablon.shape, esik)
    varyantlar = [(180, sablon[::-1, ::-1]), (None, sablon[:, ::-1]), (None, sablon[::-1, :])]
    donme_merkezi = ((w - 1) / 2, (h - 1) / 2)
    for aci in (-90, *range(-45, 0, 3), *range(3, 46, 3), 90):
        matris = cv2.getRotationMatrix2D(donme_merkezi, aci, 1)
        varyantlar.append((aci, cv2.warpAffine(sablon, matris, (w, h), borderMode=cv2.BORDER_REPLICATE)))
    sablon_farki = _delik_farki(sablon)

    sonuc = {}
    for cep, (cx, cy) in cepler.items():
        x0 = max(0, round(cx - w * 0.75))
        y0 = max(0, round(cy - h * 0.75))
        x1 = min(goruntu.shape[1], round(cx + w * 0.75))
        y1 = min(goruntu.shape[0], round(cy + h * 0.75))
        alan = goruntu[y0:y1, x0:x1]
        if alan.shape[0] < h or alan.shape[1] < w:
            raise ValueError(f"{cep} cebi görüntü sınırına taşıyor.")

        duz = harita[y0:y1-h+1, x0:x1-w+1]
        _, puan, _, (x, y) = cv2.minMaxLoc(duz)
        donuk, aci = max(((float(cv2.matchTemplate(alan, s, cv2.TM_CCOEFF_NORMED).max()), aci)
                          for aci, s in varyantlar), key=lambda sonuc: sonuc[0])
        yakin = any(abs(x + w / 2 - cx) <= w / 3 and abs(y + h / 2 - cy) <= h / 3
                    for x, y, _, _, _ in kutular)
        parca = alan[y:y+h, x:x+w]
        if max(puan, donuk) < 0.25:
            durum = "boş"
        elif donuk >= 0.65 and donuk > puan + 0.04:
            durum = "ters/eğik"
        elif sablon_farki > 15 and _delik_farki(parca) < 0.15 * sablon_farki:
            durum = "kusurlu"
        elif yakin:
            durum = "doğru"
        else:
            durum = "kusurlu"
        sonuc[cep] = {"durum": durum, "puan": round(puan, 4), "donuk_puan": round(donuk, 4),
                      "aci": aci if durum == "ters/eğik" else None}
    return sonuc, kutular


def _delik_farki(parca):
    h, w = parca.shape
    y, x = np.ogrid[:h, :w]
    uzaklik = (y - (h - 1) / 2)**2 + (x - (w - 1) / 2)**2
    birim = min(h, w)
    merkez = parca[uzaklik <= (birim * 0.08)**2]
    halka = parca[((birim * 0.16)**2 <= uzaklik) & (uzaklik <= (birim * 0.24)**2)]
    if not merkez.size or not halka.size:
        return 0.0
    return float(np.median(halka) - np.median(merkez))
