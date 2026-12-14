"""Araç düzeyinde örtüşme analizi: test kümesindeki plakalar eğitim/doğrulamada da var mı?

check_leakage.py birebir aynı ya da çok benzer *fotoğrafları* yakalar; aynı aracın
farklı açılardan çekilmiş fotoğraflarını yakalayamaz. Bu betik eğitim ve doğrulama
kümelerindeki her plakayı (gerçek kutudan keserek) EasyOCR ile okur, plaka formatına
göre düzeltir ve test kümesinin el ile etiketlenmiş plaka numaralarıyla karşılaştırır.

OCR hata yapabildiği için bulunan örtüşme bir ALT SINIRDIR: gerçek örtüşme en az bu
kadardır. Eşleşmeler ortusme_ornek_*.jpg'de yan yana gösterilir; göz ile doğrulanmalıdır.

Çıktılar (results/overlap/):
  okumalar.csv       : eğitim/doğrulama plakalarının OCR okumaları
  ortusme.csv        : test plakası -> aynı numaranın geçtiği eğitim/doğrulama görüntüleri
  ortusme_ornek_*.jpg: eşleşen çiftler (solda test, sağda eğitim/doğrulama)
  ozet.txt

Kullanım:  python check_vehicle_overlap.py
"""
import cv2
import numpy as np
import pandas as pd

from plate.config import DATASET_DIR, OCR_GT_CSV, RESULTS_DIR
from plate.dataset_utils import IMG_EXTS, read_yolo_labels, yolo_to_xyxy
from plate.ocr import EasyOCREngine, join_tokens
from plate.plate_format import parse_plate
from plate.preprocess import apply_steps, crop_plate

OUT = RESULTS_DIR / "overlap"
VARIANTS = [[], ["resize", "gray", "clahe", "bilateral"]]  # iki farklı ön işleme: daha çok plaka okunsun
CELL_W, CELL_H = 240, 60


def read_split(split, eng):
    rows = []
    for img_path in sorted(p for p in (DATASET_DIR / "images" / split).glob("*")
                           if p.suffix.lower() in IMG_EXTS):
        labels = read_yolo_labels(DATASET_DIR / "labels" / split / (img_path.stem + ".txt"))
        if not labels:
            continue
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        for k, lab in enumerate(labels):
            crop = crop_plate(img, yolo_to_xyxy(lab, w, h), 0.1)
            if crop.size == 0:
                continue
            texts = set()
            for steps in VARIANTS:
                text, _ = join_tokens(eng.read(apply_steps(crop, steps)))
                p = parse_plate(text)
                if p.valid:
                    texts.add(p.compact)
            rows.append({"kume": split, "goruntu": img_path.name, "kutu": k,
                         "okumalar": "|".join(sorted(texts))})
    return rows


def crop_of(split, name, k):
    img = cv2.imread(str(DATASET_DIR / "images" / split / name))
    h, w = img.shape[:2]
    lab = read_yolo_labels(DATASET_DIR / "labels" / split / (name.rsplit(".", 1)[0] + ".txt"))[k]
    return cv2.resize(crop_plate(img, yolo_to_xyxy(lab, w, h), 0.1), (CELL_W, CELL_H))


def save_sheets(pairs):
    per = 12
    for i in range(0, len(pairs), per):
        tiles = []
        for t, o in pairs[i:i + per]:
            a = crop_of("test", t["goruntu"], int(t["kutu"]))
            b = crop_of(o["kume"], o["goruntu"], int(o["kutu"]))
            bar = np.full((22, 2 * CELL_W + 10, 3), 255, np.uint8)
            cv2.putText(bar, f"{t['metin']}  test/{t['goruntu']}  vs  {o['kume']}/{o['goruntu']}",
                        (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 120, 0), 1)
            row = np.hstack([a, np.full((CELL_H, 10, 3), 255, np.uint8), b])
            tiles += [bar, row, np.full((6, 2 * CELL_W + 10, 3), 255, np.uint8)]
        cv2.imwrite(str(OUT / f"ortusme_ornek_{i // per + 1:02d}.jpg"), np.vstack(tiles))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("ortusme_ornek_*.jpg"):
        old.unlink()
    eng = EasyOCREngine()
    reads = []
    for split in ["train", "val"]:
        reads += read_split(split, eng)
        print(f"{split}: {sum(r['kume'] == split for r in reads)} plaka okundu")
    rd = pd.DataFrame(reads)
    rd.to_csv(OUT / "okumalar.csv", index=False, encoding="utf-8-sig")

    index = {}
    for r in reads:
        for t in filter(None, r["okumalar"].split("|")):
            index.setdefault(t, []).append(r)

    gt = pd.read_csv(OCR_GT_CSV, dtype=str)
    gt = gt[gt["durum"] == "ok"]
    rows, pairs = [], []
    for t in gt.to_dict("records"):
        hits = index.get(t["metin"], [])
        rows.append({"goruntu": t["goruntu"], "kutu": t["kutu"], "metin": t["metin"],
                     "egitimde": sum(h["kume"] == "train" for h in hits),
                     "dogrulamada": sum(h["kume"] == "val" for h in hits),
                     "eslesenler": ";".join(f"{h['kume']}/{h['goruntu']}#{h['kutu']}" for h in hits)})
        if hits:
            pairs.append((t, hits[0]))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "ortusme.csv", index=False, encoding="utf-8-sig")
    save_sheets(pairs)

    n = len(df)
    any_hit = (df["egitimde"] + df["dogrulamada"]) > 0
    tr_hit = df["egitimde"] > 0
    n_read = sum(bool(r["okumalar"]) for r in reads)
    lines = [
        f"Eğitim+doğrulama plaka sayısı: {len(reads)}, formatı geçerli okunan: {n_read} "
        f"(%{100 * n_read / len(reads):.1f})",
        f"Test plakası: {n}, farklı numara: {df['metin'].nunique()}",
        f"Numarası eğitimde de geçen test plakası: {tr_hit.sum()} (%{100 * tr_hit.mean():.1f})",
        f"Numarası eğitim veya doğrulamada geçen test plakası: {any_hit.sum()} (%{100 * any_hit.mean():.1f})",
        f"Farklı numara bazında (eğitim/doğrulama): "
        f"{df.loc[any_hit, 'metin'].nunique()} / {df['metin'].nunique()}",
        "Not: OCR'ın okuyamadığı plakalar sayılamadığından bu değerler alt sınırdır.",
    ]
    (OUT / "ozet.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
