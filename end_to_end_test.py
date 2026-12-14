"""Uçtan uca sistem testi: tespit + ön işleme + OCR + format düzeltmesi birlikte.

OCR ablation deneyinden farklı olarak plakalar gerçek kutulardan değil, dedektörün
bulduğu kutulardan kesilir; yani tespit hataları da sonuca yansır. Test kümesindeki
her görüntü PlateRecognizer.process_image ile işlenir (arayüzün tek görüntü modu).
Her gerçek plaka, IoU >= 0,5 olan en yüksek güvenli tahminle eşlenir; eşlenen
tahminin okunan metni etiketle aynıysa plaka doğru okunmuş sayılır.

Çıktılar (results/end_to_end/):
  sonuclar.csv : yapılandırma -> bulunan / doğru okunan plaka, yanlış alarm, süreler
  okumalar.csv : her plaka için okunan metin

Kullanım:  python end_to_end_test.py
"""
import cv2
import numpy as np
import pandas as pd

from plate.config import DATASET_DIR, OCR_GT_CSV, RESULTS_DIR
from plate.dataset_utils import read_yolo_labels, yolo_to_xyxy
from plate.ocr import make_ocr
from plate.pipeline import PlateRecognizer

OUT = RESULTS_DIR / "end_to_end"
CONFIGS = [  # (dedektör, OCR, ön işleme hattı)
    ("yolo11n", "easyocr", "klasik"),
    ("rtdetr-l", "easyocr", "klasik"),
    ("yolo11n", "paddleocr", "ikili"),
    ("rtdetr-l", "paddleocr", "ikili"),
]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gt = pd.read_csv(OCR_GT_CSV, dtype=str)
    gt = gt[gt["durum"] == "ok"]
    images = {}
    for name, g in gt.groupby("goruntu"):
        img = cv2.imread(str(DATASET_DIR / "images" / "test" / name))
        h, w = img.shape[:2]
        labels = read_yolo_labels(DATASET_DIR / "labels" / "test" / (name.rsplit(".", 1)[0] + ".txt"))
        images[name] = (img, [(yolo_to_xyxy(labels[int(r.kutu)], w, h), r.kutu, r.metin)
                              for r in g.itertuples()])
    n_plates = sum(len(v[1]) for v in images.values())
    print(f"{len(images)} görüntü, {n_plates} plaka")

    engines, rows, reads = {}, [], []
    for det, ocr, preset in CONFIGS:
        if ocr not in engines:
            engines[ocr] = make_ocr(ocr)
        rec = PlateRecognizer(detector=det, ocr=ocr, preset=preset, ocr_engine=engines[ocr])
        rec.process_image(next(iter(images.values()))[0])  # ısınma
        found = correct = false_pos = 0
        t_det, t_ocr, t_all = [], [], []
        for name, (img, plates) in images.items():
            dets = sorted(rec.process_image(img), key=lambda d: -d.det_conf)
            t_det.append(rec.last_timing["tespit_ms"])
            t_ocr.append(rec.last_timing["ocr_ms"])
            t_all.append(rec.last_timing["toplam_ms"])
            used = set()
            for box, k, text in plates:
                best = next((i for i, d in enumerate(dets)
                             if i not in used and iou(d.box, box) >= 0.5), None)
                pred = ""
                if best is not None:
                    used.add(best)
                    found += 1
                    pred = dets[best].text.replace(" ", "")
                    correct += pred == text
                reads.append({"yapilandirma": f"{det} + {ocr} ({preset})", "plaka": f"{name}#{k}",
                              "dogru": text, "okunan": pred})
            false_pos += len(dets) - len(used)
        rows.append({"dedektor": det, "ocr": ocr, "hat": preset, "plaka": n_plates,
                     "bulunan": found, "dogru_okunan": correct,
                     "uctan_uca_dogruluk": correct / n_plates, "yanlis_alarm": false_pos,
                     "tespit_ms": float(np.mean(t_det)), "ocr_ms": float(np.mean(t_ocr)),
                     "toplam_ms": float(np.mean(t_all))})
        print(rows[-1])

    pd.DataFrame(rows).to_csv(OUT / "sonuclar.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(reads).to_csv(OUT / "okumalar.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
