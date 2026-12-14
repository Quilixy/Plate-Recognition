"""Dayanıklılık testi: test görüntülerine bozulma uygulayıp modellerin başarısını ölçer.

Bozulmalar (her biri 3 şiddette, bkz. plate/corruptions.py):
  Gauss gürültüsü, Gauss bulanıklığı, hareket bulanıklığı, düşük ışık,
  JPEG sıkıştırma ve döndürme (etiketler de döndürülür).

Çıktılar (results/robustness/):
  tespit.csv / tespit.png : her model için bozulma x şiddet -> mAP50, mAP50-95, recall
  ocr.csv / ocr.png       : (--ocr) bozulmuş plakalarda OCR plaka doğruluğu,
                            eğiklik düzeltmeli ve düzeltmesiz hat karşılaştırması

Not: döndürmede etiket, dönen kutunun dört köşesini kapsayan yeni dik
dörtgendir; bu kutu plakadan biraz geniş olduğu için yüksek açılarda
mAP50-95 düşüşünün bir kısmı etiketten kaynaklanır.

Kullanım:
  python robustness_test.py
  python robustness_test.py --ocr        # data/ocr_gt.csv gerekir (label_plates.py)
"""
import argparse
import shutil

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plate import corruptions
from plate.config import DATASET_DIR, IMGSZ, MODELS, OCR_GT_CSV, RESULTS_DIR, SEED, load_detector
from plate.dataset_utils import IMG_EXTS, read_yolo_labels, write_yolo_labels, yolo_to_xyxy

OUT = RESULTS_DIR / "robustness"
DATA = OUT / "data"


def test_pairs():
    imgs = sorted(p for p in (DATASET_DIR / "images" / "test").glob("*")
                  if p.suffix.lower() in IMG_EXTS)
    return [(p, DATASET_DIR / "labels" / "test" / (p.stem + ".txt")) for p in imgs]


def build_sets(pairs, rebuild=False):
    """Her bozulma/şiddet için ayrı bir YOLO veri seti klasörü oluşturur. yaml yollarını döner."""
    sets = {("temiz", 0): DATASET_DIR / "data.yaml"}
    for name in corruptions.LEVELS:
        for level in (1, 2, 3):
            root = DATA / f"{name}_{level}"
            yaml = root / "data.yaml"
            sets[(name, level)] = yaml
            if yaml.exists() and not rebuild:
                continue
            shutil.rmtree(root, ignore_errors=True)
            (root / "images" / "test").mkdir(parents=True)
            (root / "labels" / "test").mkdir(parents=True)
            rng = np.random.default_rng(SEED)
            for img_p, lbl_p in pairs:
                img = cv2.imread(str(img_p))
                out, labels = corruptions.apply(name, level, img, read_yolo_labels(lbl_p), rng)
                cv2.imwrite(str(root / "images" / "test" / (img_p.stem + ".jpg")), out,
                            [cv2.IMWRITE_JPEG_QUALITY, 98])
                write_yolo_labels(root / "labels" / "test" / (img_p.stem + ".txt"), labels)
            yaml.write_text(f"path: {root.as_posix()}\ntrain: images/test\nval: images/test\n"
                            "test: images/test\n\nnc: 1\nnames: ['plate']\n", encoding="utf-8")
            print(f"Oluşturuldu: {root.name}")
    return sets


def detection_eval(sets):
    rows = []
    for model_name in MODELS:
        model = load_detector(model_name)
        for (corr, level), yaml in sets.items():
            m = model.val(data=str(yaml), split="test", imgsz=IMGSZ, batch=16, device=0,
                          plots=False, verbose=False, project=str(OUT / "val"),
                          name=f"{model_name}_{corr}_{level}", exist_ok=True)
            rows.append({"model": model_name, "bozulma": corr, "siddet": level,
                         "mAP50": float(m.box.map50), "mAP50-95": float(m.box.map),
                         "recall": float(m.box.mr), "precision": float(m.box.mp)})
            print(rows[-1])
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tespit.csv", index=False, encoding="utf-8-sig")
    plot(df, "mAP50", "Tespit mAP50", OUT / "tespit.png", hue="model")
    return df


def ocr_eval(pairs):
    """Bozulmuş görüntülerdeki gerçek kutulardan plaka kesip OCR doğruluğunu ölçer."""
    from plate.ocr import join_tokens, make_ocr
    from plate.plate_format import parse_plate
    from plate.preprocess import PRESETS, apply_steps, crop_plate

    gt = pd.read_csv(OCR_GT_CSV, dtype=str)
    gt = gt[gt["durum"] == "ok"]
    want = {(r.goruntu, int(r.kutu)): r.metin for r in gt.itertuples()}
    engine = make_ocr("easyocr")
    hats = {"klasik": PRESETS["klasik"], "tam (eğiklik düzeltmeli)": PRESETS["tam"]}
    rows = []
    for name in ["temiz", *corruptions.LEVELS]:
        for level in ((0,) if name == "temiz" else (1, 2, 3)):
            rng = np.random.default_rng(SEED)
            correct = {h: 0 for h in hats}
            total = 0
            for img_p, lbl_p in pairs:
                labels = read_yolo_labels(lbl_p)
                img = cv2.imread(str(img_p))
                if name != "temiz":
                    img, new = corruptions.apply(name, level, img, labels, rng)
                    if len(new) != len(labels):
                        continue  # kutu eşleşmesi bozuldu
                    labels = new
                h, w = img.shape[:2]
                for i, row in enumerate(labels):
                    key = (img_p.name, i)
                    if key not in want:
                        continue
                    total += 1
                    crop = crop_plate(img, yolo_to_xyxy(row, w, h), 0.1)
                    for hat, steps in hats.items():
                        text, _ = join_tokens(engine.read(apply_steps(crop, steps)))
                        correct[hat] += parse_plate(text).compact == want[key]
            for hat in hats:
                rows.append({"hat": hat, "bozulma": name, "siddet": level,
                             "plaka_dogrulugu": correct[hat] / max(total, 1), "n": total})
                print(rows[-1])
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "ocr.csv", index=False, encoding="utf-8-sig")
    plot(df, "plaka_dogrulugu", "OCR plaka doğruluğu", OUT / "ocr.png", hue="hat")


def plot(df, metric, title, path, hue):
    names = list(corruptions.LEVELS)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharey=True)
    for ax, corr in zip(axes.flat, names):
        for key, g in df.groupby(hue):
            clean = g[g["bozulma"] == "temiz"][metric].tolist()
            sub = g[g["bozulma"] == corr].sort_values("siddet")
            ax.plot([0, *sub["siddet"]], clean + sub[metric].tolist(), marker="o", label=key)
        params = corruptions.LEVELS[corr]
        ax.set_xticks([0, 1, 2, 3], ["temiz", *map(str, params)])
        ax.set_title(corr.replace("_", " "))
        ax.grid(alpha=0.3)
    axes.flat[0].legend()
    fig.suptitle(f"{title} - bozulma şiddetine göre", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ocr", action="store_true", help="OCR dayanıklılığını da ölç")
    ap.add_argument("--rebuild", action="store_true", help="bozulmuş veri setlerini yeniden üret")
    ap.add_argument("--skip-detection", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = test_pairs()
    if not args.skip_detection:
        detection_eval(build_sets(pairs, args.rebuild))
    if args.ocr:
        ocr_eval(pairs)


if __name__ == "__main__":
    main()
