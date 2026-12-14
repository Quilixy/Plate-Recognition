"""YOLO11n ve RT-DETR-L'yi TEST kümesinde karşılaştırır (doğruluk + hız).

Geçen yılki compare_architectures.py'den farkları:
  * Ölçüm, eğitimde ve model seçiminde hiç kullanılmamış test kümesinde yapılır.
  * Her iki model aynı giriş boyutunda (640) ve batch=1 ile ölçülür.
  * Hız: Ultralytics'in model içi süresine ek olarak, ısınma turundan sonra
    görüntü başına uçtan uca süre (ön işleme + model + NMS) ölçülür; istenirse
    CPU'da ve OCR dahil tüm hat için de ölçülür.
  * Parametre sayısı ve GFLOPs tabloya eklenir.

Kullanım:
  python evaluate_detectors.py              # GPU doğruluk + hız
  python evaluate_detectors.py --cpu --e2e  # + CPU hızı + OCR dahil uçtan uca FPS
"""
import argparse
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plate.config import DATA_YAML, DATASET_DIR, IMGSZ, MODELS, RESULTS_DIR, load_detector
from plate.dataset_utils import IMG_EXTS

OUT = RESULTS_DIR / "detector_eval"


def latency(model, images, device, n_warmup=10):
    """Görüntü başına ortalama süre (ms): okuma hariç, ön işleme + model + son işleme."""
    for img in images[:n_warmup]:
        model.predict(img, imgsz=IMGSZ, device=device, verbose=False)
    t0 = time.perf_counter()
    for img in images:
        model.predict(img, imgsz=IMGSZ, device=device, verbose=False)
    return (time.perf_counter() - t0) / len(images) * 1000


def e2e_latency(name, images):
    """Tespit + %10 pay + ön işleme + EasyOCR + format düzeltme, görüntü başına ms."""
    from plate.pipeline import PlateRecognizer

    rec = PlateRecognizer(detector=name, ocr="easyocr", preset="klasik")
    for img in images[:5]:
        rec.process_image(img)
    t0 = time.perf_counter()
    for img in images:
        rec.process_image(img)
    return (time.perf_counter() - t0) / len(images) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true", help="CPU gecikmesini de ölç")
    ap.add_argument("--e2e", action="store_true", help="OCR dahil uçtan uca FPS ölç")
    ap.add_argument("--n", type=int, default=200, help="hız ölçümünde kullanılacak görüntü sayısı")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    test_imgs = sorted(p for p in (DATASET_DIR / "images" / "test").glob("*")
                       if p.suffix.lower() in IMG_EXTS)
    images = [cv2.imread(str(p)) for p in test_imgs[:args.n]]
    print(f"Test kümesi: {len(test_imgs)} görüntü (hız ölçümü {len(images)} görüntüyle)")

    rows = []
    for name in MODELS:
        model = load_detector(name)
        m = model.val(data=str(DATA_YAML), split="test", imgsz=IMGSZ, batch=1, device=0,
                      project=str(OUT), name=name, exist_ok=True, verbose=False)
        p, r = float(m.box.mp), float(m.box.mr)
        from ultralytics.utils.torch_utils import get_flops

        n_params = sum(p.numel() for p in model.model.parameters())
        row = {
            "Model": name,
            "Parametre (M)": round(n_params / 1e6, 2),
            "GFLOPs": round(get_flops(model.model, IMGSZ), 1),
            "Precision": round(p, 4),
            "Recall": round(r, 4),
            "F1": round(2 * p * r / (p + r + 1e-9), 4),
            "mAP50": round(float(m.box.map50), 4),
            "mAP50-95": round(float(m.box.map), 4),
            "Model içi (ms)": round(m.speed["inference"], 2),
        }
        row["GPU uçtan uca (ms)"] = round(latency(model, images, 0), 2)
        row["GPU FPS"] = round(1000 / row["GPU uçtan uca (ms)"], 1)
        if args.cpu:
            row["CPU uçtan uca (ms)"] = round(latency(model, images[:50], "cpu", 3), 1)
            row["CPU FPS"] = round(1000 / row["CPU uçtan uca (ms)"], 1)
        if args.e2e:
            row["OCR dahil (ms)"] = round(e2e_latency(name, images[:100]), 1)
            row["OCR dahil FPS"] = round(1000 / row["OCR dahil (ms)"], 1)
        rows.append(row)
        print(row)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "karsilastirma.csv", index=False, encoding="utf-8-sig")
    plot(df, OUT / "karsilastirma.png")
    print(df.to_string(index=False))
    print(f"Kaydedildi: {OUT / 'karsilastirma.csv'} ve karsilastirma.png")


def plot(df: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    models = df["Model"].tolist()
    x = np.arange(len(models))

    def bars(a, cols, title, ylim=None, fmt="{:.3f}"):
        w = 0.8 / len(cols)
        for i, c in enumerate(cols):
            b = a.bar(x + (i - (len(cols) - 1) / 2) * w, df[c], w, label=c)
            a.bar_label(b, [fmt.format(v) for v in df[c]], fontsize=8)
        a.set_xticks(x, models)
        a.set_title(title)
        if ylim:
            a.set_ylim(*ylim)
        a.legend(fontsize=8)

    bars(ax[0], ["Precision", "Recall", "F1", "mAP50", "mAP50-95"],
         "Test kümesi doğruluk (eksen 0.80'den başlar)", (0.80, 1.01))
    lat_cols = [c for c in ["GPU uçtan uca (ms)", "CPU uçtan uca (ms)", "OCR dahil (ms)"] if c in df]
    bars(ax[1], lat_cols, "Görüntü başına süre (ms, düşük iyi)", fmt="{:.1f}")
    bars(ax[2], ["Parametre (M)", "GFLOPs"], "Model boyutu", fmt="{:.1f}")
    fig.suptitle("YOLO11n vs RT-DETR-L (imgsz=640, batch=1, test kümesi)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=200)


if __name__ == "__main__":
    main()
