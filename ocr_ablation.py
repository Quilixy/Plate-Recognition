"""OCR ablation deneyi: her görüntü işleme adımının plaka okuma doğruluğuna katkısı.

Tespit hatalarını OCR'dan ayırmak için plakalar GERÇEK kutulardan kesilir
(data/ocr_gt.csv, label_plates.py ile hazırlanır). Adımlar birikimli
eklenir, her hat için iki doğruluk raporlanır:
  * ham:       OCR çıktısı (sadece büyük harf + harf/rakam dışı silme)
  * düzeltmeli: Türk plaka formatına göre konumsal karakter düzeltmesi sonrası

Motorlar: EasyOCR (harf/rakam izin listesiyle ve listesiz) ve PaddleOCR.

Çıktılar (results/ocr_ablation/):
  ablation.csv, ablation.png   : hat x motor -> doğruluk, CER, süre
  adimlar_ornek.png            : örnek plakalarda adım adım görüntüler
  hatalar_<motor>.csv          : en iyi hatta yanlış okunan plakalar

Kullanım:
  python ocr_ablation.py
  python ocr_ablation.py --engines easyocr      # sadece EasyOCR (hızlı)
"""
import argparse
import time

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plate.config import DATASET_DIR, OCR_GT_CSV, RESULTS_DIR
from plate.dataset_utils import read_yolo_labels, yolo_to_xyxy
from plate.ocr import EasyOCREngine, PaddleOCREngine, join_tokens
from plate.plate_format import normalize, parse_plate
from plate.preprocess import apply_steps, crop_plate

OUT = RESULTS_DIR / "ocr_ablation"

BASE = ["resize", "gray", "clahe", "bilateral"]
PIPELINES = [  # (ad, kenar payı, adımlar)
    ("A ham kesit", 0.0, []),
    ("B + %10 kenar payı", 0.1, []),
    ("C + boyut normalizasyonu", 0.1, ["resize"]),
    ("D + gri ton + CLAHE", 0.1, ["resize", "gray", "clahe"]),
    ("E + bilateral filtre", 0.1, BASE),
    ("F + Otsu eşikleme", 0.1, BASE + ["otsu"]),
    ("G + adaptif eşikleme", 0.1, BASE + ["adaptive"]),
    ("H + keskinleştirme", 0.1, BASE + ["sharpen"]),
    ("I + Hough eğiklik düzeltme", 0.1, ["deskew"] + BASE),
    ("J + perspektif düzeltme", 0.1, ["perspective"] + BASE),
]


def make_engines(names):
    engines = {}
    for n in names:
        if n == "easyocr":
            engines["EasyOCR (izin listesi)"] = EasyOCREngine()
        elif n == "easyocr_serbest":
            engines["EasyOCR (serbest)"] = EasyOCREngine(allowlist=None)
        elif n == "paddleocr":
            engines["PaddleOCR"] = PaddleOCREngine()
    return engines


def cer(pred: str, ref: str) -> float:
    """Karakter hata oranı = Levenshtein mesafesi / referans uzunluğu."""
    d = list(range(len(ref) + 1))
    for i, p in enumerate(pred, 1):
        prev, d[0] = d[0], i
        for j, r in enumerate(ref, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (p != r))
    return d[len(ref)] / max(len(ref), 1)


def load_samples():
    gt = pd.read_csv(OCR_GT_CSV, dtype=str)
    gt = gt[gt["durum"] == "ok"]
    samples, cache = [], {}
    for r in gt.itertuples():
        if r.goruntu not in cache:
            cache[r.goruntu] = cv2.imread(str(DATASET_DIR / "images" / "test" / r.goruntu))
        img = cache[r.goruntu]
        labels = read_yolo_labels(DATASET_DIR / "labels" / "test" / (r.goruntu.rsplit(".", 1)[0] + ".txt"))
        h, w = img.shape[:2]
        samples.append({"id": f"{r.goruntu}#{r.kutu}", "img": img, "metin": r.metin,
                        "box": yolo_to_xyxy(labels[int(r.kutu)], w, h)})
    return samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", default="easyocr,easyocr_serbest,paddleocr")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    samples = load_samples()
    print(f"Etiketli plaka sayısı: {len(samples)}")
    save_step_examples(samples)
    engines = make_engines(args.engines.split(","))

    rows, preds = [], {}
    for eng_name, eng in engines.items():
        for pipe_name, pad, steps in PIPELINES:
            ok_raw = ok_fix = valid = 0
            cers, times, pp = [], [], []
            for s in samples:
                crop = crop_plate(s["img"], s["box"], pad)
                t0 = time.perf_counter()
                text, _ = join_tokens(eng.read(apply_steps(crop, steps)))
                times.append((time.perf_counter() - t0) * 1000)
                raw = normalize(text)
                parsed = parse_plate(text)
                ok_raw += raw == s["metin"]
                ok_fix += parsed.compact == s["metin"]
                valid += parsed.valid
                cers.append(cer(parsed.compact, s["metin"]))
                pp.append((s["id"], s["metin"], raw, parsed.compact))
            n = len(samples)
            rows.append({"motor": eng_name, "hat": pipe_name,
                         "dogruluk_ham": ok_raw / n, "dogruluk_duzeltmeli": ok_fix / n,
                         "CER": float(np.mean(cers)), "format_gecerli": valid / n,
                         "ms_plaka": float(np.mean(times))})
            preds[(eng_name, pipe_name)] = pp
            print(rows[-1])

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "ablation.csv", index=False, encoding="utf-8-sig")
    plot(df)
    for eng_name in engines:
        sub = df[df["motor"] == eng_name]  # eşitlikte en basit (listede ilk) hat
        best = sub.loc[sub["dogruluk_duzeltmeli"].idxmax(), "hat"]
        errs = [p for p in preds[(eng_name, best)] if p[3] != p[1]]
        tag = eng_name.split()[0].lower() + ("_serbest" if "serbest" in eng_name else "")
        pd.DataFrame(errs, columns=["plaka", "dogru", "ocr_ham", "duzeltilmis"]).to_csv(
            OUT / f"hatalar_{tag}.csv", index=False, encoding="utf-8-sig")
        print(f"{eng_name}: en iyi hat '{best}', {len(errs)} hatalı okuma")
    print(df.pivot(index="hat", columns="motor", values="dogruluk_duzeltmeli").round(3))


def plot(df):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    for ax, col, title in [(axes[0], "dogruluk_ham", "Ham OCR"),
                           (axes[1], "dogruluk_duzeltmeli", "Format düzeltmeli")]:
        piv = df.pivot(index="hat", columns="motor", values=col)
        piv.plot.barh(ax=ax, width=0.8, legend=False)
        ax.set_title(f"Plaka doğruluğu - {title}")
        ax.set_xlim(0, 1)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "ablation.png", dpi=200)


def save_step_examples(samples, n=4):
    """Rapor için: birkaç plakada her adımın çıktısını yan yana gösterir."""
    chain = [("Kesit", 0.1, []), ("Boyut", 0.1, ["resize"]),
             ("Gri+CLAHE", 0.1, ["resize", "gray", "clahe"]), ("Bilateral", 0.1, BASE),
             ("Otsu", 0.1, BASE + ["otsu"]), ("Adaptif", 0.1, BASE + ["adaptive"]),
             ("Eğiklik", 0.1, ["deskew"] + BASE)]
    picks = samples[:: max(1, len(samples) // n)][:n]
    fig, axes = plt.subplots(len(picks), len(chain), figsize=(2.6 * len(chain), 1.2 * len(picks)))
    axes = np.atleast_2d(axes)
    for r, s in enumerate(picks):
        for c, (title, pad, steps) in enumerate(chain):
            im = apply_steps(crop_plate(s["img"], s["box"], pad), steps)
            ax = axes[r, c]
            ax.imshow(im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2RGB), cmap="gray")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "adimlar_ornek.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
