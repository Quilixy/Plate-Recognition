"""OCR doğruluğunu ölçmek için test kümesindeki plaka metinlerini etiketleme aracı.

Kaggle verisinde sadece kutu (konum) etiketi var, plakada ne yazdığı yok.
Bu araç test kümesindeki her plaka kutusunu kesip tarayıcıda gösterir;
kutuya EasyOCR'ın tahmini önceden yazılır, siz doğrusunu yazıp kaydedersiniz.
Sonuç data/ocr_gt.csv dosyasına yazılır ve her kayıttan sonra saklanır;
araç kapatılıp açılırsa kaldığı yerden devam eder.

Önerilen: ekipteki üç kişi listeyi bölüşebilir (--start / --end).

Kullanım:
  python label_plates.py                    # http://127.0.0.1:7861
  python label_plates.py --start 0 --end 100
  python label_plates.py --no-suggest       # OCR önerisi olmadan (daha hızlı açılır)
"""
import argparse
import csv

import cv2
import gradio as gr

from plate.config import DATASET_DIR, OCR_CROPS_DIR, OCR_GT_CSV
from plate.dataset_utils import IMG_EXTS, read_yolo_labels, yolo_to_xyxy
from plate.plate_format import normalize, parse_plate
from plate.preprocess import crop_plate

FIELDS = ["goruntu", "kutu", "metin", "durum", "oneri"]


def collect_items():
    items = []
    for img_p in sorted(p for p in (DATASET_DIR / "images" / "test").glob("*")
                        if p.suffix.lower() in IMG_EXTS):
        labels = read_yolo_labels(DATASET_DIR / "labels" / "test" / (img_p.stem + ".txt"))
        items += [(img_p, i, row) for i, row in enumerate(labels)]
    return items


def load_gt():
    if not OCR_GT_CSV.exists():
        return {}
    with open(OCR_GT_CSV, encoding="utf-8") as f:
        return {(r["goruntu"], int(r["kutu"])): r for r in csv.DictReader(f)}


def save_gt(gt):
    OCR_GT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OCR_GT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        for key in sorted(gt):
            w.writerow(gt[key])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int)
    ap.add_argument("--no-suggest", action="store_true")
    ap.add_argument("--port", type=int, default=7861)
    args = ap.parse_args()

    items = collect_items()[args.start:args.end]
    if not items:
        raise SystemExit("Test kümesinde plaka yok. Önce split_dataset.py çalıştırın.")
    gt = load_gt()
    OCR_CROPS_DIR.mkdir(parents=True, exist_ok=True)
    engine = None
    if not args.no_suggest:
        from plate.ocr import EasyOCREngine, join_tokens
        engine = EasyOCREngine()

    def crop_of(idx):
        img_p, i, row = items[idx]
        out = OCR_CROPS_DIR / f"{img_p.stem}_{i}.png"
        if not out.exists():
            img = cv2.imread(str(img_p))
            h, w = img.shape[:2]
            cv2.imwrite(str(out), crop_plate(img, yolo_to_xyxy(row, w, h), 0.1))
        return out

    def suggestion(idx):
        img_p, i, _ = items[idx]
        rec = gt.get((img_p.name, i))
        if rec:
            return rec["metin"] or rec["oneri"]
        if engine is None:
            return ""
        text, _ = join_tokens(engine.read(cv2.imread(str(crop_of(idx)))))
        return parse_plate(text).compact

    def first_unlabeled():
        for k, (img_p, i, _) in enumerate(items):
            if (img_p.name, i) not in gt:
                return k
        return len(items) - 1

    def show(idx):
        idx = max(0, min(idx, len(items) - 1))
        img_p, i, _ = items[idx]
        done = sum((p.name, j) in gt for p, j, _ in items)
        rec = gt.get((img_p.name, i))
        state = f" — kayıtlı: {rec['durum']}" if rec else ""
        info = f"**{idx + 1} / {len(items)}**  ({done} etiketli)  |  {img_p.name} kutu {i}{state}"
        return idx, str(crop_of(idx)), suggestion(idx), info, ""

    def save(idx, text, status):
        img_p, i, _ = items[idx]
        compact = normalize(text)
        warn = ""
        if status == "ok" and not parse_plate(compact, correct=False).valid:
            warn = f"⚠ '{compact}' Türk plaka formatına uymuyor, yine de kaydedildi."
        gt[(img_p.name, i)] = {"goruntu": img_p.name, "kutu": i,
                               "metin": compact if status == "ok" else "",
                               "durum": status, "oneri": suggestion(idx)}
        save_gt(gt)
        out = show(idx + 1)
        return (*out[:4], warn)

    with gr.Blocks(title="Plaka metni etiketleme") as demo:
        gr.Markdown("### Plaka metni etiketleme\nPlakada yazanı **boşluksuz** yazın "
                    "(örn. `34ABC123`). Okunamayan / kesik plakalar için **Okunamaz**.")
        idx = gr.State(0)
        info = gr.Markdown()
        img = gr.Image(height=220, interactive=False)
        text = gr.Textbox(label="Plaka metni", autofocus=True)
        warn = gr.Markdown()
        with gr.Row():
            back = gr.Button("◀ Geri")
            bad = gr.Button("Okunamaz")
            ok = gr.Button("Kaydet ve sonraki ▶", variant="primary")
        outs = [idx, img, text, info, warn]
        demo.load(lambda: show(first_unlabeled()), None, outs)
        ok.click(lambda i, t: save(i, t, "ok"), [idx, text], outs)
        text.submit(lambda i, t: save(i, t, "ok"), [idx, text], outs)
        bad.click(lambda i, t: save(i, t, "okunamaz"), [idx, text], outs)
        back.click(lambda i: show(i - 1), [idx], outs)
    demo.launch(server_port=args.port, inbrowser=True)


if __name__ == "__main__":
    main()
