"""Rapor için şema çizimleri (veri gerektirmez):  python docs/make_figures.py"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)


def box(ax, x, y, w, h, title, lines, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=color, ec="#333333", lw=1.2))
    ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=10.5, weight="bold")
    ax.text(x + w / 2, y + h - 0.62, "\n".join(lines), ha="center", va="top", fontsize=8.6,
            linespacing=1.35)


def arrow(ax, x1, y1, x2, y2, text=None):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14,
                                 lw=1.3, color="#333333"))
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.12, text, ha="center", fontsize=8, style="italic")


def pipeline():
    fig, ax = plt.subplots(figsize=(11, 4.0))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.0)
    ax.axis("off")
    w, h, y = 1.95, 1.75, 2.15
    xs = [0.1, 2.3, 4.5, 6.7, 8.9]
    specs = [
        ("1. Girdi", ["Kamera / video", "veya görüntü", "(BGR kare)"], "#E8EEF7"),
        ("2. Tespit", ["YOLO11n (CNN)", "veya", "RT-DETR-L", "(Transformer)", "imgsz = 640"], "#DCE9D5"),
        ("3. Takip", ["ByteTrack", "(Kalman + iki", "aşamalı IoU", "eşleştirme)", "→ kimlik (ID)"], "#FFF2CC"),
        ("4. Ön işleme", ["%10 kenar payı", "boyut, gri, CLAHE", "bilateral, eşikleme", "Hough eğiklik /", "perspektif"], "#FCE4D6"),
        ("5. OCR", ["EasyOCR", "veya PaddleOCR", "satır sıralama"], "#EADCF0"),
    ]
    for x, (t, lines, c) in zip(xs, specs):
        box(ax, x, y, w, h, t, lines, c)
    for a, b in zip(xs[:-1], xs[1:]):
        arrow(ax, a + w, y + h / 2, b, y + h / 2)

    box(ax, 6.7, 0.1, 1.95, 1.6, "6. Format", ["İl kodu + harf", "+ rakam kuralı", "O↔0, I↔1, B↔8"], "#E2EFDA")
    box(ax, 4.5, 0.1, 1.95, 1.6, "7. Oylama", ["Kimlik başına", "en az 2 aynı", "geçerli okuma"], "#DDEBF7")
    box(ax, 2.3, 0.1, 1.95, 1.6, "8. Çıktı", ["Ekran (yeşil kutu)", "CSV kaydı", "Web arayüzü"], "#F2F2F2")
    arrow(ax, 8.9 + w / 2, y, 6.7 + 1.95, 0.9)
    arrow(ax, 6.7, 0.9, 4.5 + 1.95, 0.9)
    arrow(ax, 4.5, 0.9, 2.3 + 1.95, 0.9)
    ax.text(0.15, 0.55, "OCR her izlenen plaka\niçin N karede bir\nçalışır (varsayılan N=5)",
            fontsize=8.3, va="center", color="#444444")
    fig.tight_layout()
    fig.savefig(OUT / "sekil_is_akisi.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    pipeline()
    print("Kaydedildi:", OUT)
