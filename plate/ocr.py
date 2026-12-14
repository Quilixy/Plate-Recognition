"""EasyOCR ve PaddleOCR için ortak arayüz.

Her iki motor da metin parçalarını (token) konumlarıyla birlikte döndürür.
`join_tokens` parçaları okuma sırasına koyar: önce satırlara ayırır (kare /
iki satırlı plakalar için), sonra her satırı soldan sağa birleştirir.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

ALNUM = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


@dataclass
class Token:
    text: str
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float


def join_tokens(tokens: list[Token], min_conf: float = 0.0) -> tuple[str, float]:
    """Parçaları satır satır, soldan sağa birleştirir. (metin, ortalama güven) döner."""
    toks = [t for t in tokens if t.conf >= min_conf and t.text.strip()]
    if not toks:
        return "", 0.0
    heights = np.median([t.y2 - t.y1 for t in toks])
    toks.sort(key=lambda t: (t.y1 + t.y2) / 2)
    lines, line_y = [[toks[0]]], (toks[0].y1 + toks[0].y2) / 2
    for t in toks[1:]:
        yc = (t.y1 + t.y2) / 2
        if yc - line_y > 0.5 * heights:
            lines.append([t])
            line_y = yc
        else:
            lines[-1].append(t)
    text = "".join(t.text for line in lines for t in sorted(line, key=lambda t: t.x1))
    return text, float(np.mean([t.conf for t in toks]))


class EasyOCREngine:
    name = "easyocr"

    def __init__(self, gpu: bool = True, allowlist: str | None = ALNUM):
        import easyocr

        self.reader = easyocr.Reader(["en"], gpu=gpu, verbose=False)
        self.allowlist = allowlist

    def read(self, img: np.ndarray) -> list[Token]:
        out = self.reader.readtext(img, paragraph=False, allowlist=self.allowlist)
        tokens = []
        for poly, text, conf in out:
            xs, ys = [p[0] for p in poly], [p[1] for p in poly]
            tokens.append(Token(text, float(conf), min(xs), min(ys), max(xs), max(ys)))
        return tokens


class PaddleOCREngine:
    name = "paddleocr"

    def __init__(self, gpu: bool = False):
        from paddleocr import PaddleOCR

        self.ocr = PaddleOCR(
            lang="en",
            device="gpu" if gpu else "cpu",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            # Paddle 3.x Windows CPU'da oneDNN ile "ConvertPirAttribute2RuntimeAttribute" hatası veriyor
            enable_mkldnn=False,
        )

    def read(self, img: np.ndarray) -> list[Token]:
        if img.ndim == 2:  # PaddleOCR 3 kanal bekler
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        result = self.ocr.predict(img)
        tokens = []
        for res in result or []:
            texts, scores = res["rec_texts"], res["rec_scores"]
            boxes = res.get("rec_boxes")
            if boxes is None or len(boxes) != len(texts):
                boxes = [(p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max())
                         for p in map(np.asarray, res["rec_polys"])]
            for text, score, b in zip(texts, scores, boxes):
                tokens.append(Token(text, float(score), *map(float, b[:4])))
        return tokens


def make_ocr(name: str, gpu: bool = True):
    if name == "easyocr":
        return EasyOCREngine(gpu=gpu)
    if name == "paddleocr":
        # paddlepaddle CPU sürümü kurulu; GPU için paddlepaddle-gpu gerekir
        return PaddleOCREngine(gpu=False)
    raise ValueError(f"Bilinmeyen OCR motoru: {name}")
