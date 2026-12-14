"""Dayanıklılık testi için görüntü bozulmaları.

Her bozulmanın 3 şiddet seviyesi vardır. Döndürme dışındakiler kutuların
yerini değiştirmez; döndürmede YOLO etiketleri de aynı açıyla dönüştürülür.
"""
from __future__ import annotations

import cv2
import numpy as np

# bozulma adı -> 3 şiddet seviyesinin parametresi
LEVELS = {
    "gauss_gurultu": [10, 25, 50],      # gürültü std (0-255)
    "gauss_bulaniklik": [5, 11, 21],    # çekirdek boyutu
    "hareket_bulanikligi": [7, 15, 25], # çekirdek uzunluğu (yatay)
    "dusuk_isik": [0.5, 0.3, 0.15],     # parlaklık çarpanı (+ gamma)
    "jpeg_sikistirma": [30, 15, 5],     # JPEG kalitesi
    "dondurme": [10, 20, 30],           # derece
}


def gauss_gurultu(img, sigma, rng):
    noise = rng.normal(0, sigma, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def gauss_bulaniklik(img, k, rng=None):
    return cv2.GaussianBlur(img, (k, k), 0)


def hareket_bulanikligi(img, k, rng=None):
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1.0 / k
    return cv2.filter2D(img, -1, kernel)


def dusuk_isik(img, factor, rng=None):
    # Gece benzeri: karartma + gamma ile koyu tonları daha da bastırma
    x = (img.astype(np.float32) / 255.0) ** 1.5 * factor
    return np.clip(x * 255, 0, 255).astype(np.uint8)


def jpeg_sikistirma(img, quality, rng=None):
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def rotate_with_labels(img, angle, labels):
    """Görüntüyü merkez etrafında döndürür; YOLO kutularının köşelerini de döndürüp
    yeni kapsayıcı kutuyu hesaplar. labels: [(cls, xc, yc, w, h), ...] normalize."""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    out = cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_CONSTANT)
    new = []
    for cls, xc, yc, bw, bh in labels:
        x1, y1 = (xc - bw / 2) * w, (yc - bh / 2) * h
        x2, y2 = (xc + bw / 2) * w, (yc + bh / 2) * h
        pts = np.array([[x1, y1, 1], [x2, y1, 1], [x2, y2, 1], [x1, y2, 1]])
        r = pts @ m.T
        nx1, ny1 = np.clip(r.min(0), 0, [w, h])
        nx2, ny2 = np.clip(r.max(0), 0, [w, h])
        if nx2 - nx1 < 2 or ny2 - ny1 < 2:
            continue  # plaka görüntü dışına çıktı
        new.append((cls, (nx1 + nx2) / 2 / w, (ny1 + ny2) / 2 / h,
                    (nx2 - nx1) / w, (ny2 - ny1) / h))
    return out, new


def apply(name: str, level: int, img: np.ndarray, labels, rng):
    """level: 1, 2 veya 3. (bozulmuş_görüntü, etiketler) döndürür."""
    p = LEVELS[name][level - 1]
    if name == "dondurme":
        return rotate_with_labels(img, p, labels)
    fn = {"gauss_gurultu": gauss_gurultu, "gauss_bulaniklik": gauss_bulaniklik,
          "hareket_bulanikligi": hareket_bulanikligi, "dusuk_isik": dusuk_isik,
          "jpeg_sikistirma": jpeg_sikistirma}[name]
    return fn(img, p, rng), labels
