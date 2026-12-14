"""Veri seti yardımcıları: görüntü-etiket eşleştirme, kopya tespiti, YOLO etiket okuma."""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def find_pairs(raw_dir: Path) -> tuple[list[tuple[Path, Path]], list[Path]]:
    """raw_dir altındaki tüm görüntüleri aynı isimli .txt etiketleriyle eşleştirir.
    Etiket, görüntünün yanında ya da herhangi bir alt klasörde olabilir."""
    labels = {p.stem: p for p in raw_dir.rglob("*.txt") if p.name.lower() != "classes.txt"}
    pairs, missing = [], []
    for img in sorted(p for p in raw_dir.rglob("*") if p.suffix.lower() in IMG_EXTS):
        lbl = labels.get(img.stem)
        (pairs.append((img, lbl)) if lbl else missing.append(img))
    return pairs, missing


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def dhash(path: Path, size: int = 8) -> int:
    """Fark (difference) hash: yeniden boyutlandırma/sıkıştırmaya dayanıklı görsel parmak izi."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    small = cv2.resize(img, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def near_duplicate_groups(paths: list[Path], max_dist: int = 4) -> list[int]:
    """Birebir aynı (md5) veya görsel olarak çok benzer (dHash) görüntüleri aynı gruba koyar.
    Her görüntü için grup numarası döner (union-find)."""
    n = len(paths)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        parent[find(i)] = find(j)

    seen = {}
    for i, p in enumerate(paths):
        h = md5(p)
        if h in seen:
            union(i, seen[h])
        seen[h] = i

    hashes = np.array([dhash(p) for p in paths], dtype=np.uint64)
    for i in range(n - 1):
        x = np.bitwise_xor(hashes[i + 1:], hashes[i])
        dist = np.bitwise_count(x) if hasattr(np, "bitwise_count") else \
            np.array([bin(int(v)).count("1") for v in x])
        for j in np.nonzero(dist <= max_dist)[0]:
            union(i, i + 1 + int(j))
    return [find(i) for i in range(n)]


def read_yolo_labels(path: Path) -> list[tuple[int, float, float, float, float]]:
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 5:
                rows.append((int(float(parts[0])), *map(float, parts[1:5])))
    return rows


def write_yolo_labels(path: Path, rows) -> None:
    path.write_text("".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in rows))


def yolo_to_xyxy(row, w: int, h: int) -> tuple[int, int, int, int]:
    _, xc, yc, bw, bh = row
    return (int((xc - bw / 2) * w), int((yc - bh / 2) * h),
            int((xc + bw / 2) * w), int((yc + bh / 2) * h))
