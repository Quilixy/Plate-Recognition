"""Ham veriyi sabit tohumla %70 eğitim / %15 doğrulama / %15 test olarak böler.

Geçen yılki sürümden farkları:
  * Sabit tohum (SEED=42): her çalıştırmada aynı bölme oluşur.
  * Hedef klasör her çalıştırmada temizlenir: eski kopyalar karışmaz.
  * Birebir aynı veya çok benzer görüntüler (md5 + dHash) aynı alt kümeye konur:
    aynı fotoğraf hem eğitimde hem testte olamaz (veri sızıntısı önlenir).
  * Genişliği veya yüksekliği ~0 olan bozuk etiket kutuları atılır.
  * Ayrı bir test kümesi vardır: model seçimi doğrulamada, raporlanan
    sonuçlar ise modelin hiç görmediği testte ölçülür.

Kullanım:  python split_dataset.py [--src archive]
"""
import argparse
import csv
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from plate.config import DATA_YAML, DATASET_DIR, RAW_DIR, ROOT, SEED
from plate.dataset_utils import find_pairs, near_duplicate_groups, read_yolo_labels, write_yolo_labels

RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
# Kaggle etiketlerinde genişliği veya yüksekliği ~0 olan (yanlış tıklama) birkaç kutu var;
# bunlar hiçbir modelin bulamayacağı sahte plakalar olarak sonuçları bozar.
MIN_BOX = 0.003  # görüntü boyutuna oranla en küçük kenar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=RAW_DIR, help="Kaggle verisinin açıldığı klasör")
    args = ap.parse_args()

    pairs, missing = find_pairs(args.src)
    if not pairs:
        raise SystemExit(f"{args.src} altında etiketli görüntü bulunamadı. "
                         "Kaggle verisini bu klasöre açın.")
    print(f"Etiketli görüntü: {len(pairs)}  |  etiketi olmayan (atlandı): {len(missing)}")

    groups = near_duplicate_groups([img for img, _ in pairs])
    by_group = defaultdict(list)
    for (img, lbl), g in zip(pairs, groups):
        by_group[g].append((img, lbl))
    dup_groups = sum(1 for v in by_group.values() if len(v) > 1)
    print(f"Kopya/çok benzer görüntü grubu: {dup_groups} "
          f"({sum(len(v) for v in by_group.values() if len(v) > 1)} görüntü)")

    keys = sorted(by_group)
    random.Random(SEED).shuffle(keys)
    n = len(pairs)
    split_of, count = {}, Counter()
    for k in keys:  # grupları sırayla, hedef orana ulaşana kadar doldur
        size = len(by_group[k])
        if count["train"] + size <= RATIOS["train"] * n:
            s = "train"
        elif count["val"] + size <= RATIOS["val"] * n:
            s = "val"
        else:
            s = "test"
        split_of[k] = s
        count[s] += size

    for sub in ("images", "labels"):
        shutil.rmtree(DATASET_DIR / sub, ignore_errors=True)
        for s in RATIOS:
            (DATASET_DIR / sub / s).mkdir(parents=True, exist_ok=True)

    manifest = ROOT / "data" / "split_manifest.csv"
    manifest.parent.mkdir(exist_ok=True)
    boxes, dropped = Counter(), []
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dosya", "alt_kume", "grup"])
        for k in keys:
            s = split_of[k]
            for img, lbl in by_group[k]:
                name = img.name if img.suffix.lower() == ".jpg" else img.stem + img.suffix.lower()
                shutil.copy2(img, DATASET_DIR / "images" / s / name)
                rows = read_yolo_labels(lbl)
                good = [r for r in rows if r[3] >= MIN_BOX and r[4] >= MIN_BOX]
                for r in rows:
                    if r not in good:
                        dropped.append((img.name, r))
                write_yolo_labels(DATASET_DIR / "labels" / s / (Path(name).stem + ".txt"), good)
                boxes[s] += len(good)
                w.writerow([name, s, k])

    DATA_YAML.write_text(
        f"path: {DATASET_DIR.as_posix()}\n"
        "train: images/train\nval: images/val\ntest: images/test\n\n"
        "nc: 1\nnames: ['plate']\n", encoding="utf-8")

    if dropped:
        print(f"Bozuk (genişliği/yüksekliği ~0) kutu atıldı: {len(dropped)}")
        for name, r in dropped:
            print(f"    {name}: {r}")
    for s in RATIOS:
        print(f"  {s:5s}: {count[s]:5d} görüntü ({count[s] / n:.1%}), {boxes[s]} plaka kutusu")
    print(f"Yazıldı: {DATA_YAML}  ve  {manifest}")
    print("Kontrol için:  python check_leakage.py")


if __name__ == "__main__":
    main()
