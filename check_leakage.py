"""Eğitim, doğrulama ve test kümeleri arasında veri sızıntısı olup olmadığını kontrol eder.

Üç kontrol yapılır:
  1. Aynı dosya adı birden fazla kümede mi?
  2. Birebir aynı içerik (md5) farklı kümelerde mi?
  3. Görsel olarak çok benzer görüntü (dHash, Hamming <= 4) farklı kümelerde mi?

Kullanım:  python check_leakage.py
"""
import sys
from itertools import combinations

from plate.config import DATASET_DIR
from plate.dataset_utils import IMG_EXTS, near_duplicate_groups

SPLITS = ["train", "val", "test"]


def main():
    files = {s: sorted(p for p in (DATASET_DIR / "images" / s).glob("*")
                       if p.suffix.lower() in IMG_EXTS) for s in SPLITS}
    for s in SPLITS:
        print(f"{s:5s}: {len(files[s])} görüntü")

    problems = 0
    names = {s: {p.stem for p in files[s]} for s in SPLITS}
    for a, b in combinations(SPLITS, 2):
        common = names[a] & names[b]
        if common:
            problems += len(common)
            print(f"[SIZINTI] {a} ve {b} kümelerinde aynı isimli {len(common)} dosya, "
                  f"örn: {sorted(common)[:5]}")

    all_paths = [p for s in SPLITS for p in files[s]]
    split_of = {p: s for s in SPLITS for p in files[s]}
    groups = near_duplicate_groups(all_paths)
    members = {}
    for p, g in zip(all_paths, groups):
        members.setdefault(g, []).append(p)
    for g, ps in members.items():
        if len({split_of[p] for p in ps}) > 1:
            problems += 1
            print("[SIZINTI] Aynı/çok benzer görüntüler farklı kümelerde: " +
                  ", ".join(f"{p.name}({split_of[p]})" for p in ps))

    if problems:
        print(f"\nToplam {problems} sızıntı bulundu. split_dataset.py'yi yeniden çalıştırın.")
        sys.exit(1)
    print("\nSızıntı bulunmadı: kümeler birbirinden bağımsız.")


if __name__ == "__main__":
    main()
