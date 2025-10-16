#!/usr/bin/env python3
"""split_raw.py

Split dataset labels/images in `labels/raw` and `images/raw` into train/val with a given ratio.
It copies matching image/label pairs into images/train, images/val and labels/train, labels/val.
If a label for an image does not exist, the image is skipped (useful to ensure only annotated images are used).

Usage:
  python split_raw.py --dataset_dir ft_yolo/data/dataset --val_frac 0.2 --seed 42
"""

import argparse
import random
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Split raw annotated dataset into train/val sets")
    parser.add_argument("--dataset_dir", type=str, default="ft_yolo/data/dataset")
    parser.add_argument("--val_frac", type=float, default=0.2, help="Fraction to use for validation")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    images_raw = dataset_dir / "images" / "raw"
    labels_raw = dataset_dir / "labels" / "raw"

    images_train = dataset_dir / "images" / "train"
    images_val = dataset_dir / "images" / "val"
    labels_train = dataset_dir / "labels" / "train"
    labels_val = dataset_dir / "labels" / "val"

    for p in (images_train, images_val, labels_train, labels_val):
        p.mkdir(parents=True, exist_ok=True)

    imgs = [p for p in images_raw.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}]
    imgs.sort()

    # Keep only images that have corresponding label .txt or .xml
    valid_imgs = []
    for img in imgs:
        stem = img.stem
        if (labels_raw / f"{stem}.txt").exists() or (labels_raw / f"{stem}.xml").exists():
            valid_imgs.append(img)

    random.seed(args.seed)
    random.shuffle(valid_imgs)

    n_val = int(len(valid_imgs) * args.val_frac)
    val_set = set(valid_imgs[:n_val])

    for img in valid_imgs:
        stem = img.stem
        if img in val_set:
            dst_img = images_val / img.name
            dst_label = labels_val / f"{stem}.txt"
        else:
            dst_img = images_train / img.name
            dst_label = labels_train / f"{stem}.txt"

        # copy image
        shutil.copy2(img, dst_img)

        # prefer .txt label, but if only xml exists, copy it (YOLO training expects .txt)
        txt = labels_raw / f"{stem}.txt"
        xml = labels_raw / f"{stem}.xml"
        if txt.exists():
            shutil.copy2(txt, dst_label)
        elif xml.exists():
            # copy xml as-is (user can convert later)
            shutil.copy2(xml, dst_label.with_suffix('.xml'))

    print(f"Split {len(valid_imgs)} annotated images into train={len(valid_imgs)-n_val}, val={n_val}")


if __name__ == "__main__":
    main()
