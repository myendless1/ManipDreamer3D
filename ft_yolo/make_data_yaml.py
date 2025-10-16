#!/usr/bin/env python3
"""
Generate a YOLOv8-compatible data.yaml for the dataset at ft_yolo/data/dataset.

It scans label files to determine the number of classes, and writes a YAML with
absolute paths to the train and val image directories and a simple names list.

Usage:
  python ft_yolo/make_data_yaml.py
  python ft_yolo/make_data_yaml.py --labels ft_yolo/data/dataset/labels --images ft_yolo/data/dataset/images --out ft_yolo/data/dataset/data.yaml
"""
from pathlib import Path
import argparse
import yaml
import sys


def find_max_class(labels_root: Path):
    max_cls = -1
    if not labels_root.exists():
        raise FileNotFoundError(f"Labels directory does not exist: {labels_root}")
    for p in labels_root.rglob('*.txt'):
        try:
            text = p.read_text().strip()
        except Exception:
            continue
        if not text:
            continue
        for line in text.splitlines():
            parts = line.split()
            if not parts:
                continue
            try:
                cls = int(parts[0])
            except Exception:
                continue
            if cls > max_cls:
                max_cls = cls
    return max_cls


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--labels', type=Path, default=Path('ft_yolo/data/dataset/labels'))
    p.add_argument('--images', type=Path, default=Path('ft_yolo/data/dataset/images'))
    p.add_argument('--out', type=Path, default=Path('ft_yolo/data/dataset/data.yaml'))
    args = p.parse_args(argv)

    labels = args.labels
    images = args.images
    out = args.out

    if not labels.exists():
        print(f"Labels folder not found: {labels}")
        return 2
    # Determine train/val image dirs
    train_img = images / 'train'
    val_img = images / 'val'
    if not train_img.exists():
        print(f"Warning: train images folder not found: {train_img}")
    if not val_img.exists():
        print(f"Warning: val images folder not found: {val_img}")

    # Determine classes by scanning labels
    max_cls = find_max_class(labels)
    if max_cls < 0:
        print('No class labels found in label files; defaulting to 1 class named "0"')
        nc = 1
        names = {0: 'class0'}
    else:
        nc = max_cls + 1
        names = {i: f'class{i}' for i in range(nc)}

    data = {
        'train': str(train_img.resolve()),
        'val': str(val_img.resolve()),
        'nc': nc,
        'names': names,
    }

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(data, sort_keys=False))
    print(f'Wrote data yaml to: {out}')
    print('Summary:')
    print(f'  train: {data["train"]}')
    print(f'  val:   {data["val"]}')
    print(f'  nc:    {nc}')
    print(f'  names: {list(names.values())[:10]}{"..." if len(names)>10 else ""}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
