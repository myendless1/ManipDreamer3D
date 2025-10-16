#!/usr/bin/env python3
"""
Copy PNG images referenced by YOLO-style label files from a source folder
(`ft_yolo/data/real_flattened`) into a dataset structure under a target
dataset directory. The script matches label filenames (without extension)
to PNG filenames (with .png) and copies them into corresponding
images/train, images/val, images/raw directories.

Usage examples:
  python ft_yolo/copy_images_from_real_flattened.py 
  python ft_yolo/copy_images_from_real_flattened.py --labels ft_yolo/data/dataset/labels --src ft_yolo/data/real_flattened --dst dataset

The script is idempotent and will skip files that already exist at the
destination. It prints a short summary at the end.
"""
import argparse
from pathlib import Path
import shutil
import sys


def gather_label_basenames(labels_dir: Path):
    """Return set of basenames (no extension) for all .txt files under labels_dir recursively."""
    basenames = set()
    if not labels_dir.exists():
        raise FileNotFoundError(f"Labels directory not found: {labels_dir}")
    for p in labels_dir.rglob('*.txt'):
        basenames.add(p.stem)
    return basenames


def copy_images(basenames, src_dir: Path, dst_images_dir: Path):
    """Copy PNGs matching basenames from src_dir into dst_images_dir.

    Returns a tuple: (copied_count, missing_files_list, skipped_count)
    """
    copied = 0
    skipped = 0
    missing = []
    dst_images_dir.mkdir(parents=True, exist_ok=True)

    for name in sorted(basenames):
        src_png = src_dir / f"{name}.png"
        if not src_png.exists():
            missing.append(str(src_png))
            continue
        dst_png = dst_images_dir / src_png.name
        if dst_png.exists():
            skipped += 1
            continue
        shutil.copy2(src_png, dst_png)
        copied += 1

    return copied, missing, skipped


def main(argv=None):
    parser = argparse.ArgumentParser(description="Copy images referenced by label files into dataset images folders")
    parser.add_argument('--labels', '-l', type=Path, default=Path('ft_yolo/data/dataset/labels'),
                        help='Root labels directory (contains train/val/raw)')
    parser.add_argument('--src', '-s', type=Path, default=Path('ft_yolo/data/real_flattened'),
                        help='Source directory that contains the flattened PNGs')
    parser.add_argument('--dst', '-d', type=Path, default=Path('ft_yolo/data/dataset'),
                        help='Target dataset root directory (will create images/train images/val images/raw)')
    parser.add_argument('--dry-run', action='store_true', help='Do not actually copy, just show what would be done')

    args = parser.parse_args(argv)

    labels_root: Path = args.labels
    src_root: Path = args.src
    dst_root: Path = args.dst

    if not src_root.exists():
        print(f"Source directory does not exist: {src_root}")
        return 2

    # Expect labels to have subfolders like train, val, raw. If not, treat top-level as one set.
    subfolders = [p for p in labels_root.iterdir() if p.is_dir()] if labels_root.exists() else []
    if not subfolders:
        # no subfolders, use labels_root itself
        subfolders = [labels_root]

    total_copied = 0
    total_skipped = 0
    total_missing = []

    for sub in subfolders:
        try:
            basenames = gather_label_basenames(sub)
        except FileNotFoundError:
            print(f"Skipping missing labels folder: {sub}")
            continue

        # determine corresponding images subfolder under dst_root/images/<name>
        dst_images_dir = dst_root / 'images' / sub.name

        print(f"Processing labels in: {sub} -> will place images into: {dst_images_dir} (count={len(basenames)})")

        if args.dry_run:
            # list missing quickly without copying
            missing = [str(src_root / f"{name}.png") for name in sorted(basenames) if not (src_root / f"{name}.png").exists()]
            skipped = sum(1 for name in basenames if (dst_images_dir / f"{name}.png").exists())
            print(f"  dry-run: would copy {len(basenames)-len(missing)-skipped} new, skip {skipped}, missing {len(missing)}")
            if missing:
                print("  missing examples (first 10):")
                for m in missing[:10]:
                    print("   ", m)
            total_missing.extend(missing)
            total_skipped += skipped
            continue

        copied, missing, skipped = copy_images(basenames, src_root, dst_images_dir)
        total_copied += copied
        total_skipped += skipped
        total_missing.extend(missing)

        print(f"  done: copied={copied}, skipped={skipped}, missing={len(missing)}")

    print("\nSummary:")
    print(f"  total copied: {total_copied}")
    print(f"  total skipped (already existed): {total_skipped}")
    print(f"  total missing in source: {len(total_missing)}")
    if total_missing:
        print("  missing examples (first 20):")
        for m in total_missing[:20]:
            print("   ", m)

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
