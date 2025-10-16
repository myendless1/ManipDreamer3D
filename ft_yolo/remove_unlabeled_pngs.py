"""Remove PNGs in data/dataset/images/raw that have no corresponding label in data/dataset/labels/raw.

By default files are moved to a timestamped backup directory under
data/dataset/images/unlabeled_backup_<timestamp>. Use --delete to permanently
unlink files. Use --dry-run to only print actions. Confirmation is required
unless --yes is passed.
"""

from __future__ import annotations

import argparse
import datetime
import shutil
from pathlib import Path
from typing import List


def find_unlabeled(images_raw: Path, labels_raw: Path) -> List[Path]:
    pngs = sorted(images_raw.glob("*.png"))
    unlabeled: List[Path] = []
    for p in pngs:
        lbl = labels_raw / (p.stem + ".txt")
        if not lbl.exists():
            unlabeled.append(p)
    return unlabeled


def main() -> None:
    parser = argparse.ArgumentParser(description="Remove or move unlabeled PNGs from dataset images/raw")
    parser.add_argument("--delete", action="store_true", help="Permanently delete unlabeled PNGs instead of moving to backup")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be done without making changes")
    parser.add_argument("--yes", action="store_true", help="Skip confirmation prompt")
    parser.add_argument("--images-dir", type=Path, default=None, help="Override images/raw path")
    parser.add_argument("--labels-dir", type=Path, default=None, help="Override labels/raw path")
    args = parser.parse_args()

    base = Path(__file__).resolve().parent / "data" / "dataset"
    images_raw = args.images_dir or (base / "images" / "raw")
    labels_raw = args.labels_dir or (base / "labels" / "raw")

    if not images_raw.exists():
        print(f"Images directory not found: {images_raw}")
        return
    if not labels_raw.exists():
        print(f"Labels directory not found: {labels_raw}")
        return

    unlabeled = find_unlabeled(images_raw, labels_raw)
    if not unlabeled:
        print("No unlabeled PNGs found.")
        return

    print(f"Found {len(unlabeled)} unlabeled PNG(s) in: {images_raw}")
    for p in unlabeled:
        print(" -", p.name)

    if not args.yes:
        ans = input("Proceed with action? [y/N]: ").strip().lower()
        if ans not in ("y", "yes"):
            print("Aborted.")
            return

    if args.delete:
        # Permanently delete
        for p in unlabeled:
            if args.dry_run:
                print(f"DELETE: {p}")
            else:
                try:
                    p.unlink()
                    print(f"Deleted: {p}")
                except Exception as e:
                    print(f"Failed to delete {p}: {e}")
    else:
        # Move to backup directory
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_dir = base / "images" / f"unlabeled_backup_{timestamp}"
        if not args.dry_run:
            backup_dir.mkdir(parents=True, exist_ok=False)
        print(f"Moving unlabeled PNGs to: {backup_dir}")
        for p in unlabeled:
            dst = backup_dir / p.name
            if args.dry_run:
                print(f"MOVE: {p} -> {dst}")
            else:
                try:
                    shutil.move(str(p), str(dst))
                    print(f"Moved: {p} -> {dst}")
                except Exception as e:
                    print(f"Failed to move {p}: {e}")


if __name__ == "__main__":
    main()
