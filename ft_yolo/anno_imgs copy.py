"""
Simple image annotator that opens all PNGs in data/real_flattened and
lets the user draw multiple bounding boxes per image using a Tkinter window.

Behavior:
- If a label file already exists at data/dataset/labels/raw/<stem>.txt, the image is skipped.
- For each unlabeled image, a window opens. Draw boxes by click-dragging the left mouse
  button. Draw multiple boxes. Controls are displayed in the terminal and window title.
- Keys:
  S - save labels and copy image into dataset/images/raw
  D - delete last box
  C - clear all boxes
  N - skip this image without saving
  Q - quit entirely

Saved format: YOLO single-class (class 0) one object per line:
  0 <cx> <cy> <w> <h>
normalized to [0,1]

This script requires Pillow (PIL) and Tkinter (usually available on Windows).
"""

from __future__ import annotations

import os
import shutil
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

try:
    from PIL import Image, ImageTk
except Exception:
    print("Pillow is required. Please install with: pip install pillow")
    raise

try:
    import tkinter as tk
except Exception:
    print("Tkinter is required and usually comes with Python on Windows.")
    raise


@dataclass
class Box:
    x1: int
    y1: int
    x2: int
    y2: int

    def normalized(self, img_w: int, img_h: int) -> Tuple[float, float, float, float]:
        # Convert to cx, cy, w, h normalized in [0,1]
        x_min = min(self.x1, self.x2)
        x_max = max(self.x1, self.x2)
        y_min = min(self.y1, self.y2)
        y_max = max(self.y1, self.y2)
        w = x_max - x_min
        h = y_max - y_min
        cx = x_min + w / 2.0
        cy = y_min + h / 2.0
        return (cx / img_w, cy / img_h, w / img_w, h / img_h)


class Annotator:
    def __init__(self, image_path: Path, save_image_to: Path, save_label_to: Path):
        self.image_path = image_path
        self.save_image_to = save_image_to
        self.save_label_to = save_label_to
        self.img = Image.open(image_path).convert("RGB")
        self.orig_w, self.orig_h = self.img.size

        # display size limit to fit typical screens
        max_display_w = 1200
        max_display_h = 800
        self.scale = min(1.0, max_display_w / self.orig_w, max_display_h / self.orig_h)
        disp_w = int(self.orig_w * self.scale)
        disp_h = int(self.orig_h * self.scale)

        self.disp_img = self.img.resize((disp_w, disp_h), Image.Resampling.LANCZOS)

        self.root = tk.Tk()
        self.root.title(f"Annotator - {image_path.name} - S:save D:del C:clear N:skip Q:quit")

        self.canvas = tk.Canvas(self.root, width=disp_w, height=disp_h)
        self.canvas.pack()

        self.tkimg = ImageTk.PhotoImage(self.disp_img)
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.tkimg)

        self.boxes: List[Box] = []
        self.rect_items: List[int] = []

        self._start_x = None
        self._start_y = None
        self._current_rect = None

        # Bind events
        self.canvas.bind("<ButtonPress-1>", self.on_button_press)
        self.canvas.bind("<B1-Motion>", self.on_move_press)
        self.canvas.bind("<ButtonRelease-1>", self.on_button_release)
        self.root.bind("<Key>", self.on_key)

        # status label
        self.status_var = tk.StringVar()
        self.status_var.set(f"Boxes: 0")
        self.status_label = tk.Label(self.root, textvariable=self.status_var)
        self.status_label.pack(fill=tk.X)

        self.result = None  # 'saved', 'skipped', 'quit'

    def on_button_press(self, event):
        self._start_x = int(event.x / self.scale)
        self._start_y = int(event.y / self.scale)
        # create a rectangle on canvas (in display coords)
        self._current_rect = self.canvas.create_rectangle(event.x, event.y, event.x, event.y, outline="red", width=2)

    def on_move_press(self, event):
        if self._current_rect is None:
            return
        # update rectangle (display coords)
        self.canvas.coords(self._current_rect, self.canvas.coords(self._current_rect)[0], self.canvas.coords(self._current_rect)[1], event.x, event.y)

    def on_button_release(self, event):
        if self._current_rect is None:
            return
        x2 = int(event.x / self.scale)
        y2 = int(event.y / self.scale)
        x1 = self._start_x
        y1 = self._start_y
        # store box in original image coords
        box = Box(x1, y1, x2, y2)
        self.boxes.append(box)
        # annotate with index text
        disp_x = (x1 + x2) / 2 * self.scale
        disp_y = (y1 + y2) / 2 * self.scale
        text_item = self.canvas.create_text(disp_x, disp_y, text=str(len(self.boxes)), fill="yellow")
        self.rect_items.append((self._current_rect, text_item))
        self._current_rect = None
        self._start_x = None
        self._start_y = None
        self.status_var.set(f"Boxes: {len(self.boxes)}")

    def on_key(self, event):
        key = event.keysym.lower()
        if key == "s":
            self.save_and_close()
        elif key == "d":
            self.delete_last()
        elif key == "c":
            self.clear_all()
        elif key == "n":
            self.result = "skipped"
            self.root.destroy()
        elif key == "q":
            self.result = "quit"
            self.root.destroy()

    def delete_last(self):
        if not self.boxes:
            return
        self.boxes.pop()
        rect, text = self.rect_items.pop()
        self.canvas.delete(rect)
        self.canvas.delete(text)
        self.status_var.set(f"Boxes: {len(self.boxes)}")

    def clear_all(self):
        while self.rect_items:
            rect, text = self.rect_items.pop()
            self.canvas.delete(rect)
            self.canvas.delete(text)
        self.boxes.clear()
        self.status_var.set("Boxes: 0")

    def save_and_close(self):
        # write label file and copy image
        if not self.save_label_to.parent.exists():
            self.save_label_to.parent.mkdir(parents=True, exist_ok=True)
        if not self.save_image_to.parent.exists():
            self.save_image_to.parent.mkdir(parents=True, exist_ok=True)

        # write labels in YOLO format, class 0 for all
        with open(self.save_label_to, "w", encoding="utf-8") as f:
            for b in self.boxes:
                cx, cy, w, h = b.normalized(self.orig_w, self.orig_h)
                f.write(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")

        # copy image (preserve metadata)
        shutil.copy2(self.image_path, self.save_image_to)
        print(f"Saved: {self.save_label_to} (boxes={len(self.boxes)})")
        self.result = "saved"
        self.root.destroy()

    def run(self) -> str:
        # print instructions
        print("\n--- Annotating:", self.image_path)
        print("Draw boxes with mouse. Keys: S=save, D=delete last, C=clear, N=skip, Q=quit")
        self.root.mainloop()
        return self.result


def main():
    base = Path(__file__).resolve().parent
    src_dir = base / "data" / "real_flattened"
    dst_images_raw = base / "data" / "dataset" / "images" / "raw"
    dst_labels_raw = base / "data" / "dataset" / "labels" / "raw"

    if not src_dir.exists():
        print(f"Source directory not found: {src_dir}")
        sys.exit(1)

    pngs = list(src_dir.glob("*.png"))
    if not pngs:
        print("No PNGs found in:", src_dir)
        sys.exit(0)

    # randomize order so annotation session presents images in a random permutation
    random.shuffle(pngs)

    for p in pngs:
        stem = p.stem
        label_file = dst_labels_raw / f"{stem}.txt"
        image_dst = dst_images_raw / p.name

        if label_file.exists():
            print(f"Skipping (label exists): {p.name}")
            # ensure image is present as well
            if not image_dst.exists():
                image_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, image_dst)
            continue

        annotator = Annotator(p, image_dst, label_file)
        res = annotator.run()
        if res == "quit":
            print("Quitting per user request.")
            break
        elif res == "skipped":
            print(f"Skipped: {p.name}")
            continue
        elif res == "saved":
            # already saved inside Annotator
            continue
        else:
            # None or unexpected
            print(f"No action for: {p.name}")


if __name__ == "__main__":
    main()
