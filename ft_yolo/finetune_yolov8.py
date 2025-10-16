#!/usr/bin/env python3
"""
Fine-tune YOLOv8 (ultralytics) on a dataset prepared at ft_yolo/data/dataset

This script uses the Ultralytics Python API. It expects the dataset to be in
YOLOv8 folder format:

  dataset/
    images/
      train/
      val/
      raw/  (optional)
    labels/
      train/
      val/

Or you can pass a dataset YAML file path via --data.

Example:
  python ft_yolo/finetune_yolov8.py --model yolov8n.pt --epochs 50 --batch 16

The script writes training runs to ft_yolo/runs/
"""
import argparse
from pathlib import Path
import sys
import datetime


def parse_args(argv=None):
    p = argparse.ArgumentParser(description='Fine-tune YOLOv8 on prepared dataset')
    p.add_argument('--data', '-d', type=Path, default=Path('ft_yolo/data/dataset'),
                   help='Path to dataset folder or YAML file (default: ft_yolo/data/dataset)')
    p.add_argument('--model', '-m', default='yolov8n.pt',
                   help='Base model to fine-tune (default: yolov8n.pt)')
    p.add_argument('--epochs', '-e', type=int, default=50, help='Number of epochs')
    p.add_argument('--batch', '-b', type=int, default=16, help='Batch size')
    p.add_argument('--imgsz', type=int, default=640, help='Image size')
    p.add_argument('--device', default='0', help='CUDA device or cpu (default: 0)')
    p.add_argument('--project', default=Path('ft_yolo/runs'), help='Project dir for runs')
    p.add_argument('--name', default=None, help='Run name (default: auto timestamp)')
    p.add_argument('--resume', action='store_true', help='Resume from last checkpoint in project/name')
    p.add_argument('--no-save', action='store_true', help='Do not save final model weights')
    p.add_argument('--save-period', type=int, default=10, help='Save checkpoint every N epochs')
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    # import ultralytics lazily to provide a clear error message if missing
    try:
        from ultralytics import YOLO
    except Exception as exc:
        print('Failed to import ultralytics. Please install it (pip install ultralytics).')
        raise

    data = args.data
    project = Path(args.project)
    project.mkdir(parents=True, exist_ok=True)

    run_name = args.name or datetime.datetime.now().strftime('finetune_%Y%m%d_%H%M%S')
    save_dir = project / run_name
    save_dir.mkdir(parents=True, exist_ok=True)

    # If data is a directory, try to construct a YAML-like string that ultralytics accepts.
    # Ultralytics accepts either a path to a YAML or a dict. We'll pass the path when possible.
    data_arg = str(data)

    print(f"Starting YOLOv8 fine-tune")
    print(f"  model: {args.model}")
    print(f"  data: {data_arg}")
    print(f"  epochs: {args.epochs}, batch: {args.batch}, imgsz: {args.imgsz}")
    print(f"  device: {args.device}")
    print(f"  outputs -> {save_dir}")

    # Build training kwargs
    train_kwargs = dict(
        data=data_arg,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(project),
        name=run_name,
        exist_ok=True,
        save=args.no_save is False,
        save_period=args.save_period,
    )

    # Load model
    model = YOLO(args.model)

    # Run training
    # If resume is requested, pass resume=True — ultralytics will look for last checkpoint
    if args.resume:
        print('Resuming training (ultralytics will attempt to find last checkpoint)')
        train_kwargs['resume'] = True

    result = model.train(**train_kwargs)

    print('Training finished. Results:')
    print(result)

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
