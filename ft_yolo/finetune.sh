source env.sh
python3 ft_yolo/finetune_yolov8.py --data ft_yolo/data/dataset/data.yaml --model yolov8n.pt --epochs 40 --batch 8 --device 0


output_dir=$(ls -td ft_yolo/runs/finetune_* | head -1)
echo "Output dir: $output_dir"

python3 -c "from ultralytics import YOLO; m=YOLO('$output_dir/weights/best.pt'); m.predict(source='ft_yolo/data/dataset/images/val', imgsz=640, conf=0.25, save=True, project='ft_yolo/inference', name='val_preds')"
python3 -c "from ultralytics import YOLO; m=YOLO('$output_dir/weights/best.pt'); m.val(data='ft_yolo/data/dataset/data.yaml', conf=0.25, plots=True)"