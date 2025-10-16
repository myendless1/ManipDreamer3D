source env.sh

python manipdreamer3d/data_curation/curate_pipeline.py \
    --data_path $USER_ROOT/data/real_raw \
    --output_path $USER_ROOT/data/processed/md3d_real_svd/ \
    --bridge_version franka_real \
    --extra_params "yolo.weight_path=manipdreamer3d/weights/yolov8n_best_franka.pt&object_detection.method=rule_driven&object_detection.rgb_candidates=[ [69,63,70], [138, 108, 52], [117,0,0] ]&object_detection.hsv_tolerance=[ [20,80,50], [10, 30, 30], [7,1,1] ]&gripper_detection.caption=a robot gripper.&config.gripper_detection.check_black_ratio=False" \
    --DEBUG 
