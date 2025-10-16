# !/bin/bash
export NUM_GPUS=${1:-1}
echo "Using ${NUM_GPUS} GPUs for training"

accelerate launch \
    --config_file manipdreamer3d/config/accelerate_config.json \
    --main_process_port 24520 \
    --num_processes ${NUM_GPUS} \
    manipdreamer3d/train_code/train_svd.py \
    --config_path manipdreamer3d/config/ft_md3d_sim.yaml \
    --extra_params output_dir=checkpoints/manipdreamer3d_sim&validation_store_folder=validation_videos_manipdreamer3d_sim&num_train_iters=20100&learning_rate=2e-6 \
    # --DEBUG