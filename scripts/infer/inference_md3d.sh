$USER_ROOT/clash/clash -d $USER_ROOT/clash/ &
export http_proxy=http://localhost:7890 
export https_proxy=http://localhost:7890 
source $USER_ROOT/conda/bin/activate z20

# python test_code/inference.py \
#     --huggingface_pretrained_path HikariDawn/This-and-That-1.1 \
#     --pretrained_path $USER_ROOT/ManipDreamer3D/checkpoints/tracking_trainset_20250801_095605/checkpoint-48000 \
#     --validation_path $USER_ROOT/ManipDreamer3D/path_planning1 \
#     --parent_store_folder inference_results_manipdreamer-scratch-48k-traj-plan \
#     # --save_vis \

# python test_code/inference.py \
#     --huggingface_pretrained_path HikariDawn/This-and-That-1.1 \
#     --pretrained_path $USER_ROOT/ManipDreamer3D/checkpoints/tracking_trainset_20250727_102312/checkpoint-78000 \
#     --validation_path $USER_ROOT/ManipDreamer3D/path_planning1 \
#     --parent_store_folder inference_results_manipdreamer-78k-traj-plan1-raw-path \
#     --raw_path \
#     --save_vis \

# python test_code/inference.py \
#     --huggingface_pretrained_path HikariDawn/This-and-That-1.1 \
#     --pretrained_path $USER_ROOT/ManipDreamer3D/checkpoints/tracking_trainset_20250727_102312/checkpoint-78000 \
#     --validation_path $USER_ROOT/ManipDreamer3D/path_planning \
#     --parent_store_folder inference_results_manipdreamer-78k-traj-plan-raw-path \
#     --save_vis \
#     --raw_path
#     # --DEBUG

# python test_code/inference.py \
#     --huggingface_pretrained_path HikariDawn/This-and-That-1.1 \
#     --pretrained_path $USER_ROOT/ManipDreamer3D/checkpoints/tracking_trainset_20250801_095605/checkpoint-30000 \
#     --validation_path $USER_ROOT/ManipDreamer3D/path_planning \
#     --parent_store_folder inference_results_manipdreamer-scratch-30k-traj-plan \
#     --save_vis \
    # --DEBUG

# python test_code/inference.py \
#     --huggingface_pretrained_path HikariDawn/This-and-That-1.1 \
#     --pretrained_path $USER_ROOT/ManipDreamer3D/checkpoints/tracking_trainset_20250801_095605/checkpoint-30000 \
#     --validation_path $USER_ROOT/ManipDreamer3D/eval_metrics/validation_videos \
#     --parent_store_folder eval_metrics/inference_results_manipdreamer-scratch-30k \


# python test_code/inference.py \
#     --huggingface_pretrained_path HikariDawn/This-and-That-1.1 \
#     --pretrained_path $USER_ROOT/ManipDreamer3D/checkpoints/tracking_trainset_20250727_102312/checkpoint-78000 \
#     --validation_path $USER_ROOT/ManipDreamer3D/path_planning \
#     --parent_store_folder eval_metrics/inference_results_manipdreamer-78k-fix-radius \
#     --fixed_radius