$USER_ROOT/clash/clash -d $USER_ROOT/clash/ &
export http_proxy=http://localhost:7890 
export https_proxy=http://localhost:7890 
source $USER_ROOT/conda/bin/activate md3d

python test_code/inference_this_that.py \
    --huggingface_pretrained_path HikariDawn/This-and-That-1.1 \
    --validation_path $USER_ROOT/ManipDreamer3D/eval_metrics/validation_videos \
    --parent_store_folder eval_metrics/inference_results_thisthat \

# python test_code/inference_this_that.py \
#     --huggingface_pretrained_path HikariDawn/This-and-That-1.1 \
#     --validation_path $USER_ROOT/ManipDreamer3D/path_planning \
#     --parent_store_folder inference_results_thisthat-path-plan \