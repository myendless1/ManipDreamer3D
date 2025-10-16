if [ -z "$USER_ROOT" ]; then
  echo "Please set USER_ROOT to your directory"
  exit 1
fi

python manipdreamer3d/data_curation/curate_pipeline.py \
    --data_path $USER_ROOT/SimplerEnv/results/octo-base/bridge_table_1_v2 \
    --output_path $USER_ROOT/data/processed/manipdreamer3d_sim_success1/ \
    --bridge_version v2_sim \
    # --DEBUG 