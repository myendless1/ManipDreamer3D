if [ -z "$USER_ROOT" ]; then
  echo "Please set USER_ROOT to your directory"
  exit 1
fi

python manipdreamer3d/data_curation/curate_pipeline.py \
    --data_path $USER_ROOT/data/raw/bridge_data_v1/berkeley \
    --output_path $USER_ROOT/data/processed/md3d-f3/ \
    --bridge_version v1 \
    # --DEBUG