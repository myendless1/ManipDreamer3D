if [ -z "$USER_ROOT" ]; then
  echo "Please set USER_ROOT to your directory"
  exit 1
fi

python manipdreamer3d/policy_model/process_data.py \
    --input_path $USER_ROOT/SimplerEnv/results/ \
    --output_path $USER_ROOT/data/processed/manipdreamer3d_sim_idm_succ_all/ \