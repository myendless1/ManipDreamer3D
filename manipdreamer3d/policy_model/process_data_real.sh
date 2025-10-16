source env.sh

python manipdreamer3d/policy_model/process_data_real.py \
    --input_path $USER_ROOT/data/real_raw/ \
    --output_path $USER_ROOT/data/processed/manipdreamer3d_real/ \