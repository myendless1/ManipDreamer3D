## evaluate our manipdreamer3d
# source $USER_ROOT/conda/bin/activate z20   
# cd $USER_ROOT/ManipDreamer3D

# cd eval_metrics/VBench
# python evaluate.py --dimension aesthetic_quality imaging_quality temporal_flickering motion_smoothness subject_consistency background_consistency \
#     --videos_path ../inference_results_manipdreamer-scratch-24k/bridge_video_ours \
#     --mode custom_input \
#     --output_path evaluation_results_78k
# cd ../..

# cd eval_metrics/common_metrics_on_video_quality
# python calculate.py -v1_f ../inference_results_manipdreamer-scratch-24k/bridge_video_ours -v2_f ../inference_results_manipdreamer-scratch-24k/bridge_video_gt > bridge_video_results.txt
# # python -m pytorch_fid ../inference_results_manipdreamer-scratch-24k/bridge_video_ours ../inference_results_manipdreamer-scratch-24k/bridge_video_gt > bridge_video_fid.txt
# cd ../..

# cd eval_metrics/eval_traj
# python calculate_traj.py --validation_videos $USER_ROOT/ManipDreamer3D/eval_metrics/validation_videos \
#     --inference_result ../inference_results_manipdreamer-scratch-24k \
#     --gt_folder_name bridge_video_gt \
#     --test_folder_name bridge_video_ours \
#     --visualize_folder ../inference_results_manipdreamer-scratch-24k/traj_vis \
#     --use_example_names $USER_ROOT/ManipDreamer3D/Baselines/RoboMaster/eval_metrics/eval_traj/test_examples.txt
#     > traj_results_scratch_24k_true.txt
# cd ../..

## evaluate thisandthat
# source $USER_ROOT/conda/bin/activate z20   
# cd $USER_ROOT/ManipDreamer3D

# cd eval_metrics/VBench
# python evaluate.py --dimension aesthetic_quality imaging_quality temporal_flickering motion_smoothness subject_consistency background_consistency \
#     --videos_path ../inference_results_thisthat/bridge_video_ours \
#     --mode custom_input \
#     --output_path evaluation_results_thisthat \
#     --video_length 14
# cd ../..

# cd eval_metrics/common_metrics_on_video_quality
# python calculate.py -v1_f ../inference_results_thisthat/bridge_video_ours -v2_f ../inference_results_thisthat/bridge_video_gt --video_length 14 -W 384 -H 256 > bridge_video_results_thisthat.txt
# # python -m pytorch_fid ../inference_results_thisthat/bridge_video_ours ../inference_results_thisthat/bridge_video_gt > bridge_video_fid_thisthat.txt
# cd ../..

# cd eval_metrics/eval_traj
# python calculate_traj.py --validation_videos $USER_ROOT/ManipDreamer3D/eval_metrics/validation_videos \
#     --inference_result ../inference_results_thisthat \
#     --gt_folder_name bridge_video_gt \
#     --test_folder_name bridge_video_ours \
#     --visualize_folder ../inference_results_thisthat/traj_vis \
#     --use_example_names $USER_ROOT/ManipDreamer3D/Baselines/RoboMaster/eval_metrics/eval_traj/test_examples.txt
#     > traj_results_thisthat.txt
# cd ../..


## evaluate trajectory planned examples
source $USER_ROOT/conda/bin/activate z20   
cd $USER_ROOT/ManipDreamer3D

cd eval_metrics/VBench
python evaluate.py --dimension aesthetic_quality imaging_quality temporal_flickering motion_smoothness subject_consistency background_consistency \
    --videos_path ../../inference_results_manipdreamer-78k-traj-plan/bridge_video_ours \
    --mode custom_input \
    --output_path evaluation_results_78k-traj-plan
cd ../..

cd eval_metrics/VBench
python evaluate.py --dimension aesthetic_quality imaging_quality temporal_flickering motion_smoothness subject_consistency background_consistency \
    --videos_path ../../inference_results_manipdreamer-78k-traj-plan-raw-path/bridge_video_ours \
    --mode custom_input \
    --output_path evaluation_results_78k-traj-plan-raw-path
cd ../..