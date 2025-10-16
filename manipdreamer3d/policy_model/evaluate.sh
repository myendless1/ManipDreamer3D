export init_rng=0
export scene_name=bridge_table_1_v2
export robot=widowx_sink_camera_setup
export rgb_overlay_path=manipdreamer3d/policy_model/bridge_sink.png
export robot_init_x=0.127
export robot_init_y=0.06

source env.sh

python manipdreamer3d/policy_model/evaluate.py --policy-model manipdreamer3d --model-config manipdreamer3d/config/model_config.yaml  \
  --robot ${robot} --policy-setup widowx_bridge --octo-init-rng ${init_rng} \
  --control-freq 5 --sim-freq 500 --max-episode-steps 120 \
  --env-name PutEggplantInBasketScene-v0 --scene-name ${scene_name} \
  --rgb-overlay-path ${rgb_overlay_path} \
  --robot-init-x ${robot_init_x} ${robot_init_x} 1 --robot-init-y ${robot_init_y} ${robot_init_y} 1 \
  --obj-variation-mode episode --obj-episode-range 0 512 \
  --robot-init-rot-quat-center 0 0 0 1 --robot-init-rot-rpy-range 0 0 1 0 0 1 0 0 1 \
  --additional-env-save-tags octo_init_rng_${init_rng} \
  --extra-params "policy.model_type=farneback,policy.saved_policy_path=manipdreamer3d/policy_model/checkpoints_farneback" \
  # --DEBUG