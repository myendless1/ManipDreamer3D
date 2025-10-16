source env.sh

python manipdreamer3d/policy_model/policy.py --extra_params "policy.model_type=farneback&policy.train_batch_size=512&policy.train_steps=20000"
# python manipdreamer3d/policy_model/policy.py --extra_params "policy.model_type=resnet&policy.train_batch_size=16&policy.train_steps=20000"
# python manipdreamer3d/policy_model/policy.py --extra_params "policy.model_type=dinov2_flow&policy.train_batch_size=16&policy.train_steps=20000"
# python manipdreamer3d/policy_model/policy.py --extra_params "policy.model_type=dinov2_flow_transformer&policy.train_batch_size=16&policy.train_steps=20000"
# python manipdreamer3d/policy_model/policy.py --extra_params "policy.model_type=dinov2_flow_glu&policy.train_batch_size=16&policy.train_steps=20000"