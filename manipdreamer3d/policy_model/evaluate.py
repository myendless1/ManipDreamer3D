import os

import numpy as np
import tensorflow as tf
from omegaconf import OmegaConf

from manipdreamer3d.utils import update_config
from manipdreamer3d.policy_model.args import get_args
from manipdreamer3d.policy_model.maniskill2_evaluator import maniskill2_evaluator
from manipdreamer3d.policy_model.manipdreamer3d_policy import ManipDreamer3dInference


if __name__ == "__main__":
    args = get_args()
    if args.DEBUG:
        import debugpy;debugpy.listen(("localhost", 5678));print("Waiting for debugger attach...");debugpy.wait_for_client()

    os.environ["DISPLAY"] = ""
    # prevent a single jax process from taking up all the GPU memory
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    gpus = tf.config.list_physical_devices("GPU")
    if len(gpus) > 0:
        # prevent a single tf process from taking up all the GPU memory
        tf.config.set_logical_device_configuration(
            gpus[0],
            [tf.config.LogicalDeviceConfiguration(memory_limit=args.tf_memory_limit)],
        )
    
    model_config = OmegaConf.load(args.model_config)
    model_config = update_config(model_config, args.extra_params)

    # policy model creation; update this if you are using a new policy model
    if args.policy_model == "manipdreamer3d":
        model = ManipDreamer3dInference(
            policy_setup=args.policy_setup,
            action_scale=args.action_scale,
            horizon=1,
            task_name="SimplerPutEggplantInBasketScene",
            model_config=model_config,
        )
    else:
        raise NotImplementedError()

    # run real-to-sim evaluation
    success_arr = maniskill2_evaluator(model, args, ckpt_path=model_config.policy.saved_model_path)
    print(args)
    print(" " * 10, "Average success", np.mean(success_arr))
