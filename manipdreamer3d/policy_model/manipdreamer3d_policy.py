from simpler_env.utils.action.action_ensemble import ActionEnsembler
from transforms3d.euler import euler2axangle
import tensorflow as tf
import matplotlib.pyplot as plt
import jax
from typing import Optional, Sequence
from collections import deque
from omegaconf import OmegaConf
from torchvision import transforms
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
from diffusers import (
    AutoencoderKLTemporalDecoder,
)
from transformers import AutoTokenizer
import torch
import numpy as np
from PIL import Image
import os

from manipdreamer3d.path_planning.anno_config import get_task_object_location
from manipdreamer3d.path_planning.pipeline import ManipulationPathPlanPipeline
from manipdreamer3d.train_code.train_svd import import_pretrained_text_encoder
from manipdreamer3d.svd.pipeline_stable_video_diffusion import StableVideoDiffusionPipeline
from manipdreamer3d.svd.unet_spatio_temporal_condition import UNetSpatioTemporalConditionModel
from manipdreamer3d.data.manipdreamer3d_dataset import get_inference_condition
from manipdreamer3d.policy_model.policy import ResNet18Policy
from manipdreamer3d.policy_model.flow_idm import FarnebackIDM
from manipdreamer3d.policy_model.dinov2_idm import Dino3DFlowIDM, Dino3DFlowTransformerIDM, DinoFlowGLU



def load_manipdreamer3d_vdm_pipeline(
    config_path, pretrained_path=None, weight_dtype=torch.bfloat16, device="cuda"
):
    assert os.path.exists(config_path)
    base_config = OmegaConf.load(config_path)

    image_encoder = CLIPVisionModelWithProjection.from_pretrained(
        base_config["pretrained_model_name_or_path"],
        subfolder="image_encoder",
        revision=None,
        variant="fp16",
    ).to(device)
    vae = AutoencoderKLTemporalDecoder.from_pretrained(
        base_config["pretrained_model_name_or_path"],
        subfolder="vae",
        revision=None,
        variant="fp16",
    ).to(device)
    unet = UNetSpatioTemporalConditionModel.from_pretrained(
        (
            pretrained_path
            if pretrained_path is not None
            else base_config.pretrained_model_name_or_path
        ),
        subfolder="unet",
        low_cpu_mem_usage=True,
    ).to(device)

    pipeline = StableVideoDiffusionPipeline.from_pretrained(
        base_config["pretrained_model_name_or_path"],
        vae=vae,
        image_encoder=image_encoder,
        unet=unet,
        revision=None,
        torch_dtype=weight_dtype,
    )

    text_encoder_cls = import_pretrained_text_encoder(
        base_config["pretrained_tokenizer_name_or_path"], revision=None
    )
    text_encoder = text_encoder_cls.from_pretrained(
        base_config["pretrained_tokenizer_name_or_path"],
        subfolder="text_encoder",
        revision=None,
        variant=None,
    ).to(device)
    tokenizer = AutoTokenizer.from_pretrained(
        base_config["pretrained_tokenizer_name_or_path"],
        subfolder="tokenizer",
        revision=None,
        use_fast=False,
    )
    return pipeline, text_encoder, tokenizer


class ManipDreamer3d:
    def __init__(
        self,
        config,
        vdm_pipe,
        path_planning_pipe: ManipulationPathPlanPipeline,
        text_encoder,
        tokenizer,
        device="cuda",
    ):
        self.config = config
        self.vdm_pipe = vdm_pipe
        self.path_planning_pipe = path_planning_pipe
        self.text_encoder = text_encoder.to(device)
        self.tokenizer = tokenizer
        self.device = device
        self.task_instruction = "Put the eggplant in basket."
        self.object_name = "eggplant"
        self.target_name = "basket"

    def init_task(self, task_instruction, object_name="eggplant", target_name="basket"):
        self.task_instruction = task_instruction
        self.object_name = object_name
        self.target_name = target_name
        return task_instruction

    def generate_manipulation_video(
        self,
        image_np,
        task_name,
        save_path=None,
    ):
        object_point = get_task_object_location(
            image_np, task_name=task_name, object_name=self.object_name
        )
        object_mask = get_task_object_location(
            image_np,
            task_name=task_name,
            object_name=self.object_name,
            return_mask=True,
        )
        target_point = get_task_object_location(
            image_np, task_name=task_name, object_name=self.target_name
        )
        gripper_mask = get_task_object_location(
            image_np, task_name=task_name, object_name="gripper", return_mask=True
        )
        planned_path_info = self.path_planning_pipe.plan(
            image_np_or_path=image_np,
            instruction=self.task_instruction,
            visualize=save_path is not None,
            object_point2d=object_point,
            object_mask=object_mask,
            destination_point2d=target_point,
            save_path=save_path,
            gripper_mask=gripper_mask,
            back_to_idle=False,
        )
        planned_path_info["image_np"] = image_np
        planned_path_info["instruction"] = self.task_instruction
        (
            video_frames,
            object_masks,
            gripper_masks,
            frame0_obj_mask,
            frame0_gripper_mask,
            reflected_motion_bucket_id,
            tokenized_prompt,
            gripper_opens,
        ) = get_inference_condition(
            planned_path_info, self.config, tokenizer=self.tokenizer
        )
        tokenized_prompt = tokenized_prompt.to(self.device).unsqueeze(0)
        ref_image = video_frames[0].cpu().numpy()  # (C, H, W)
        ref_image = ((ref_image + 1) / 2 * 255).astype(np.uint8)  # [-1,1] -> [0,255]
        ref_image = Image.fromarray(ref_image.transpose(1, 2, 0))  # CHW -> HWC
        with torch.autocast("cuda", dtype=torch.bfloat16):
            frames = self.vdm_pipe(
                ref_image,
                tokenized_prompt,
                self.config["use_text"],
                self.text_encoder,
                height=self.config["height"],
                width=self.config["width"],
                num_frames=self.config["video_seq_length"],
                num_inference_steps=self.config["num_inference_steps"],
                decode_chunk_size=8,
                motion_bucket_id=reflected_motion_bucket_id,
                fps=7,
                noise_aug_strength=self.config["inference_noise_aug_strength"],
                construct_latent_inputs={
                    "frame0_obj_mask": frame0_obj_mask,
                    "frame0_gripper_mask": frame0_gripper_mask,
                    "object_masks": object_masks,
                    "gripper_masks": gripper_masks,
                    "gripper_opens": gripper_opens,
                },
            ).frames[0]
        frames = np.array([np.array(im) for im in frames])  # [0,1] -> [0,255]
        return frames


class ActionModel:
    def __init__(
        self,
        model_type="resnet",  # Options: dinov2_flow, dinov2_flow_transformer, dinov2_flow_glu
        resolution=128,
        output_dim=8,
        policy_model_ckpt=None,
        device="cuda",
        mean_std_file=None,
    ):
        self.resolution = resolution
        self.output_dim = output_dim
        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Resize((128, 128)),
            ]
        )
        if model_type == "dinov2_flow":
            self.model = Dino3DFlowIDM(
                output_dim=output_dim,
            )
        elif model_type == "dinov2_flow_transformer":
            self.model = Dino3DFlowTransformerIDM()
        elif model_type == "dinov2_flow_glu":
            self.model = DinoFlowGLU(
                output_dim=output_dim,
            )
        elif model_type == "resnet":        
            self.model = ResNet18Policy(output_dim=output_dim)
        elif model_type == "farneback":
            self.model = FarnebackIDM(output_dim=output_dim)
        if policy_model_ckpt and os.path.exists(policy_model_ckpt):
            print(f"Loading policy model from {policy_model_ckpt}")
            state_dict = torch.load(policy_model_ckpt, map_location="cpu")
            self.model.load_state_dict(state_dict)
        self.model = self.model.to(device)
        self.model.eval()
        if mean_std_file and os.path.exists(mean_std_file):
            import json

            with open(mean_std_file, "r") as f:
                mean_std = json.load(f)
            self.mean = np.array(mean_std["mean"])
            self.std = np.array(mean_std["std"])

    def predict_action(self, image_pair):
        """
        image_pair: np.ndarray of shape (2, H, W, 3), uint8
        """
        assert image_pair.shape[0] == 2
        assert image_pair.shape[3] == 3
        with torch.no_grad():
            image_pair = [
                self.transform(image_pair[i]) for i in range(image_pair.shape[0])
            ]
            image_pair = (
                torch.stack(image_pair, 0)
                .unsqueeze(0)
                .to(next(self.model.parameters()).device)
            )
            action = self.model(image_pair)
        return action.cpu().numpy()[0] * self.std + self.mean  # (output_dim,)


class ManipDreamer3dVideoActionModel:
    def __init__(self, vdm: ManipDreamer3d, action_model: ActionModel):
        self.vdm = vdm
        self.action_model = action_model

    def sample_actions(self, observation, task_name, task_instruction, save_path=None):
        # 1. generate video frames
        video_frames = None
        repeat = 0
        while video_frames is None and repeat < 3:
            try:
                video_frames = self.vdm.generate_manipulation_video(
                    # (H, W, 3), uint8
                    image_np=observation["image_primary"][0][-1],
                    task_name=task_name,
                    save_path=save_path,
                )
            except Exception as e:
                print(f"Error generating video frames: {e}")
                repeat += 1
        if video_frames is None:
            return None
        # 2. predict action from every two frames
        actions = []
        for i in range(video_frames.shape[0] - 1):
            image_pair = video_frames[i : i + 2]
            action = self.action_model.predict_action(image_pair)
            actions.append(action)
        actions = np.array(actions)  # (T-1, action_dim)
        return actions, video_frames


class ManipDreamer3dInference:
    def __init__(
        self,
        model: Optional[ManipDreamer3dVideoActionModel] = None,
        dataset_id: Optional[str] = None,
        model_type: str = "manipdreamer3d",
        policy_setup: str = "widowx_bridge",
        horizon: int = 2,
        pred_action_horizon: int = 24,
        exec_horizon: int = 1,
        image_size: int = 256,
        action_scale: float = 1.0,
        init_rng: int = 0,
        task_name: str = "SimplerPutEggplantInBasketScene",
        model_config: OmegaConf = None,
    ) -> None:
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        if policy_setup == "widowx_bridge":
            dataset_id = "bridge_dataset" if dataset_id is None else dataset_id
            action_ensemble = False
            action_ensemble_temp = 0.0
            self.sticky_gripper_num_repeat = 1
        elif policy_setup == "google_robot":
            dataset_id = "fractal20220817_data" if dataset_id is None else dataset_id
            action_ensemble = True
            action_ensemble_temp = 0.0
            self.sticky_gripper_num_repeat = 15
        else:
            raise NotImplementedError(
                f"Policy setup {policy_setup} not supported for octo models."
            )
        self.policy_setup = policy_setup
        self.dataset_id = dataset_id
        
        saved_model_path = model_config.policy.saved_model_path

        if model is not None:
            self.tokenizer, self.tokenizer_kwargs = None, None
            self.model = model
            # self.action_mean = self.model.dataset_statistics[dataset_id]["action"]["mean"]
            # self.action_std = self.model.dataset_statistics[dataset_id]["action"]["std"]
        elif model_type == "manipdreamer3d":
            # released huggingface octo models
            self.model_type = f"hf://rail-berkeley/{model_type}"
            self.tokenizer, self.tokenizer_kwargs = None, None
            config_path = f"{saved_model_path}/ft_md3d_sim.yaml"
            pipeline, text_encoder, tokenizer = load_manipdreamer3d_vdm_pipeline(
                config_path,
                pretrained_path=saved_model_path,
                weight_dtype=torch.bfloat16,
                device="cuda",
            )
            path_plan_pipe = ManipulationPathPlanPipeline(config=model_config)
            manipdreamer3d = ManipDreamer3d(
                config=OmegaConf.load(config_path),
                vdm_pipe=pipeline,
                path_planning_pipe=path_plan_pipe,
                text_encoder=text_encoder,
                tokenizer=tokenizer,
                device="cuda",
            )
            action_model = ActionModel(
                model_type=model_config.policy.model_type,
                resolution=model_config.policy.resolution,
                output_dim=model_config.policy.output_dim,
                policy_model_ckpt=f"{model_config.policy.saved_policy_path}/policy_latest.pth",
                mean_std_file=f"{model_config.policy.train_data_path}/mean_std.json",
                device="cuda",
            )
            self.model = ManipDreamer3dVideoActionModel(
                vdm=manipdreamer3d,
                action_model=action_model,
            )
            # self.action_mean = self.model.dataset_statistics[dataset_id]["action"]["mean"]
            # self.action_std = self.model.dataset_statistics[dataset_id]["action"]["std"]
        else:
            raise NotImplementedError()

        self.image_size = image_size
        self.action_scale = action_scale
        self.horizon = horizon
        self.pred_action_horizon = pred_action_horizon
        self.exec_horizon = exec_horizon
        self.action_ensemble = action_ensemble
        self.action_ensemble_temp = action_ensemble_temp
        self.rng = jax.random.PRNGKey(init_rng)
        for _ in range(5):
            # the purpose of this for loop is just to match octo server's
            # inference seeds
            self.rng, _key = jax.random.split(self.rng)  # each shape [2,]

        self.sticky_action_is_on = False
        self.gripper_action_repeat = 0
        self.sticky_gripper_action = 0.0
        # self.gripper_is_closed = False
        self.previous_gripper_action = None

        self.task = None
        self.task_description = None
        self.image_history = deque(maxlen=self.horizon)
        if self.action_ensemble:
            self.action_ensembler = ActionEnsembler(
                self.pred_action_horizon, self.action_ensemble_temp
            )
        else:
            self.action_ensembler = None
        self.num_image_history = 0

    def _resize_image(self, image: np.ndarray) -> np.ndarray:
        image = tf.image.resize(
            image,
            size=(self.image_size, self.image_size),
            method="lanczos3",
            antialias=True,
        )
        image = tf.cast(tf.clip_by_value(tf.round(image), 0, 255), tf.uint8).numpy()
        return image

    def _add_image_to_history(self, image: np.ndarray) -> None:
        self.image_history.append(image)
        # Alternative implementation below; but looks like for real eval, filling the entire buffer at the first step is not necessary
        # if self.num_image_history == 0:
        #     self.image_history.extend([image] * self.horizon)
        # else:
        #     self.image_history.append(image)
        self.num_image_history = min(self.num_image_history + 1, self.horizon)

    def _obtain_image_history_and_mask(self) -> tuple[np.ndarray, np.ndarray]:
        images = np.stack(self.image_history, axis=0)
        horizon = len(self.image_history)
        # note: this should be of float type, not a bool type
        pad_mask = np.ones(horizon, dtype=np.float64)
        pad_mask[: horizon - min(horizon, self.num_image_history)] = 0
        # pad_mask = np.ones(self.horizon, dtype=np.float64) # note: this should be of float type, not a bool type
        # pad_mask[:self.horizon - self.num_image_history] = 0
        return images, pad_mask

    def reset(
        self,
        task: str,
        task_description: str,
        object_name="eggplant",
        target_name="basket",
    ) -> None:
        self.task = task
        self.model.vdm.init_task(
            task_instruction=task_description,
            object_name=object_name,
            target_name=target_name,
        )
        self.task_description = task_description
        self.image_history.clear()
        if self.action_ensemble:
            self.action_ensembler.reset()
        self.num_image_history = 0

        self.sticky_action_is_on = False
        self.gripper_action_repeat = 0
        self.sticky_gripper_action = 0.0
        # self.gripper_is_closed = False
        self.previous_gripper_action = None

    def step_multi(
        self,
        image_np: np.ndarray,
        task_description: Optional[str] = None,
        save_path: Optional[str] = None,
        *args,
        **kwargs,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """
        Input:
            image: np.ndarray of shape (H, W, 3), uint8
            task_description: Optional[str], task description; if different from previous task description, policy state is reset
        Output:
            raw_action: dict; raw policy action output
            action: dict; processed action to be sent to the maniskill2 environment, with the following keys:
                - 'world_vector': np.ndarray of shape (3,), xyz translation of robot end-effector
                - 'rot_axangle': np.ndarray of shape (3,), axis-angle representation of end-effector rotation
                - 'gripper': np.ndarray of shape (1,), gripper action
                - 'terminate_episode': np.ndarray of shape (1,), 1 if episode should be terminated, 0 otherwise
        """
        if task_description is not None:
            if task_description != self.task_description:
                # task description has changed; reset the policy state
                object_name = (
                    self.model.path_planning_pipe.object_dectector.parse_object_name(
                        task_description
                    )
                )
                target_name = (
                    self.model.path_planning_pipe.object_dectector.parse_target_name(
                        task_description
                    )
                )
                if target_name is None:
                    raise ValueError(
                        f"Cannot parse target object name from task description {task_description}."
                    )
                self.reset(
                    task_description, object_name=object_name, target_name=target_name
                )

        assert image_np.dtype == np.uint8
        # image_np = self._resize_image(image_np) # no need to resize for
        # manipdreamer3d
        self._add_image_to_history(image_np)
        images, pad_mask = self._obtain_image_history_and_mask()
        images, pad_mask = images[None], pad_mask[None]

        # we need use a different rng key for each model forward step; this has
        # a large impact on model performance
        self.rng, key = jax.random.split(self.rng)  # each shape [2,]
        # print("octo local rng", self.rng, key)

        input_observation = {"image_primary": images, "pad_mask": pad_mask}
        sampled_action_and_video = self.model.sample_actions(
            input_observation,
            task_name=self.task,
            task_instruction=self.task_description,
            save_path=save_path,
        )
        if sampled_action_and_video is None:
            return None, None, None
        norm_raw_actions, video = sampled_action_and_video
        # * self.action_std[None] + self.action_mean[None]
        raw_actions = norm_raw_actions
        # raw_actions = raw_actions[0]  # remove batch, becoming
        # (action_pred_horizon, action_dim)

        assert raw_actions.shape == (self.pred_action_horizon, 7)
        if self.action_ensemble:
            raw_actions = self.action_ensembler.ensemble_action(raw_actions)
            raw_actions = raw_actions[None]  # [1, 7]

        raw_action = {
            "world_vector": np.array(raw_actions[:, :3]),
            "rotation_delta": np.array(raw_actions[:, 3:6]),
            # range [0, 1]; 1 = open; 0 = close
            "open_gripper": np.array(raw_actions[:, 6:7]),
        }

        # process raw_action to obtain the action to be sent to the maniskill2
        # environment
        action = {}
        action["world_vector"] = raw_action["world_vector"] * self.action_scale
        action_rotation_delta = np.asarray(
            raw_action["rotation_delta"], dtype=np.float64
        )
        rot_axangle = []
        for rot in action_rotation_delta:
            roll, pitch, yaw = rot
            action_rotation_ax, action_rotation_angle = euler2axangle(roll, pitch, yaw)
            action_rotation_axangle = action_rotation_ax * action_rotation_angle
            rot_axangle.append(action_rotation_axangle * self.action_scale)
        action["rot_axangle"] = np.array(rot_axangle)

        if self.policy_setup == "google_robot":
            current_gripper_action = raw_action["open_gripper"]

            # alternative implementation
            if self.previous_gripper_action is None:
                relative_gripper_action = np.array([0])
            else:
                relative_gripper_action = (
                    self.previous_gripper_action - current_gripper_action
                )  # google robot 1 = close; -1 = open
            self.previous_gripper_action = current_gripper_action

            if (
                np.abs(relative_gripper_action) > 0.5
                and self.sticky_action_is_on is False
            ):
                self.sticky_action_is_on = True
                self.sticky_gripper_action = relative_gripper_action

            if self.sticky_action_is_on:
                self.gripper_action_repeat += 1
                relative_gripper_action = self.sticky_gripper_action

            if self.gripper_action_repeat == self.sticky_gripper_num_repeat:
                self.sticky_action_is_on = False
                self.gripper_action_repeat = 0
                self.sticky_gripper_action = 0.0

            action["gripper"] = relative_gripper_action

        elif self.policy_setup == "widowx_bridge":
            action["gripper"] = (
                2.0 * (raw_action["open_gripper"] > 0.5) - 1.0
            )  # binarize gripper action to 1 (open) and -1 (close)

        action["terminate_episode"] = np.array(
            [0.0] * (self.pred_action_horizon - 1) + [1.0]
        )

        return raw_action, action, video

    def visualize_epoch(
        self,
        predicted_raw_actions: Sequence[np.ndarray],
        images: Sequence[np.ndarray],
        save_path: str,
    ) -> None:
        images = [self._resize_image(image) for image in images]
        ACTION_DIM_LABELS = ["x", "y", "z", "roll", "pitch", "yaw", "grasp"]

        img_strip = np.concatenate(np.array(images[::3]), axis=1)

        # set up plt figure
        figure_layout = [["image"] * len(ACTION_DIM_LABELS), ACTION_DIM_LABELS]
        plt.rcParams.update({"font.size": 12})
        fig, axs = plt.subplot_mosaic(figure_layout)
        fig.set_size_inches([45, 10])

        # plot actions
        pred_actions = np.array(
            [
                np.concatenate(
                    [a["world_vector"], a["rotation_delta"], a["open_gripper"]], axis=-1
                )
                for a in predicted_raw_actions
            ]
        )
        for action_dim, action_label in enumerate(ACTION_DIM_LABELS):
            # actions have batch, horizon, dim, in this example we just take
            # the first action for simplicity
            axs[action_label].plot(
                pred_actions[:, action_dim], label="predicted action"
            )
            axs[action_label].set_title(action_label)
            axs[action_label].set_xlabel("Time in one episode")

        axs["image"].imshow(img_strip)
        axs["image"].set_xlabel("Time in one episode (subsampled)")
        plt.legend()
        plt.savefig(save_path)


if __name__ == "__main__":
    config_path = "config/ft_manipdreamer3d_sim.yaml"
    # pipeline, text_encoder, tokenizer = load_manipdreamer3d_vdm_pipeline(
    #     config_path,
    #     pretrained_path="checkpoints/manipdreamer3d_sim_20250906_075407/checkpoint-18000",
    #     weight_dtype=torch.bfloat16,
    #     device="cuda",
    # )
    # print("Manipdreamer 3d Video Diffusion Model loaded successfully.")
    # path_plan_pipe = ManipulationPathPlanPipeline()
    # manipdreamer3d = ManipDreamer3d(
    #     config=OmegaConf.load(config_path),
    #     vdm_pipe=pipeline,
    #     path_planning_pipe=path_plan_pipe,
    #     text_encoder=text_encoder,
    #     tokenizer=tokenizer,
    #     device="cuda",
    # )
    # print("Manipdreamer 3d Inference Model initialized successfully.")
    fake_image_pair = np.random.randint(0, 255, (2, 128, 128, 3), dtype=np.uint8)
    action_model_1 = ActionModel(
        model_type="resnet",
        resolution=128,
        output_dim=7,
        policy_model_ckpt=None,
        device="cuda",
    )
    fake_action_1 = action_model_1.predict_action(fake_image_pair)
    print("Action Model test run successful, output action shape:", fake_action_1.shape)
    action_model_2 = ActionModel(
        model_type="dinov2_flow",
        resolution=128,
        output_dim=7,
        policy_model_ckpt=None,
        device="cuda",
    )
    fake_action_2 = action_model_2.predict_action(fake_image_pair)
    print("Action Model test run successful, output action shape:", fake_action_2.shape)
    action_model_3 = ActionModel(
        model_type="dinov2_flow_transformer",
        resolution=128,
        output_dim=7,
        policy_model_ckpt=None,
        device="cuda",
    )
    fake_action_3 = action_model_3.predict_action(fake_image_pair)
    print("Action Model test run successful, output action shape:", fake_action_3.shape)
    action_model_4 = ActionModel(
        model_type="dinov2_flow_glu",
        resolution=128,
        output_dim=7,
        policy_model_ckpt=None,
        device="cuda",
    )
    fake_action_4 = action_model_4.predict_action(fake_image_pair)
    print("Action Model test run successful, output action shape:", fake_action_4.shape)
    # print("Action Model loaded successfully.")
    # manipdreamer3d_video_action_model = ManipDreamer3dVideoActionModel(
    #     vdm=manipdreamer3d,
    #     action_model=action_model,
    # )
    # print("Manipdreamer 3d Video Action Model initialized successfully.")
    # observation_path = "sim_example.png"
    # observation = np.array(Image.open(observation_path).convert("RGB"))
    # task_name = "SimplerPutEggplantInBasketScene"
    # task_instruction = "Put the eggplant in basket."
    # actions = manipdreamer3d_video_action_model.sample_actions(
    #     observation={"image_np": observation},
    #     task_name=task_name,
    #     task_instruction=task_instruction,
    # )
