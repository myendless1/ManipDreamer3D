from torchvision import transforms
from einops import rearrange
import imageio
from transformers import CLIPTextModel, CLIPTokenizer, CLIPTokenizerFast
from .policy import ResNet18Policy
from policy_model.manipdreamer3d_policy import load_manipdreamer3d_vdm_pipeline
from PIL import Image
import torch
import pickle
import numpy as np
import subprocess
import time
from termcolor import cprint, colored
import logging
import shutil
import tqdm
import argparse
import os
import sys
import pathlib

sys.path.append("./")
# from rlbench_env import RLBenchEnv, RLBenchActionMode, RLBenchObservationConfig
# from helpers.gymnasium import VideoWrapper
# from helpers.common import Logger, save_frames_as_video
# from helpers.graphics import EEpose

print("np.__version__:", np.__version__)

# from vla import load_vgmvla


def recreate_directory(directory_path):
    if os.path.exists(directory_path):
        shutil.rmtree(directory_path)
    os.makedirs(directory_path, exist_ok=True)


class VideoPolicy:
    def __init__(self, args):
        from config import config, init_config

        init_config(int(2))
        self.args = args
        self.interval = args.interval
        self.ddim_steps = args.ddim_steps
        self.device = f"cuda:{args.cuda}"
        self.video_model = load_manipdreamer3d_vdm_pipeline(
            args.config_path, args.pretrained_vdm_path, weight_dtype=torch.bfloat16
        )
        self.video_model.to(f"cuda:{args.cuda}").eval()
        self.action_model = ResNet18Policy(3, 7)
        self.load_action_model(args)
        self.transforms = transforms.Compose(
            [
                transforms.Resize((128, 128)),
                transforms.ToTensor(),
            ]
        )
        self.load_text_models(args)

        name_path = "./rlb_policy/names.pkl"
        with open(name_path, "rb") as f:
            names = pickle.load(f)
        self.names = names

    def load_text_models(self, args):
        pretrained_model = "../openai/clip-vit-base-patch32"
        self.tokenizer = CLIPTokenizer.from_pretrained(
            pretrained_model, local_files_only=True
        )
        text_encoder = CLIPTextModel.from_pretrained(
            pretrained_model, local_files_only=True
        )
        text_encoder.requires_grad_(False)
        text_encoder.eval()
        text_encoder.cuda(f"cuda:{args.cuda}")
        self.text_encoder = text_encoder

    def load_action_model(self, args):
        path = "policy_model/checkpoints/policy_latest.pth"
        state_dict = torch.load(path, map_location=f"cuda:{args.cuda}")
        # import pdb; pdb.set_trace()
        self.action_model.load_state_dict(state_dict, strict=False)
        self.action_model.to(f"cuda:{args.cuda}").eval()

    def encode_batch_text(self, batch_text):
        device = self.device
        batch_text_ids = self.tokenizer(
            batch_text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=64,
        )
        input_ids = batch_text_ids.input_ids.to(device)
        attention_mask = batch_text_ids.attention_mask.to(device)
        batch_text_embed = self.text_encoder(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state.detach()
        batch_text_embed = batch_text_embed.masked_fill(
            ~attention_mask.unsqueeze(-1).bool(), 0
        )
        return batch_text_embed

    def init(self):
        self.step = 0

    def predict_action(
        self,
        image,
        prompt,
        unnorm_key="rlbench",
        cfg_scale=1.5,
        use_ddim=True,
        num_ddim_steps=5,
    ):
        image = self.transforms(image)
        image = image.unsqueeze(0).to(self.device)
        prompt_embeds = self.encode_batch_text([prompt])
        task_ids = self.names[prompt]
        task_ids = torch.tensor(task_ids)[None].to(self.device)
        if self.step % self.interval == 0:
            video = self.video_model.sample(
                batch_size=1,
                x_cond=image,
                task_embed=prompt_embeds,
            )
            # import pdb; pdb.set_trace()
            self.pred_video = rearrange(video, "b (n c) h w -> b n c h w", c=3)
        if self.step == 0:
            # save video
            video = self.pred_video.clone()
            video = video.cpu().detach().numpy()
            video = np.transpose(video[0], (0, 2, 3, 1))
            video = np.clip(video, 0, 1)
            video = (video * 255).astype(np.uint8)
            video = [video[i] for i in range(video.shape[0])]
            save_video_path = os.path.join("./tmp.mp4")
            # import pdb; pdb.set_trace()
            imageio.mimwrite(save_video_path, video, fps=1)
            # print(f"Video saved to {save_video_path}")

        image = torch.stack(
            [image, self.pred_video[:, self.step % self.interval]], dim=1
        )
        action = self.action_model(image, None, task_ids)
        action = action.cpu().detach().numpy()
        self.step += 1
        return action, None
        # import pdb; pdb.set_trace()


def model_load(args):
    model = VideoPolicy(args)
    # model.to(f'cuda:{args.cuda}').eval()
    return model


def model_predict(model, image, prompt):
    actions, _ = model.predict_action(
        image,
        prompt,
        unnorm_key="rlbench",
        cfg_scale=1.5,
        use_ddim=True,
        num_ddim_steps=5,
    )
    return actions


def cal_cos(a, b):
    dot_product = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    cosine_similarity = dot_product / (norm_a * norm_b + 1e-7)
    return cosine_similarity


def main(args):
    # Report the arguments
    policy_model / checkpoints / policy_latest.pth(
        f'Running {colored(__file__, "red")} with arguments:'
    )
    logging.info(f"task name: {args.task_name}")
    logging.info(f"VGM base setting: {args.vgm_base_path}")
    logging.info(f"Evaluating checkpoint: {args.saved_model_path}")
    logging.info(f"number of episodes: {args.num_episodes}")
    logging.info(f"result directory: {args.result_dir}")
    logging.info(f"replay data directory: {args.replay_data_dir}")
    logging.info(f"exp name: {args.exp_name}")
    logging.info(f"actions steps: {args.model_action_steps}")
    logging.info(f"replay or predict: {args.replay_or_predict}")
    logging.info(f"max steps: {args.max_steps}")
    logging.info(f"cuda used: {args.cuda}")
    # cprint('-' * os.get_terminal_size().columns, 'cyan')

    action_mode = RLBenchActionMode.eepose_then_gripper_action_mode(absolute=True)
    obs_config = RLBenchObservationConfig.single_view_config(
        camera_name="front", image_size=(224, 224)
    )
    env = RLBenchEnv(
        task_name=args.task_name,
        action_mode=action_mode,
        obs_config=obs_config,
        point_cloud_camera_names=["front"],
        cinematic_record_enabled=True,
        headless=True,
    )
    env = VideoWrapper(env)
    # raise f"{args.task_name} has been created."
    if args.replay_or_predict == "predict":
        args.result_dir = os.path.join(
            args.result_dir,
            f"predict_results_interval{args.interval}_ddim{args.ddim_steps}",
        )
    elif args.replay_or_predict == "replay":
        args.result_dir = os.path.join(args.result_dir, "replay_results")

    if args.exp_name is None:
        args.exp_name = args.task_name

    video_dir = os.path.join(args.result_dir, args.task_name, "videos")
    recreate_directory(video_dir)

    success_num = 0

    # #----------- for model predict
    if args.replay_or_predict == "predict":
        print("args : ", args)
        model = model_load(args)
        episode_length = args.max_steps

    t1 = time.time()
    pre_time = 0
    step_time = 0
    cnt = 0
    for i in range(args.num_episodes):
        logging.info(
            f'episode: {colored(i, "red")}, steps: {colored(episode_length, "red")}'
        )

        try:
            logging.info("Loading enironment ...")
            obs_dict = env.reset()
            terminated = False
            rewards = 0
            success = False
        except BaseException:
            logging.info("Error: Loading enironment fail.")
        images = []
        model.init()
        for j in range(episode_length):
            # # #----------- for model predict
            if args.replay_or_predict == "predict":
                logging.info("Prediction action ...")
                image = obs_dict["image"]
                image = Image.fromarray(image)
                images.append(image)
                robot_state = obs_dict["robot_state"]
                prompt = env.text
                t2 = time.time()
                action = model_predict(model, image, prompt)[0]

                pre_time += (time.time() - t2) / 60

                action[:3] += robot_state[7:10]  # TODO 是不是有问题
                gripper_open = action[-1]
                action = EEpose.pose_6DoF_to_7DoF(action[:-1])
                action = np.append(action, gripper_open)
                print(j, "  :", action)

            t3 = time.time()

            try:
                logging.info("Running env.step(action)...")
                obs_dict, reward, terminated, truncated, info = env.step(action)

                step_time += (time.time() - t3) / 60

                cnt += 1

                rewards += reward
                success = success or bool(reward)
            except BaseException:
                logging.info("Error running env.step(action). Note as fail.")
            if terminated or truncated or success:
                break

        if success:
            success_num += 1

        image_dir = os.path.join(
            args.result_dir, args.task_name, args.exp_name, "images", f"episode{i}"
        )
        env.tr.record_end(env.unwrapped.env.rlbench_task_env._scene)
        video_save_path = os.path.join(
            video_dir, f"episode{i}_video_cinematic_{success}.mp4"
        )
        env.tr.save(video_save_path, "cinematic video")
        save_frames_as_video(
            images,
            os.path.join(video_dir, f"episode{i}_video_observation_{success}.mp4"),
        )
        logging.info(f"video saved to {video_dir}")
        logging.info(f"episode{i}_{success}")

        try:
            subprocess.Popen(
                [
                    "ffmpeg",
                    "-loglevel",
                    "quiet",
                    "-i",
                    video_save_path,
                    "-vcodec",
                    "libx264",
                    "-acodec",
                    "aac",
                    os.path.join(
                        video_dir, f"episode{i}_video_cinematic_{success}_h264.mp4"
                    ),
                ]
            )
            subprocess.Popen(
                [
                    "ffmpeg",
                    "-loglevel",
                    "quiet",
                    "-i",
                    os.path.join(
                        video_dir, f"episode{i}_video_observation_{success}.mp4"
                    ),
                    "-vcodec",
                    "libx264",
                    "-acodec",
                    "aac",
                    os.path.join(
                        video_dir, f"episode{i}_video_observation_{success}_h264.mp4"
                    ),
                ]
            )
        except Exception as e:
            print(f"Error starting ffmpeg processes: {e}")

    t4 = time.time()

    logging.info(
        f"Finished. {args.task_name} * {args.num_episodes}. Success rate {success_num/args.num_episodes*100}%"
    )
    with open(
        os.path.join(args.result_dir, f"{args.exp_name}_success_rate.txt"),
        "a",
        encoding="utf-8",
    ) as file:
        file.write(
            f"Finished. {args.task_name} * {args.num_episodes}. Success rate {success_num/args.num_episodes*100}%, All_episodes_time: {(t4-t1)/60},  Average model inference time: {pre_time/cnt} ,  Average env step time: {step_time/cnt}, Cnt: {cnt} \n"
        )

    logging.info(
        f"All_episodes_time: {(t4-t1)/60},  Average model inference time: {pre_time/cnt} ,  Average env step time: {step_time/cnt}, Cnt: {cnt}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--replay-data-dir",
        type=str,
        default="/home/cx/ch_collect_keypoints_rlbench/for_rlds",
    )
    parser.add_argument("--task-name", type=str, default="close_box")
    parser.add_argument("--replay-or-predict", type=str, default="predict")
    parser.add_argument("--exp-name", type=str, default="exp")
    parser.add_argument("--num-episodes", type=int, default=3)
    parser.add_argument("--model-action-steps", type=str, default="15")
    parser.add_argument(
        "--result-dir", type=str, default="/home/cx/ch_collect_keypoints_rlbench"
    )
    parser.add_argument("--cuda", type=str, default="0")
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--hf-token", type=str, default="")
    parser.add_argument("--action_dim", type=int, default=7)
    parser.add_argument("--vgm_param_mode", type=str, default="freeze")
    parser.add_argument(
        "--vgm_base_path",
        type=str,
        default="/aifs4su/mmcode/worldm/RoboCrafter/save_checkpoints/ww_training_128_4frame_v1.0_rt1_4frame/checkpoints/epoch=74-step=600.ckpt",
    )
    parser.add_argument("--action_model_type", type=str, default="DiT-S")
    parser.add_argument(
        "--saved_model_path",
        type=str,
        default="/aifs4su/mmcode/worldm/videoact/VgmACT/V2_DiTS_freeze_128vgm_rlbench10_20250407_164332--image_aug/checkpoints/step-010000-epoch-294-loss=0.0044.pt",
    )
    parser.add_argument("--ddim_steps", type=int, default=100)
    parser.add_argument("--interval", type=int, default=1)
    parser.add_argument(
        "--config-path", type=str, default="config/ft_manipdreamer3d_sim.yaml"
    )
    parser.add_argument(
        "--pretrained-vdm-path",
        type=str,
        default="checkpoints/manipdreamer3d_sim_20250906_075407/checkpoint-18000",
    )
    main(parser.parse_args())
