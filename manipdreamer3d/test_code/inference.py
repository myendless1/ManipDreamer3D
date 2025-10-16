"""
This file is to test UNet.
"""

import tqdm
import json
from svd.pipeline_stable_video_diffusion import StableVideoDiffusionPipeline
from svd.unet_spatio_temporal_condition import UNetSpatioTemporalConditionModel
from data_loader.manipdreamer3d_dataset import (
    Manipdreamer3D_Dataset,
    get_inference_condition_disk,
)
from train_code.train_svd import import_pretrained_text_encoder
import os
import shutil
import sys
import urllib.request
import argparse
import imageio
import math
import cv2
from PIL import Image, ImageDraw
import collections
import numpy as np
import random

import torch
from pathlib import Path
from omegaconf import OmegaConf
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration
from diffusers import (
    AutoencoderKLTemporalDecoder,
)
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

# Import files from the local folder
root_path = os.path.abspath(".")
sys.path.append(root_path)


def unet_inference(
    vae,
    unet,
    image_encoder,
    text_encoder,
    tokenizer,
    config,
    accelerator,
    weight_dtype,
    step,
    parent_store_folder=None,
    force_close_flip=False,
    use_ambiguous_prompt=False,
    num_examples=100,
    save_vis=False,
    fixed_radius=False,
    raw_path=False,
):
    # Init
    validation_source_folder = config["validation_img_folder"]

    # Create output directories
    gt_folder = os.path.join(parent_store_folder, "bridge_video_gt")
    ours_folder = os.path.join(parent_store_folder, "bridge_video_ours")
    os.makedirs(gt_folder, exist_ok=True)
    os.makedirs(ours_folder, exist_ok=True)

    # Init the pipeline
    pipeline = StableVideoDiffusionPipeline.from_pretrained(
        config["pretrained_model_name_or_path"],
        vae=accelerator.unwrap_model(vae),
        image_encoder=accelerator.unwrap_model(image_encoder),
        unet=accelerator.unwrap_model(unet),
        revision=None,
        torch_dtype=weight_dtype,
    )
    pipeline = pipeline.to(accelerator.device)
    pipeline.set_progress_bar_config(disable=True)

    # Process first 250 examples
    frames_collection = []
    folders = os.listdir(validation_source_folder)
    random.shuffle(folders)
    folders = folders[:num_examples] if num_examples > 0 else folders
    p_bar = tqdm.tqdm(total=len(folders), desc="Processing videos")
    for idx, image_name in enumerate(folders):
        episode_path = os.path.join(validation_source_folder, image_name)

        # Skip if not a valid episode
        if not os.path.exists(os.path.join(episode_path, "data.json")):
            continue

        # Get tracking input
        try:
            (
                video_frames,
                object_masks,
                gripper_masks,
                frame0_obj_mask,
                frame0_gripper_mask,
                reflected_motion_bucket_id,
                tokenized_prompt,
                gripper_opens,
            ) = get_inference_condition_disk(
                episode_path,
                config,
                tokenizer,
                training=False,
                force_close_flip=force_close_flip,
                use_cache=False,
                save_vis=save_vis,
                fixed_radius=fixed_radius,
                raw_path=raw_path,
            )
            tokenized_prompt = tokenized_prompt.to(accelerator.device).unsqueeze(0)
        except Exception as e:
            print(f"Failed to process {episode_path}: {str(e)}")
            continue

        # Prepare reference image (first frame)
        ref_image = video_frames[0].cpu().numpy()  # (C, H, W)
        ref_image = ((ref_image + 1) / 2 * 255).astype(np.uint8)  # [-1,1] -> [0,255]
        ref_image = Image.fromarray(ref_image.transpose(1, 2, 0))  # CHW -> HWC

        # Get video name from data.json
        with open(os.path.join(episode_path, "data.json"), "r") as f:
            data = json.load(f)
            video_name = data.get("video_name", image_name)

        # Save ground truth video
        save_gt = len(list(Path(episode_path).glob("im_*"))) > 1
        if save_gt:
            gt_video_path = os.path.join(gt_folder, f"{video_name}.mp4")
            gt_frames = [
                (frame.cpu().numpy().transpose(1, 2, 0) * 127.5 + 127.5).astype(
                    np.uint8
                )
                for frame in video_frames
            ]
            imageio.mimsave(gt_video_path, gt_frames, fps=7)
            shutil.copy(
                os.path.join(episode_path, "lang.txt"),
                os.path.join(gt_folder, f"{video_name}.txt"),
            )

        # Motion bucket ID
        if config["motion_bucket_id"] is None:
            raise NotImplementedError("We need a fixed motion_bucket_id in the config")
        else:
            reflected_motion_bucket_id = config["motion_bucket_id"]

        # Call the model for inference
        with torch.autocast("cuda"):
            frames = pipeline(
                ref_image,
                tokenized_prompt,
                config["use_text"],
                text_encoder,
                height=config["height"],
                width=config["width"],
                num_frames=config["video_seq_length"],
                num_inference_steps=config["num_inference_steps"],
                decode_chunk_size=8,
                motion_bucket_id=reflected_motion_bucket_id,
                fps=7,
                noise_aug_strength=config["inference_noise_aug_strength"],
                construct_latent_inputs={
                    "frame0_obj_mask": frame0_obj_mask,
                    "frame0_gripper_mask": frame0_gripper_mask,
                    "object_masks": object_masks,
                    "gripper_masks": gripper_masks,
                    "gripper_opens": gripper_opens,
                },
            ).frames[0]

        # Save generated video
        our_video_path = os.path.join(ours_folder, f"{video_name}.mp4")
        imageio.mimsave(our_video_path, frames, fps=7)
        if save_vis:
            # makedir and save all frames to png
            vis_folder = os.path.join(ours_folder, f"{video_name}_vis")
            os.makedirs(vis_folder, exist_ok=True)
            for i, frame in enumerate(frames):
                frame.save(os.path.join(vis_folder, f"frame_{i:04d}.png"))
        shutil.copy(
            os.path.join(episode_path, "lang.txt"),
            os.path.join(ours_folder, f"{video_name}.txt"),
        )

        frames_collection.append(frames)
        p_bar.update(1)

    # Cleaning process
    del pipeline
    torch.cuda.empty_cache()
    return frames_collection


def execute_inference(
    huggingface_pretrained_path,
    pretrained_path,
    validation_path,
    parent_store_folder,
    use_ambiguous_prompt,
    num_examples,
    save_vis=False,
    fixed_radius=False,
    raw_path=False,
):
    # Check path
    if os.path.exists(parent_store_folder):
        shutil.rmtree(parent_store_folder)
    os.makedirs(parent_store_folder)

    # Load config
    yaml_name = "train_image2video_manipdreamer3d.yaml"

    if pretrained_path is not None:
        yaml_path = os.path.join(pretrained_path, yaml_name)
    else:
        yaml_path = hf_hub_download(
            repo_id=huggingface_pretrained_path, filename=yaml_name
        )

    # Load the config
    print(yaml_path)
    assert os.path.exists(yaml_path)
    base_config = OmegaConf.load(yaml_path)
    base_config["validation_img_folder"] = validation_path

    # Prepare vae, unet, image_
    accelerator = Accelerator(
        gradient_accumulation_steps=base_config["gradient_accumulation_steps"],
        mixed_precision=base_config["mixed_precision"],
        log_with=base_config["report_to"],
        project_config=ProjectConfiguration(
            project_dir=base_config["output_dir"],
            logging_dir=Path(base_config["output_dir"], base_config["logging_name"]),
        ),
    )
    feature_extractor = CLIPImageProcessor.from_pretrained(
        base_config["pretrained_model_name_or_path"],
        subfolder="feature_extractor",
        revision=None,
    )
    image_encoder = CLIPVisionModelWithProjection.from_pretrained(
        base_config["pretrained_model_name_or_path"],
        subfolder="image_encoder",
        revision=None,
        variant="fp16",
    )
    vae = AutoencoderKLTemporalDecoder.from_pretrained(
        base_config["pretrained_model_name_or_path"],
        subfolder="vae",
        revision=None,
        variant="fp16",
    )
    unet = UNetSpatioTemporalConditionModel.from_pretrained(
        pretrained_path if pretrained_path is not None else huggingface_pretrained_path,
        subfolder="unet",
        low_cpu_mem_usage=True,
    )

    # For text
    tokenizer = AutoTokenizer.from_pretrained(
        base_config["pretrained_tokenizer_name_or_path"],
        subfolder="tokenizer",
        revision=None,
        use_fast=False,
    )
    # Clip Text Encoder
    text_encoder_cls = import_pretrained_text_encoder(
        base_config["pretrained_tokenizer_name_or_path"], revision=None
    )
    text_encoder = text_encoder_cls.from_pretrained(
        base_config["pretrained_tokenizer_name_or_path"],
        subfolder="text_encoder",
        revision=None,
        variant=None,
    )

    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    # Move models to accelerator
    vae.requires_grad_(False)
    image_encoder.requires_grad_(False)
    unet.requires_grad_(False)
    text_encoder.requires_grad_(False)

    vae.to(accelerator.device, dtype=weight_dtype)
    image_encoder.to(accelerator.device, dtype=weight_dtype)
    text_encoder.to(accelerator.device, dtype=weight_dtype)

    ##########################################################################

    # Execute inference
    generated_frames = unet_inference(
        vae,
        unet,
        image_encoder,
        text_encoder,
        tokenizer,
        base_config,
        accelerator,
        weight_dtype,
        step="",
        parent_store_folder=parent_store_folder,
        force_close_flip=True,
        use_ambiguous_prompt=use_ambiguous_prompt,
        num_examples=num_examples,
        save_vis=save_vis,
        fixed_radius=fixed_radius,
        raw_path=raw_path,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Simple example of a ControlNet training script."
    )
    parser.add_argument(
        "--huggingface_pretrained_path",
        type=str,
        default="HikariDawn/This-and-That-1.1",
        help="Path to the unet folder path.",
    )
    parser.add_argument(
        "--pretrained_path",
        type=str,
        default=None,
        help="Path to the unet folder path.",
    )
    parser.add_argument(
        "--validation_path",
        type=str,
        default="__assets__/validation_videos/",
        help="Sample dataset path, default to the Bridge example.",
    )
    parser.add_argument(
        "--parent_store_folder",
        type=str,
        default="result/",
        help="Path to the store result folder.",
    )
    parser.add_argument(
        "--use_ambiguous_prompt",
        type=str,
        default=False,
        help='Whether we will use action verb + "this to there" ambgiguous prompt combo.',
    )
    parser.add_argument(
        "--DEBUG",
        action="store_true",
        help="Whether to run in debug mode, which will wait for the debugger to attach.",
    )
    parser.add_argument(
        "--save_vis",
        action="store_true",
        help="Whether to save the masks for visualization.",
    )
    parser.add_argument(
        "--fixed_radius",
        action="store_true",
        help="Whether to use fixed radius for constructing the mask.",
    )
    parser.add_argument(
        "--raw_path",
        action="store_true",
        help="Whether to use fixed radius for constructing the mask.",
    )
    args = parser.parse_args()

    if args.DEBUG:
        import debugpy

        debugpy.listen(("localhost", 5678))
        print("Waiting for debugger attach")
        debugpy.wait_for_client()
        debugpy.breakpoint()

    # File Setting
    huggingface_pretrained_path = args.huggingface_pretrained_path
    pretrained_path = args.pretrained_path
    validation_path = args.validation_path
    parent_store_folder = args.parent_store_folder
    use_ambiguous_prompt = args.use_ambiguous_prompt

    # Execution
    execute_inference(
        huggingface_pretrained_path,
        pretrained_path,
        validation_path,
        parent_store_folder,
        use_ambiguous_prompt,
        num_examples=-1,
        save_vis=args.save_vis,
        fixed_radius=args.fixed_radius,
        raw_path=args.raw_path,
    )

    print("All finished!!!")
