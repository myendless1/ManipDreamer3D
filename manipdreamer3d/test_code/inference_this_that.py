"""
This file is to test UNet and GestureNet.
"""

from utils.optical_flow_utils import flow_to_image, filter_uv, bivariate_Gaussian
from svd.pipeline_stable_video_diffusion_controlnet import (
    StableVideoDiffusionControlNetPipeline,
)
from svd.temporal_controlnet import ControlNetModel
from svd.pipeline_stable_video_diffusion import StableVideoDiffusionPipeline
from svd.unet_spatio_temporal_condition import UNetSpatioTemporalConditionModel
from data_loader.manipdreamer3d_dataset import tokenize_captions
from train_code.train_svd import import_pretrained_text_encoder
import json
import os
import shutil
import sys
import urllib.request
import argparse
import imageio
import math
import cv2
import imageio
from PIL import Image
import collections
import numpy as np
from tqdm import tqdm

import torch
from pathlib import Path
from omegaconf import OmegaConf
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration
from diffusers import (
    AutoencoderKLTemporalDecoder,
    DDPMScheduler,
)
from diffusers.utils import (
    check_min_version,
    is_wandb_available,
    load_image,
    export_to_video,
)
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, PretrainedConfig


# Import files from the local folder
root_path = os.path.abspath(".")
sys.path.append(root_path)

# For the 2D dilation
blur_kernel = bivariate_Gaussian(99, 10, 10, 0, grid=None, isotropic=True)


def get_thisthat_sam(config, input_dir, store_dir=None, flip=False, verbose=False):
    """
    Args:
        config: Configuration dictionary
        input_dir (str): Path to the episode directory
        store_dir (str): Optional directory to store visualization
        flip (bool): Whether to flip the images horizontally
        verbose (bool): Whether to print debug information
    Returns:
        tuple: (thisthat_condition, reflected_motion_bucket_id, controlnet_image_index, coordinate_values)
    """
    episode_path = Path(input_dir)

    # Load metadata from data.json
    extra_info = json.load(open(episode_path / "data.json", "r"))
    action_start = extra_info["action_start"]
    action_end = extra_info["action_end"]
    gripper_opens = extra_info["gripper_opens"]

    # Get intrinsic and extrinsic parameters
    if "intrinsic" in extra_info.keys() and "extrinsic" in extra_info.keys():
        frame0_intrinsic = extra_info["intrinsic"]
        frame0_extrinsic = extra_info["extrinsic"]
        if len(np.array(frame0_intrinsic).shape) == 3:
            frame0_intrinsic = frame0_intrinsic[0]
            frame0_extrinsic = frame0_extrinsic[0]
    else:
        frame0_intrinsic = [
            [521.4525146484375, 0.0, 259.0],
            [0.0, 521.6344604492188, 196.0],
            [0.0, 0.0, 1.0],
        ]
        frame0_extrinsic = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]

    # Read video frames
    image_frames = episode_path.glob("im_*.png")
    image_frames = sorted(
        image_frames,
        key=lambda x: int(str(x).split("/")[-1].split(".")[0].replace("im_", "")),
    )
    first_frame_path = str(image_frames[0])
    org_height, org_width = Image.open(first_frame_path).size
    sample_img = np.array(Image.open(first_frame_path))

    # Read object trajectory if available
    object_points2d = (
        extra_info["object_trajectory"]
        if "object_trajectory" in extra_info.keys()
        else None
    )

    # Initialize the condition tensor
    thisthat_condition = np.zeros(
        (
            config["video_seq_length"],
            config["conditioning_channels"],
            config["height"],
            config["width"],
        ),
        dtype=np.float32,
    )

    # Init the image
    org_height, org_width, _ = sample_img.shape

    # Prepare masking
    controlnet_image_index = []
    coordinate_values = []

    Lines = [
        [6, *object_points2d[action_start]],
        [10, *object_points2d[action_end]],
    ]

    for idx in range(len(Lines)):
        frame_idx, horizontal, vertical = Lines[idx]
        frame_idx, vertical, horizontal = (
            int(frame_idx),
            int(float(vertical)),
            int(float(horizontal)),
        )

        # Read the mask frame idx
        controlnet_image_index.append(frame_idx)
        coordinate_values.append((vertical, horizontal))

        # Init the base image
        base_img = np.zeros((org_height, org_width, 3)).astype(
            np.float32
        )  # Use the original image size
        base_img.fill(255)

        # Draw square around the target position
        dot_range = 10  # Diameter
        for i in range(-1 * dot_range, dot_range + 1):
            for j in range(-1 * dot_range, dot_range + 1):
                dil_vertical, dil_horizontal = vertical + i, horizontal + j
                if (0 <= dil_vertical and dil_vertical < base_img.shape[0]) and (
                    0 <= dil_horizontal and dil_horizontal < base_img.shape[1]
                ):
                    if idx == 0:
                        base_img[dil_vertical][dil_horizontal] = [
                            0,
                            0,
                            255,
                        ]  # The first point should be red
                    else:
                        # The second point should be green to distinguish the
                        # first point
                        base_img[dil_vertical][dil_horizontal] = [0, 255, 0]

        # Dilate
        if config["dilate"]:
            base_img = cv2.filter2D(base_img, -1, blur_kernel)

        #######################################################################
        # The core pipeline of processing is: Dilate -> Resize -> Range Shift
        # -> Transpose Shape -> Store

        # Resize frames  Don't use negative and don't resize in [0,1]
        base_img = cv2.resize(
            base_img, (config["width"], config["height"]), interpolation=cv2.INTER_CUBIC
        )

        # Flip the image for aug if needed
        if flip:
            base_img = np.fliplr(base_img)

        # Channel Transform and Range Shift
        if config["conditioning_channels"] == 3:
            # Map to [0, 1] range
            if (
                store_dir is not None and verbose
            ):  # For the first frame condition visualization
                cv2.imwrite(
                    os.path.join(store_dir, "condition_TT" + str(idx) + ".png"),
                    base_img,
                )
            base_img = base_img / 255.0

        else:
            raise NotImplementedError()

        # ReOrganize shape
        base_img = base_img.transpose(2, 0, 1)  # hwc -> chw

        # Check the min max value range
        # if verbose:
        #     print("{} min, max range value is {} - {}".format(intput_dir, np.min(base_img), np.max(base_img)))

        # Write base img based on frame_idx
        # Only the first frame, the rest is 0 initialized
        thisthat_condition[frame_idx] = base_img

    ##########################################################################

    if config["motion_bucket_id"] is None:
        # take the motion to stats collected before
        reflected_motion_bucket_id = 200
    else:
        reflected_motion_bucket_id = config["motion_bucket_id"]

    # print("Motion Bucket ID is ", reflected_motion_bucket_id)
    return (
        thisthat_condition,
        reflected_motion_bucket_id,
        controlnet_image_index,
        coordinate_values,
    )


def gesturenet_inference(
    vae,
    unet,
    controlnet,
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
):

    # Init
    validation_source_folder = config["validation_img_folder"]

    # Create bridge_video_ours and bridge_video_gt subfolders
    bridge_video_ours_folder = os.path.join(parent_store_folder, "bridge_video_ours")
    bridge_video_gt_folder = os.path.join(parent_store_folder, "bridge_video_gt")
    os.makedirs(bridge_video_ours_folder, exist_ok=True)
    os.makedirs(bridge_video_gt_folder, exist_ok=True)

    # Init the pipeline
    pipeline = StableVideoDiffusionControlNetPipeline.from_pretrained(
        config["pretrained_model_name_or_path"],
        # Still based on regular SVD config
        vae=vae,
        image_encoder=image_encoder,
        unet=unet,
        revision=None,  # Set None directly now
        torch_dtype=weight_dtype,
    )
    pipeline = pipeline.to(accelerator.device)
    pipeline.set_progress_bar_config(disable=True)

    # Process all image in the folder
    frames_collection = []
    for image_name in tqdm(sorted(os.listdir(validation_source_folder))):
        if accelerator.is_main_process:
            # We'll only create the output video file, no need for intermediate
            # folders
            output_ours_video_path = os.path.join(
                bridge_video_ours_folder, f"{image_name}.mp4"
            )
            output_gt_video_path = os.path.join(
                bridge_video_gt_folder, f"{image_name}.mp4"
            )

        if not os.path.isdir(os.path.join(validation_source_folder, image_name)):
            print(f"Skipping {image_name} as it is not a directory.")
            continue
        image_paths = os.listdir(os.path.join(validation_source_folder, image_name))
        image_paths = sorted(
            [f for f in image_paths if f.startswith("im_") and f.endswith(".png")]
        )
        if len(image_paths) == 0:
            print(f"No valid images found in {image_name}. Skipping.")
            continue
        ref_image = load_image(
            os.path.join(validation_source_folder, image_name, image_paths[0])
        )  # [0, 255] Range
        ref_image = ref_image.resize((config["width"], config["height"]))

        # Prepare text prompt
        if config["use_text"]:
            # Read the file
            file_path = os.path.join(validation_source_folder, image_name, "lang.txt")
            file = open(file_path, "r")
            prompt = file.readlines()[0]  # Only read the first line
            if use_ambiguous_prompt:
                prompt = prompt.split(" ")[0] + " this to there"
                print("We are creating ambiguous prompt, which is: ", prompt)
        else:
            prompt = ""
        # Use the same tokenize process as the dataset preparation stage
        tokenized_prompt = (
            tokenize_captions(prompt, tokenizer, config, is_train=False)
            .unsqueeze(0)
            .to(accelerator.device)
        )  # Use unsqueeze to expand dim

        # Flip the image by chance (it is needed to check whether there is any
        # object position words [left|right] in the prompt text)
        flip = False
        # force_close_flip is True in testing time; else, we cannot match in
        # the same standard
        if not force_close_flip:
            if random.random() < config["flip_aug_prob"]:
                if config["use_text"]:
                    # Cannot have position word, like left and right (up and
                    # down is ok)
                    if prompt.find("left") == -1 and prompt.find("right") == -1:
                        flip = True
                else:
                    flip = True
            if flip:
                print("Use flip in validation!")
                ref_image = ref_image.transpose(Image.FLIP_LEFT_RIGHT)

        if config["data_loader_type"] == "thisthat":
            (
                condition_img,
                reflected_motion_bucket_id,
                controlnet_image_index,
                coordinate_values,
            ) = get_thisthat_sam(
                config,
                os.path.join(validation_source_folder, image_name),
                flip=flip,
                store_dir=None,
                verbose=False,
            )
        else:
            raise NotImplementedError("We don't support such data loader type")

        # Call the pipeline
        with torch.autocast("cuda"):
            frames = pipeline(
                image=ref_image,
                condition_img=condition_img,  # numpy [0,1] range
                controlnet=accelerator.unwrap_model(controlnet),
                prompt=tokenized_prompt,
                use_text=config["use_text"],
                text_encoder=text_encoder,
                height=config["height"],
                width=config["width"],
                num_frames=config["video_seq_length"],
                decode_chunk_size=8,
                motion_bucket_id=reflected_motion_bucket_id,
                num_inference_steps=config["num_inference_steps"],
                max_guidance_scale=config["inference_max_guidance_scale"],
                fps=7,
                use_instructpix2pix=config["use_instructpix2pix"],
                noise_aug_strength=config["inference_noise_aug_strength"],
                controlnet_conditioning_scale=config["outer_conditioning_scale"],
                inner_conditioning_scale=config["inner_conditioning_scale"],
                # False in inference
                guess_mode=config["inference_guess_mode"],
                image_guidance_scale=config["image_guidance_scale"],
            ).frames[0]

        # Convert frames to numpy array and save as MP4
        ours_frames = [np.array(frame) for frame in frames]

        imageio.mimwrite(output_ours_video_path, ours_frames, fps=7, quality=10)

        # Save ground truth video
        # Get all im_*.png files in the directory
        gt_image_folder = os.path.join(validation_source_folder, image_name)
        gt_images = sorted(
            [
                f
                for f in os.listdir(gt_image_folder)
                if f.startswith("im_") and f.endswith(".png")
            ]
        )

        # Calculate step size to uniformly select config["video_seq_length"]
        # frames
        indices = np.linspace(
            0, len(gt_images) - 1, config["video_seq_length"], dtype=np.int32
        ).tolist()
        selected_images = [gt_images[i] for i in indices]

        # Read selected images and resize
        gt_frames = []
        for img_name in selected_images:
            img_path = os.path.join(gt_image_folder, img_name)
            img = Image.open(img_path).resize((config["width"], config["height"]))
            gt_frames.append(np.array(img))

        # Save as MP4
        imageio.mimwrite(output_gt_video_path, gt_frames, fps=7, quality=10)

        frames_collection.append(frames)

    # Cleaning process
    del pipeline
    torch.cuda.empty_cache()

    return frames_collection  # Return result based on the need


def execute_inference(
    huggingface_pretrained_path,
    model_type,
    validation_path,
    parent_store_folder,
    use_ambiguous_prompt,
):

    # Check path
    if os.path.exists(parent_store_folder):
        shutil.rmtree(parent_store_folder)
    os.makedirs(parent_store_folder)

    # Read the yaml setting files (Very important for loading hyperparamters
    # needed)
    if not os.path.exists(huggingface_pretrained_path):
        yaml_download_path = hf_hub_download(
            repo_id=huggingface_pretrained_path,
            subfolder="unet",
            filename="train_image2video.yaml",
        )
        if model_type == "GestureNet":
            yaml_download_path = hf_hub_download(
                repo_id=huggingface_pretrained_path,
                subfolder="gesturenet",
                filename="train_image2video_gesturenet.yaml",
            )
    else:  # If the path is a local path we can concatenate it here
        yaml_download_path = os.path.join(
            huggingface_pretrained_path, "unet", "train_image2video.yaml"
        )
        if model_type == "GestureNet":
            yaml_download_path = os.path.join(
                huggingface_pretrained_path,
                "gesturenet",
                "train_image2video_gesturenet.yaml",
            )

    # Load the config
    assert os.path.exists(yaml_download_path)
    base_config = OmegaConf.load(yaml_download_path)

    # Other Settings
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
    )  # This instance has now weight, they are just seeting file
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
        huggingface_pretrained_path,
        subfolder="unet",
        low_cpu_mem_usage=True,
        # variant = "fp16",
    )

    # For text ..............................................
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

    # Move vae + image_encoder to gpu and cast to weight_dtype
    vae.requires_grad_(False)
    image_encoder.requires_grad_(False)
    unet.requires_grad_(False)  # Will switch back at the end
    text_encoder.requires_grad_(False)

    # Move to accelerator
    vae.to(accelerator.device, dtype=weight_dtype)
    image_encoder.to(accelerator.device, dtype=weight_dtype)
    text_encoder.to(accelerator.device, dtype=weight_dtype)

    # For GestureNet
    if model_type == "GestureNet":
        # There is no need to cast unet in unet training, only needed in
        # controlnet one
        unet.to(accelerator.device, dtype=weight_dtype)

        # Handle the Controlnet first from UNet
        gesturenet = ControlNetModel.from_pretrained(
            huggingface_pretrained_path,
            subfolder="gesturenet",
            low_cpu_mem_usage=True,
            variant=None,
        )

        gesturenet.requires_grad_(False)
        gesturenet.to(accelerator.device)
    ##########################################################################

    # Execution

    # Prepare the iterative calling
    if model_type == "GestureNet":
        generated_frames = gesturenet_inference(
            vae,
            unet,
            gesturenet,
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
        )

    else:
        raise NotImplementedError("model_type is no the predefined choices we provide!")

    ##########################################################################


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Simple example of a ControlNet training script."
    )
    parser.add_argument(
        "--model_type",
        type=str,
        default="GestureNet",
        help='"UNet" for VL (vision language) / "GestureNet" for VGL (vision gesture language)',
    )
    parser.add_argument(
        "--huggingface_pretrained_path",
        type=str,
        default="HikariDawn/This-and-That-1.1",
        help="Path to the unet folder path.",
    )
    parser.add_argument(
        "--validation_path",
        type=str,
        default="eval_metrics/validation_videos",
        help="Sample dataset path, default to the Bridge example.",
    )
    parser.add_argument(
        "--parent_store_folder",
        type=str,
        default="eval_metrics/inference_results_thisthat/",
        help="Path to the store result folder.",
    )
    parser.add_argument(
        "--use_ambiguous_prompt",
        type=str,
        default=False,
        help='Whether we will use action verb + "this to there" ambgiguous prompt combo.',
    )
    args = parser.parse_args()

    # File Setting
    model_type = args.model_type
    huggingface_pretrained_path = args.huggingface_pretrained_path
    # validation_path Needs to have subforder for each instance.
    # Each instance requries "im_0.jpg" for the first image; data.txt for the
    # gesture position; lang.txt for the language
    validation_path = args.validation_path
    parent_store_folder = args.parent_store_folder
    use_ambiguous_prompt = args.use_ambiguous_prompt

    # Execution
    # import debugpy; debugpy.listen(("localhost", 5678)); print("Waiting for debugger attach"); debugpy.wait_for_client();
    execute_inference(
        huggingface_pretrained_path,
        model_type,
        validation_path,
        parent_store_folder,
        use_ambiguous_prompt,
    )

    print("All finished!!!")
