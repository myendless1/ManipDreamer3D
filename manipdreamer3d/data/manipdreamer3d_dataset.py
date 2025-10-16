import os, sys
import json
import cv2
import math
import numpy as np
import random
from PIL import Image
import torch
from pathlib import Path
from torch.utils.data import Dataset
import open3d as o3d

# Import files from the local folder
root_path = os.path.abspath('.')
sys.path.append(root_path)
from manipdreamer3d.utils.img_utils import resize_with_antialiasing, numpy_to_pt
from manipdreamer3d.utils.pose_utils import points2uv
from manipdreamer3d.utils.latent_utils import totensor
from manipdreamer3d.utils import update_config


def tokenize_captions(prompt, tokenizer, config, is_train=True):
    '''
        Tokenize text prompt be prepared tokenizer from SD2.1
    '''

    captions = []
    if random.random() < config["empty_prompts_proportion"]:
        captions.append("")
    elif isinstance(prompt, str):
        captions.append(prompt)
    elif isinstance(prompt, (list, np.ndarray)):
        # take a random caption if there are multiple
        captions.append(random.choice(prompt) if is_train else prompt[0])
    else:
        raise ValueError(
            f"Caption column should contain either strings or lists of strings."
        )

    inputs = tokenizer(
        captions, max_length = tokenizer.model_max_length, padding="max_length", truncation=True, return_tensors="pt"
    )
    return inputs.input_ids[0]

class Manipdreamer3D_Dataset(Dataset):
    '''
        Video Dataset to load sequential frames for training with needed pre-processing and process with optical flow
    '''

    def __init__(self, config, device, tokenizer=None, split="train"):
        # Attribute variables
        self.config = config
        self.device = device
        self.tokenizer = tokenizer

        # Obtain values
        self.video_seq_length = config["video_seq_length"]
        self.height = config["height"]
        self.width = config["width"]

        # Process data
        self.video_lists = []
        for dataset_path in config["dataset_path"]:
            # split the dataset into train and validation
            if os.path.exists(os.path.join(dataset_path, "train_test_split.json")):
                with open(os.path.join(dataset_path, "train_test_split.json"), "r") as f:
                    train_test_split = json.load(f)
                vids = train_test_split["train"] if split == "train" else train_test_split["val"] if split == "val" else train_test_split["train"] + train_test_split["val"]
                self.video_lists.extend([os.path.join(dataset_path, v) for v in vids])
            else:
                video_lists = []
                for video_name in sorted(os.listdir(dataset_path)):
                    if os.path.exists(os.path.join(dataset_path, video_name, "FAIL")):
                        continue
                    if not os.path.exists(os.path.join(dataset_path, video_name, "data.json")):
                        continue
                    video_lists.append(os.path.join(dataset_path, video_name))
                # If no split file, randomly split the dataset into train and validation
                random.shuffle(video_lists)
                split_idx = int(len(video_lists) * 0.9)
                if split == "train":
                    self.video_lists.extend(video_lists[:split_idx])
                elif split == "val":
                    self.video_lists.extend(video_lists[split_idx:])
                else:
                    print(f"input split: {split}. We will use all episodes.")
                    self.video_lists.extend(video_lists)
                train_test_split = {
                    "train": [video.split("/")[-1] for video in video_lists[:split_idx]],
                    "val": [video.split("/")[-1] for video in video_lists[split_idx:]]
                }
                with open(os.path.join(dataset_path, "train_test_split.json"), "w") as f:
                    json.dump(train_test_split, f, indent=4)

        print("length of the dataset is ", len(self.video_lists))

        self.max_video_length = 50

    def __len__(self):
        return len(self.video_lists)



    def __getitem__(self, idx):
        ''' Get item by idx and pre-process by Resize and Normalize to [0, 1]
        Args:
            idx (int):                  The index to the file in the directory
        Returns:
            return_dict (dict):         video_frames (torch.float32) [-1, 1] and controlnet_condition (torch.float32) [0, 1]
        '''
        # try:
        episode_path = self.video_lists[idx]
        video_frames, object_masks, gripper_masks, frame0_obj_mask, frame0_gripper_mask, reflected_motion_bucket_id, tokenized_prompt, gripper_opens = \
            get_inference_condition_disk(episode_path, self.config, self.tokenizer, training=True)
        return {
            "video_frames": video_frames,
            "object_masks": object_masks,
            "gripper_masks": gripper_masks,
            "frame0_obj_mask": frame0_obj_mask,
            "frame0_gripper_mask": frame0_gripper_mask,
            "reflected_motion_bucket_id": reflected_motion_bucket_id,
            "prompt": tokenized_prompt,
            "gripper_opens": gripper_opens,
            "video_name": episode_path.split("/")[-1],
        }
        # except Exception as e:
        #     return self.__getitem__(random.randint(0, len(self.video_lists) - 1))

def read_ply(input_path):
    """Read point cloud from PLY file

    Args:
        input_path: Path to the input PLY file

    Returns:
        tuple: (pcd_coords, pcd_colors) where
            pcd_coords: numpy array of point coordinates (Nx3)
            pcd_colors: numpy array of point colors (Nx3) in [0,1] range, or None if no colors
    """
    pcd = o3d.io.read_point_cloud(str(input_path))
    pcd_coords = np.asarray(pcd.points)
    if pcd.has_colors():
        pcd_colors = np.asarray(pcd.colors)
    else:
        pcd_colors = None
    return pcd_coords, pcd_colors


def get_inference_condition_disk(episode_path, config, tokenizer, training=True, validation_store_folder=None,
    force_close_flip=False, use_cache=True, save_vis=False, fixed_radius=False, raw_path=False):
    ''' Extract data from a given episode path.
    Args:
        episode_path (str):         Path to the episode directory.
    Returns:
        video_frames (torch.Tensor): Video frames tensor [-1, 1].
        controlnet_condition (torch.Tensor): ControlNet condition tensor [0, 1].
        reflected_motion_bucket_id (torch.Tensor): Motion bucket ID tensor.
        tokenized_prompt (torch.Tensor): Tokenized text prompt tensor.
    '''
    episode_path = Path(episode_path)
    video_seq_length = config["video_seq_length"]
    cache_file = episode_path / f"tracking_input_cache_{video_seq_length}.pt"
    if cache_file.exists() and use_cache:
        try:
            cache = torch.load(cache_file)
            return (
                cache["video_frames"],
                cache["object_masks"],
                cache["gripper_masks"],
                cache["frame0_obj_mask"],
                cache["frame0_gripper_mask"],
                cache["reflected_motion_bucket_id"],
                cache["prompt"],
                cache["gripper_opens"],
            )
        except Exception as e:
            pass


    # Prepare the text if needed:
    episode_path = Path(episode_path)
    if config["use_text"]:
        file_path = episode_path / "lang.txt"
        with open(file_path, 'r') as file:
            prompt = file.readlines()[0]  # Only read the first line
    else:
        prompt = ""
    if validation_store_folder is not None:
        # Store the prompt for the sanity check
        f = open(os.path.join(validation_store_folder, "lang_cond.txt"), "a")
        f.write(prompt)
        f.close()

    # Tokenize text prompt
    tokenized_prompt = tokenize_captions(prompt, tokenizer, config)

    # Dataset aug by chance (it is needed to check whether there is any object position words [left|right] in the prompt text)
    flip = False
    if random.random() < config["flip_aug_prob"] and not force_close_flip:
        if config["use_text"]:
            if prompt.find("left") == -1 and prompt.find("right") == -1:    # Cannot have position word, like left and right (up and down is ok)
                flip = True
        else:
            flip = True
    extra_info = json.load(open(episode_path / "data.json", "r"))
    gripper_opens = extra_info["gripper_opens"]
    action_start = extra_info["action_start"]
    action_end = extra_info["action_end"]
    object_points2d = extra_info["object_trajectory"] if "object_trajectory" in extra_info.keys() else None
    if "intrinsic" in extra_info.keys() and "extrinsic" in extra_info.keys():
        frame0_intrinsic = extra_info["intrinsic"]
        frame0_extrinsic = extra_info["extrinsic"]
        if len(np.array(frame0_intrinsic).shape) == 3:
            frame0_intrinsic = frame0_intrinsic[0]
            frame0_extrinsic = frame0_extrinsic[0]
    else:
        frame0_intrinsic = [
            [521.4525146484375, 0.0, 259.0], [0.0, 521.6344604492188, 196.0], [0.0, 0.0, 1.0]
        ]
        frame0_extrinsic = [
            [1, 0, 0, 0], [0,  1, 0, 0], [0, 0, 1, 0]
        ]

    # Read video_frames from im pngs
    image_frames = episode_path.glob("im_*.png")
    image_frames = sorted(image_frames, key=lambda x: int(str(x).split("/")[-1].split(".")[0].replace("im_", "")))
    object_2d_w, object_2d_h = Image.open(str(image_frames[0])).size
    image_frames = [np.array(Image.open(image_frame)) for image_frame in image_frames]
    image_frames = [cv2.resize(frame, (config["width"], config["height"]), interpolation = cv2.INTER_CUBIC) for frame in image_frames]
    H, W = image_frames[0].shape[:2]

    # align image frames with gripper actions
    if len(image_frames) == len(gripper_opens):
        pass
    elif len(image_frames) == len(gripper_opens) + 1:
        image_frames = image_frames[1:]
    else:
        raise ValueError(f"expected image frame numbers to be length or length + 1 of actions, but got {len(image_frames)} and {len(gripper_opens)}")

    # Read frame0 object mask
    frame0_obj_mask = cv2.imread(str(episode_path / "first_frame_object_mask.png")) / 255
    frame0_obj_mask = frame0_obj_mask.astype(bool)[..., 0]
    frame0_gripper_mask = cv2.imread(str(episode_path / "first_frame_gripper_mask.png")) / 255
    frame0_gripper_mask = frame0_gripper_mask.astype(bool)[..., 0]
    if flip:
        image_frames = [np.fliplr(frame) for frame in image_frames]
        frame0_obj_mask = np.fliplr(frame0_obj_mask).copy()
        frame0_gripper_mask = np.fliplr(frame0_gripper_mask).copy()
    image_frames = np.array(image_frames)


    # Read 3d trajectories from npy
    if raw_path:
        print("Using raw gripper 3d trajectory")
    gripper_3d = np.load(episode_path / "gripper_3ds.npy") if not raw_path else np.load(episode_path / "raw_gripper_3ds.npy")
    gripper_center3d_interaction = gripper_3d[action_start]

    # Read object pcd
    object_coords, _ = read_ply(episode_path / "object.ply")
    object_center3d_interaction = object_coords.mean(axis=0)

    # Uniform sampling
    if len(image_frames) > 1: # there is whole gt video
        len_data = len(image_frames)
        save_gt = True
    elif len(image_frames) == 1: # there is only first frame to refer, do not save gt (for inference from single frame)
        len_data = len(gripper_3d)
        save_gt = False
    sample_indices = _uniform_sample(len_data, config["video_seq_length"], action_start, action_end)
    image_frames = image_frames[sample_indices] if save_gt else image_frames
    # Scale [0, 255] -> [-1, 1] if needed
    video_frames = image_frames.astype(np.float32) / 127.5 - 1

    # Transform to Pytorch Tensor
    video_frames = numpy_to_pt(video_frames)

    # Set reflected_motion_bucket_id
    reflected_motion_bucket_id = config["motion_bucket_id"] if config["motion_bucket_id"] is not None else 200
    reflected_motion_bucket_id = torch.tensor(reflected_motion_bucket_id, dtype=torch.float32)

    object_masks, gripper_masks = get_object_gripper_masks(
        object_coords,
        gripper_3d,
        object_center3d_interaction,
        gripper_center3d_interaction,
        object_points2d=object_points2d,
        extrinsic=frame0_extrinsic,
        intrinsic=frame0_intrinsic,
        action_start=action_start,
        action_end=action_end,
        sample_indices=sample_indices,
        flip=flip,
        H=H,W=W,
        object_2d_w=object_2d_w,
        object_2d_h=object_2d_h,
        fixed_radius=fixed_radius
    )
    gripper_opens = np.array(gripper_opens)[sample_indices]
    if save_vis:
        # save the masks to the episode path for visualization
        os.makedirs(episode_path / "masks", exist_ok=True)
        for i in range(len(object_masks)):
            # Save object mask
            obj_mask = (object_masks[i] * 255).astype(np.uint8)
            cv2.imwrite(str(episode_path / "masks" / f"object_mask_{i}.png"), obj_mask)
            # Save gripper mask
            grip_mask = (gripper_masks[i] * 255).astype(np.uint8)
            cv2.imwrite(str(episode_path / "masks" / f"gripper_mask_{i}.png"), grip_mask)
    result = (
        video_frames,
        totensor(object_masks, 'cpu'),
        totensor(gripper_masks, 'cpu'),
        totensor(frame0_obj_mask, 'cpu'),
        totensor(frame0_gripper_mask, 'cpu'),
        reflected_motion_bucket_id,
        tokenized_prompt,
        totensor(gripper_opens > 0.5, 'cpu')
    )
    # Save to cache
    if use_cache:
        torch.save({
            "video_frames": result[0],
            "object_masks": result[1],
            "gripper_masks": result[2],
            "frame0_obj_mask": result[3],
            "frame0_gripper_mask": result[4],
            "reflected_motion_bucket_id": result[5],
            "prompt": result[6],
            "gripper_opens": result[7],
        }, cache_file)
    return result

def get_inference_condition(
        planned_path_info,
        config,
        tokenizer
):
    """
    Extract data from a given planned path info dictionary.
    Args:
        planned_path_info (dict): Dictionary containing planned path information.
        config (dict): Configuration dictionary.
        tokenizer: Tokenizer for text prompts.
    Returns:
        video_frames (torch.Tensor): Video frames tensor [-1, 1].
        object_masks (torch.Tensor): Object masks tensor.
        gripper_masks (torch.Tensor): Gripper masks tensor.
        frame0_obj_mask (torch.Tensor): First frame object mask tensor.
        frame0_gripper_mask (torch.Tensor): First frame gripper mask tensor.
        reflected_motion_bucket_id (torch.Tensor): Motion bucket ID tensor.
        tokenized_prompt (torch.Tensor): Tokenized text prompt tensor.
        """
    video_seq_length = config["video_seq_length"]
    H, W = config["height"], config["width"]
    object_2d_h, object_2d_w = planned_path_info["image_np"].shape[:2]
    flip = False
    gripper_opens = planned_path_info["gripper_opens"]
    action_start = planned_path_info["action_start"]
    action_end = planned_path_info["action_end"]
    object_points2d = planned_path_info["data"]["object_trajectory"] if "object_trajectory" in planned_path_info["data"].keys() else None
    frame0_intrinsic = planned_path_info["intrinsic"]
    frame0_extrinsic = planned_path_info["extrinsic"]
    gripper_3d = planned_path_info["gripper_3d_path"]
    gripper_center3d_interaction = gripper_3d[action_start]
    object_coords = planned_path_info["object_pcd"]
    object_center3d_interaction = object_coords.mean(axis=0)
    prompt = planned_path_info["instruction"]
    tokenized_prompt = tokenize_captions(prompt, tokenizer, config, is_train=False)

    image_frames = [planned_path_info["image_np"]] # only use the first frame
    len_data = len(gripper_3d)
    sample_indices = _uniform_sample(len_data, video_seq_length, action_start, action_end)
    video_frames = np.array(image_frames).astype(np.float32) / 127.5 - 1
    video_frames = numpy_to_pt(video_frames)
    reflected_motion_bucket_id = config["motion_bucket_id"] if config["motion_bucket_id"] is not None else 200
    reflected_motion_bucket_id = torch.tensor(reflected_motion_bucket_id, dtype=torch.float32)
    object_masks, gripper_masks = get_object_gripper_masks(
        object_coords,
        gripper_3d,
        object_center3d_interaction,
        gripper_center3d_interaction,
        object_points2d=object_points2d,
        extrinsic=frame0_extrinsic,
        intrinsic=frame0_intrinsic,
        action_start=action_start,
        action_end=action_end,
        sample_indices=sample_indices,
        flip=flip,
        H=H,W=W,
        object_2d_w=object_2d_w,
        object_2d_h=object_2d_h,
        fixed_radius=False
    )
    gripper_opens = np.array(gripper_opens)[sample_indices]
    frame0_obj_mask = planned_path_info["first_frame_object_mask"]
    frame0_gripper_mask = planned_path_info["first_frame_gripper_mask"]
    return (
        video_frames,
        totensor(object_masks, 'cpu'),
        totensor(gripper_masks, 'cpu'),
        totensor(frame0_obj_mask, 'cpu'),
        totensor(frame0_gripper_mask, 'cpu'),
        reflected_motion_bucket_id,
        tokenized_prompt,
        totensor(gripper_opens > 0.5, 'cpu')
    )


def get_points_diameter(
    points3d,
    extrinsic,
    intrinsic
):
    points2d = points2uv(points3d, extrinsic, intrinsic)
    delta_x = points2d[:, 0].max() - points2d[:, 0].min()
    delta_y = points2d[:, 1].max() - points2d[:, 1].min()
    return max(delta_x, delta_y) * math.sqrt(2)

def get_object_gripper_masks(
    object_points_3d,
    gripper_center_3ds,
    object_center3d_interaction,
    gripper_center3d_interaction,
    extrinsic,
    intrinsic,
    action_start,
    action_end,
    sample_indices,
    object_points2d=None,
    pcd_h=392,
    pcd_w=518,
    flip=False,
    H=480,W=640,
    object_2d_w=640,
    object_2d_h=480,
    fixed_radius=False
):
    ## static definitions
    gripper_radius_3d = 0.03 # 3cm for gripper gaussian

    # get object3ds
    gripper_to_obj_bias = object_center3d_interaction - gripper_center3d_interaction
    sample_object_center_3ds = []
    uncertain_objects = []
    sample_gripper_center_3ds = []
    sample_object_radiuses = []
    sample_gripper_radiuses = []
    # calculate the diameter
    diameter = get_points_diameter(object_points_3d, extrinsic, intrinsic)
    radius = diameter / 2
    last_object_radius = None
    for indice in sample_indices:
        # object center 3d and radius 2d
        if indice <= action_start:
            sample_object_center_3ds.append(object_center3d_interaction)
            sample_object_radiuses.append(radius)
            last_object_radius = diameter / 2
        elif action_start < indice <= action_end:
            # model a static relative position between object and gripper
            cur_object_center_3d = gripper_center_3ds[indice] + gripper_to_obj_bias
            sample_object_center_3ds.append(cur_object_center_3d)
            if fixed_radius:
                sample_object_radiuses.append(radius)
            else:
                diameter = get_points_diameter(cur_object_center_3d - gripper_center3d_interaction + object_points_3d, extrinsic, intrinsic)
                sample_object_radiuses.append(diameter / 2)
                last_object_radius = diameter / 2
        else:
            # object may fall due to gravity or keep static, we leave this to the diffusion model
            uncertain_objects.append(None)
            if fixed_radius:
                sample_object_radiuses.append(radius)
            else:
                sample_object_radiuses.append(last_object_radius)
        # gripper center 3d and radius 2d
        sample_gripper_center_3ds.append(gripper_center_3ds[indice])
        zc = gripper_center_3ds[indice][2]
        fx = intrinsic[0][0]
        fy = intrinsic[1][1]
        gripper_radius_2d_x = fx * gripper_radius_3d / (math.sqrt(zc**2 - gripper_radius_3d**2))
        gripper_radius_2d_y = fy * gripper_radius_3d / (math.sqrt(zc**2 - gripper_radius_3d**2))
        sample_gripper_radiuses.append((gripper_radius_2d_x + gripper_radius_2d_y) / 2)

    # object points 2d from tracking, which is more percise uv point
    if object_points2d is not None:
        sample_object_2ds = np.array(
            [np.array(object_points2d[indice]) / np.array([object_2d_w, object_2d_h]) * np.array([pcd_w, pcd_h]) if object_points2d[indice] is not None else None for indice in sample_indices]
        )
    else:
        sample_object_2ds = points2uv(sample_object_center_3ds, extrinsic, intrinsic).tolist() + uncertain_objects
    sample_gripper_2ds = points2uv(sample_gripper_center_3ds, extrinsic, intrinsic).tolist()

    sample_object_center_3ds = sample_object_center_3ds + uncertain_objects
    sample_gripper_center_3ds = sample_gripper_center_3ds

    # generate masks
    object_masks = []
    gripper_masks = []
    for i in range(len(sample_object_2ds)):
        object_2d = sample_object_2ds[i]
        if object_2d is None:
            object_mask = np.zeros((H, W), dtype=bool)
        else:
            object_mask = cv2.circle(
                np.zeros((pcd_h, pcd_w), dtype=np.float32),
                (int(object_2d[0]), int(object_2d[1])),
                int(sample_object_radiuses[i]),
                1.0,
                -1
            )
            object_mask = cv2.resize(object_mask, (W, H)) > 0.5
        gripper_mask = cv2.circle(
            np.zeros((pcd_h, pcd_w), dtype=np.float32),
            (int(sample_gripper_2ds[i][0]), int(sample_gripper_2ds[i][1])),
            int(sample_gripper_radiuses[i]),
            1.0,
            -1
        )
        gripper_mask = cv2.resize(gripper_mask, (W, H)) > 0.5
        if flip:
            object_mask = np.fliplr(object_mask)
            gripper_mask = np.fliplr(gripper_mask)
        object_masks.append(object_mask)
        gripper_masks.append(gripper_mask)
    object_masks = np.array(object_masks, dtype=bool)
    gripper_masks = np.array(gripper_masks, dtype=bool)
    return object_masks, gripper_masks #, sample_object_center_3ds, sample_gripper_center_3ds



def _uniform_sample(num_frames, target_length, action_start=None, action_end=None):
    """
    Uniformly sample indices from the range of num_frames to match the target_length and make sure action start and action end are in the frame_idxes.
    If num_frames is less than target_length, repeat the last index until the target_length is reached.
    Args:
        num_frames (int): Total number of frames.
        target_length (int): Target number of frames to sample.
    Returns:
        list: List of sampled indices.
    """
    if num_frames < target_length:
        return list(range(num_frames)) + [num_frames - 1] * (target_length - num_frames)
    else:
        # Allow the uniform sample to start from a small offset instead of always 0.
        # The start offset is chosen uniformly from integers in [0, num_frames//target_length).
        max_start = num_frames // target_length
        if action_start is not None and action_end is not None:
            max_start = min(max_start, action_start - 1) 
        if max_start > 0:
            start = random.randint(0, max_start - 1)
        else:
            start = 0

        # Create a linearly spaced set of indices that begins at `start` and ends at the last frame.
        sample = np.linspace(start, num_frames - 1, target_length, dtype=np.int32)

        if action_start is not None and action_end is not None:
            # Ensure action_start and action_end are included in the sampled indices
            if action_start not in sample:
                # find the closest index to action_start
                closest_start = np.argmin(np.abs(sample - action_start))
                sample[closest_start] = int(action_start)
            if action_end not in sample:
                # find the closest index to action_end
                closest_end = np.argmin(np.abs(sample - action_end))
                sample[closest_end] = int(action_end)
        return sample.tolist()


def visualize_example(example, save_dir='visualize_example'):
    os.makedirs(save_dir, exist_ok=True)
    save_dir = Path(save_dir)
    # save video frames with overlayed masks for manual sanity check
    for i, video_frame in enumerate(example["video_frames"]):
        # Convert video frame to BGR format and normalize to 0-255
        frame = ((video_frame.numpy() + 1) / 2 * 255).transpose(1, 2, 0).astype(np.uint8)
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)  # Convert to BGR for OpenCV

        # Create overlay image
        overlay = frame.copy()

        # Add object mask (red with 50% transparency)
        if i < len(example["object_masks"]):
            obj_mask = example["object_masks"][i].numpy()
            overlay[obj_mask > 0] = [0, 0, 255]  # Red in BGR

        # Add gripper mask (blue with 50% transparency)
        if i < len(example["gripper_masks"]):
            grip_mask = example["gripper_masks"][i].numpy()
            overlay[grip_mask > 0] = [255, 0, 0]  # Blue in BGR

        # Blend overlay with original frame (50% transparency)
        result = cv2.addWeighted(overlay, 0.5, frame, 0.5, 0)

        # Save the result
        cv2.imwrite(str(save_dir / f"im_{i}.png"), result)

    cv2.imwrite(str(save_dir / "mask0.png"), example["frame0_obj_mask"].numpy()*255)

if __name__ == "__main__":
    from omegaconf import OmegaConf
    from transformers import AutoTokenizer
    from torch.utils.data import DataLoader
    config = OmegaConf.load("manipdreamer3d/config/train_md3d.yaml") # for training bridge v1 & v2
    config = OmegaConf.load("manipdreamer3d/config/ft_md3d_sim.yaml") # for finetuning on bridge simpler env
    config = update_config(config, "dataset_path=['../data/processed/md3d-f3']")
    tokenizer = AutoTokenizer.from_pretrained(
        'stabilityai/stable-diffusion-2-1-base',
        subfolder = "tokenizer",
        revision = None,
        use_fast = False,
    )
    dataset = Manipdreamer3D_Dataset(config, device="cuda", tokenizer=tokenizer, split="train")
    print(len(dataset))
    # example = dataset[119]
    # visualize_example(example, save_dir=f"visualize_example_119")
    # dataloader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=0)
    # for i, example in enumerate(dataloader):
    #     pass
        # if i == 0:
        #     print("video_frames shape: ", example["video_frames"].shape)
        #     print("object_masks shape: ", example["object_masks"].shape)
        #     print("gripper_masks shape: ", example["gripper_masks"].shape)
        #     print("frame0_obj_mask shape: ", example["frame0_obj_mask"].shape)
        #     print("frame0_gripper_mask shape: ", example["frame0_gripper_mask"].shape)
        #     print("reflected_motion_bucket_id: ", example["reflected_motion_bucket_id"])
        #     print("prompt: ", example["prompt"])
        #     print("gripper_opens: ", example["gripper_opens"])
