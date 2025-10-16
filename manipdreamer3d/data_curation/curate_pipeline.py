from manipdreamer3d.path_planning.core.object import ObjectDetector
from manipdreamer3d.path_planning.core.gripper import GripperDetector
from manipdreamer3d.path_planning.core.model_pool import ModelPool
from manipdreamer3d.path_planning.core.occupancy import OccupancyGenerator
from manipdreamer3d.path_planning.data.static_task_dataset import (
    StaticTaskDataset,
    SimplerEnvStaticTaskDataset,
    FrankaRealDataset
)
from manipdreamer3d.utils import update_config
import cv2
import time
import torch
import json
import numpy as np
from tqdm import tqdm
from pathlib import Path
import os
import open3d as o3d
from omegaconf import OmegaConf


def _locate_gripper_in_3d(gripper_info, point_coords, H, W, pcd_h, pcd_w):
    """Find 3D position corresponding to gripper 2D position"""
    finger_centers = gripper_info["finger_centers"]
    finger_centers = np.array(finger_centers).clip(0, [W - 1, H - 1])
    points_image_finger_tips_2d = np.array(
        [
            [finger_center[0] / W * pcd_w, finger_center[1] / H * pcd_h]
            for finger_center in finger_centers
        ]
    ).astype(int)
    finger_centers_3d = point_coords[points_image_finger_tips_2d.T[::-1].tolist()]
    gripper_center_3d = finger_centers_3d.mean(axis=0)
    return gripper_center_3d


def convert_zc_uv_to_xyz(zc, uv, H, W, pcd_h, pcd_w, extrinsic, intrinsic):
    """
    Locate gripper 3D position using zc and uv coordinates
    """
    uv_pcd = np.array(uv) / np.array([W, H]) * np.array([pcd_w, pcd_h])
    uv_pcd_homogeneous = np.array([uv_pcd[0], uv_pcd[1], 1.0])
    point_camera = np.linalg.inv(intrinsic) @ uv_pcd_homogeneous
    point_camera *= zc
    point_world = np.linalg.inv(extrinsic) @ np.append(point_camera, 1.0)
    return point_world[:3]


def fail_episode(episode_path, reason=""):
    with open(episode_path / "FAIL", "w") as f:
        f.write(reason + "\n")


def save_mask_as_png(mask, output_path):
    """Save a boolean mask as a PNG image (0 for background, 255 for foreground)"""
    cv2.imwrite(str(output_path), mask.astype(np.uint8) * 255)


def save_pcd_to_ply(pcd_coords, pcd_colors, output_path):
    """Save point cloud to PLY file"""
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pcd_coords)
    if pcd_colors is not None:
        pcd.colors = o3d.utility.Vector3dVector(pcd_colors)
    o3d.io.write_point_cloud(str(output_path), pcd)


def is_valid_mask(mask):
    mask = cv2.erode(
        mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1
    ).astype(bool)
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if len(contours) != 1:
        return False
    contour_area = cv2.contourArea(contours[0])
    if contour_area < 400:
        return False
    filled_mask = cv2.morphologyEx(
        mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
    )
    if not np.array_equal(mask, filled_mask):
        return False
    return True


def minimal_dist_mask_to_point(mask, point):
    mask_y, mask_x = np.where(mask)
    mask_points = np.column_stack((mask_x, mask_y))
    distances = np.linalg.norm(mask_points - point, axis=1)
    return np.min(distances)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Preprocess gripper 3D data")
    parser.add_argument(
        "--model_config_path",
        type=str,
        default="manipdreamer3d/config/model_config.yaml",
        help="Path to the model configuration file",
    )
    parser.add_argument(
        "--extra_params",
        type=str,
        default="",
        help="Extra parameters to override model config, in the format 'key1.subkey1=value1,key2=value2'",
    )
    parser.add_argument(
        "--data_path",
        type=str,
        required=True,
        help="Path to the dataset",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        required=True,
        help="Path to save the processed data",
    )
    parser.add_argument("--bridge_version", type=str, default="v1")
    parser.add_argument(
        "--DEBUG",
        default=False,
        help="Enable debug mode for testing",
        action="store_true",
    )
    args = parser.parse_args()
    if args.DEBUG:
        import debugpy

        debugpy.listen(("0.0.0.0", 5678))
        print("Waiting for debugger attach...")
        debugpy.wait_for_client()

    if args.bridge_version == "v1" or args.bridge_version == "v2":
        dataset = StaticTaskDataset(
            data_path=args.data_path,
            bridge_version=args.bridge_version,
            v2_language_convert_file="__assets__/language_v2.json",
        )
    elif args.bridge_version == "v2_sim":
        dataset = SimplerEnvStaticTaskDataset(data_path=args.data_path)
    elif args.bridge_version == "franka_real":
        dataset = FrankaRealDataset(data_path=args.data_path, task="pick up the object and put it aside another object.")
    else:
        raise ValueError(f"Unknown bridge version: {args.bridge_version}")

    model_config = OmegaConf.load(args.model_config_path)
    model_config = update_config(model_config, args.extra_params)
    print(f"Dataset length: {len(dataset)}")
    model_pool = ModelPool(model_config)
    occupancy_gen = OccupancyGenerator(
        model_config,
        model_pool=model_pool,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        dtype=torch.float32,
    )
    gripper_detector = GripperDetector(model_config, model_pool)
    object_detector = ObjectDetector(model_config, model_pool)

    # Example output to verify the dataset loading
    example_indexes = list(range(len(dataset)))
    np.random.shuffle(example_indexes)
    pbar = tqdm(example_indexes, ncols=120, dynamic_ncols=False)

    for example_index in pbar:
        global_start_time = time.time()
        pbar.set_postfix_str(f"Example {example_index} step 1: parsing object name")
        item = dataset[example_index]
        images = item["images"]
        lang = item["lang"]
        path_stem = f"{example_index:06d}"
        if args.bridge_version == "v2":
            path_stem = path_stem + "_v2"
        elif args.bridge_version == "v2_sim":
            path_stem = path_stem + "_v2_sim"
        output_path = Path(args.output_path) / path_stem
        if output_path.exists() and (output_path / "FAIL").exists():
            print(f"Skipping example {path_stem} as output path already exists.")
            continue
        os.makedirs(output_path, exist_ok=True)

        object_name = object_detector.parse_object_name(lang)

        H, W = images[0].shape[:2]
        gripper_opens = item["gripper_open"]
        gripper_actions = item["actions"]
        # Find the action start and end based on gripper opens
        action_start, action_end, another_action_start = None, None, None
        pbar.set_postfix_str(f"Example {example_index} step 2: determining action start/end")
        for j, gripper_open in enumerate(gripper_opens):
            if action_start is None and gripper_open == 0.0:
                action_start = j
            if action_start is not None and gripper_open == 1.0 and action_end is None:
                action_end = j
            if (
                action_end is not None
                and gripper_open == 0.0
                and another_action_start is None
            ):
                another_action_start = j
        if action_start is None:
            print(f"Episode {path_stem} does not have a valid action range.")
            fail_episode(output_path, "No valid action range found")
            continue
        if action_end is None:
            action_end = len(gripper_opens) - 1
        if another_action_start is not None:
            print(
                f"Episode {path_stem} has multiple actions, only considering the first action."
            )
            images = images[:another_action_start]
            gripper_opens = gripper_opens[:another_action_start]

        pbar.set_postfix_str(f"Example {example_index} step 3: detecting gripper centers")
        gripper_info_list, valid_indices = (
            gripper_detector.detect_gripper_centers_refined_with_cotracker(images)
        )
        if len(gripper_info_list) == 0:
            print("Detect gripper centers fail")
            fail_episode(output_path, "Detect gripper centers fail")
            continue
        action_start = len(
            [indice for indice in valid_indices if indice < action_start]
        )
        action_end = len(
            [indice for indice in valid_indices if indice < action_end]
        )
        images = [images[i] for i in valid_indices]
        gripper_opens = [gripper_opens[i-1] for i in valid_indices] # #images = #gripper_opens + 1, so gripper index is i-1 here.


        if len(images) < 15:
            print(
                f"Episode {path_stem} has too few valid images after filtering, skipping."
            )
            fail_episode(output_path, "Too few valid images after filtering")
            continue

        pbar.set_postfix_str(f"Example {example_index} step 4: detecting object bounding boxes")
        # Get Object mask
        object_positive_center = np.array(
            [
                gripper_info_list[action_start]["gripper_centers"],
            ]
        )
        
        max_area = 0
        min_distance = 20
        max_object_mask = None

        half_percentage = 0.2
        if model_config.object_detection.method == "key_frame_model":
            indices = list(range(action_start)) if action_start > 0 else [0]
            indices_and_distances = [
                (
                    i,
                    np.linalg.norm(
                        np.array(gripper_info_list[i]["gripper_centers"])
                        - object_positive_center.mean(axis=0)
                    ),
                )
                for i in indices
            ]
            indices_and_distances = sorted(
                indices_and_distances, key=lambda x: x[1], reverse=True
            )
            sorted_indice_for_objects = [i for i, d in indices_and_distances if d > 25]
            if len(sorted_indice_for_objects) == 0:
                print(f"Episode {path_stem} does not have a valid gripper range.")
                fail_episode(output_path, "No valid gripper range found")
                continue
            farthest_indice_for_object = sorted_indice_for_objects[0]
            object_bbox = object_detector.combined_detect_object_qwen(
                images[farthest_indice_for_object],
                object_name=object_name,
                near_point=object_positive_center.mean(axis=0),
                half_percentage=half_percentage,
            )
            object_mask = None
            object_trajectory = None
        elif model_config.object_detection.method == "rule_driven":
            object_bbox, object_mask, object_trajectory = object_detector.rule_driven_detect_object(images)
            farthest_indice_for_object = 0
        if object_bbox is None:
            fail_episode(output_path, "Object bbox detection failed")
            continue
        bbox_area = (object_bbox[2] - object_bbox[0]) * (
            object_bbox[3] - object_bbox[1]
        )
        cv2.imwrite(
            str(output_path / f"object_bbox_{half_percentage}.png"),
            cv2.cvtColor(
                cv2.rectangle(
                    images[farthest_indice_for_object].copy(),
                    (object_bbox[2], object_bbox[3]),
                    (object_bbox[0], object_bbox[1]),
                    (0, 255, 0),
                    2,
                ),
                cv2.COLOR_RGB2BGR,
            ),
        )
        if bbox_area < 400:
            continue
        if object_mask is None:
            object_bbox = np.array(object_bbox).astype(int)
            object_mask_with_point = object_detector.meta_get_object_mask(
                images[farthest_indice_for_object], object_positive_center, object_bbox
            )

            if object_mask_with_point is not None:
                area = object_mask_with_point.sum()
                dist_to_point = minimal_dist_mask_to_point(
                    object_mask_with_point, object_positive_center.mean(axis=0)
                )
                if is_valid_mask(object_mask_with_point) and (
                    dist_to_point < min_distance
                    or (dist_to_point == min_distance and area > max_area)
                ):
                    max_area = area
                    max_object_mask = object_mask_with_point
                    source_image = images[farthest_indice_for_object]
                    min_distance = dist_to_point

            object_mask_without_point = object_detector.meta_get_object_mask(
                images[farthest_indice_for_object], None, object_bbox
            )
            if object_mask_without_point is not None:
                area_without_point = object_mask_without_point.sum()
                dist_to_point_wo_point = minimal_dist_mask_to_point(
                    object_mask_without_point, object_positive_center.mean(axis=0)
                )
                if is_valid_mask(object_mask_without_point) and (
                    dist_to_point_wo_point < min_distance
                    or (
                        dist_to_point_wo_point == min_distance
                        and area_without_point > max_area
                    )
                ):
                    max_area = area_without_point
                    max_object_mask = object_mask_without_point
                    source_image = images[farthest_indice_for_object]
                    min_distance = dist_to_point_wo_point

            all_area = images[0].shape[0] * images[0].shape[1]
            if max_area / all_area > 0.2:
                print(f"Episode {path_stem} has a too large object mask, skipping.")
                fail_episode(output_path, "Object mask too large")
                continue
            elif max_area < 400:
                print(f"Episode {path_stem} has a too small object mask, skipping.")
                fail_episode(output_path, "Object mask too small")
                continue
            object_mask = max_object_mask
            
        if object_trajectory is None:
            object_trajectory = object_detector.tracker_object(
                object_mask,
                images,
            )
        object_trajectory = np.array(object_trajectory)
        object_movement = np.linalg.norm(
            object_trajectory - object_trajectory[:1], axis=1
        )
        if object_movement.max() < 20:
            print(f"Episode {path_stem} has a too small object movement, skipping.")
            fail_episode(output_path, "Object movement too small")
            continue

        object_gripper_dist = np.linalg.norm(
            np.array(
                [gripper_info["gripper_centers"] for gripper_info in gripper_info_list]
            )
            - object_trajectory,
            axis=1,
        )[action_start:action_end]
        if (object_gripper_dist.max() - object_gripper_dist.min()) > 50:
            print(f"Inconsistant moving trajectory between gripper and object")
            fail_episode(
                output_path, "Inconsistant moving trajectory between gripper and object"
            )
            continue


        pbar.set_postfix_str(f"Example {example_index} step 5: calculating gripper 3D positions")
        # 5. 计算所有帧的夹爪3D坐标
        all_gripper_3ds = []
        selected_indices = []
        n_images = len(images)
        select_every_n_frames = 3
        # start to end length is n - 1, therefore (n-1)//k gaps
        gaps = [select_every_n_frames] * ((n_images - 1) // select_every_n_frames)
        # remaining frames is (n-1)%k
        remainder = (n_images - 1) % select_every_n_frames
        for i in range(remainder // 2):
            gaps[i] += 1
        for i in range(remainder - remainder // 2):
            gaps[-1 - i] += 1
        selected_indices = [0] + np.cumsum(gaps).tolist()
        if selected_indices[-1] != n_images - 1:
            selected_indices.append(n_images - 1)
        selected_images = [images[i] for i in selected_indices]
        selected_pcds_info = occupancy_gen.generate_from_images_multi_timesteps(
            selected_images, ply_path=None
        )
        pcd_h, pcd_w = (
            selected_pcds_info["points_image_height"],
            selected_pcds_info["points_image_width"],
        )

        # get the gripper 3D positions for selected frames
        selected_gripper_3ds = []
        for i, selected_indice in enumerate(selected_indices):
            gripper_3d = _locate_gripper_in_3d(
                gripper_info_list[selected_indice],
                selected_pcds_info["point_coords"][i],
                H,
                W,
                pcd_h,
                pcd_w,
            )
            selected_gripper_3ds.append(gripper_3d.cpu().numpy())
        selected_gripper_3ds = np.array(selected_gripper_3ds)

        # get gripper 3D positions for all frames
        for i, gripper_info in enumerate(gripper_info_list):
            if i in selected_indices:
                select_id = np.where(np.array(selected_indices) == i)[0][0]
                all_gripper_3ds.append(selected_gripper_3ds[select_id].tolist())
            else:
                left_select_id = np.where(np.array(selected_indices) < i)[0][-1]
                right_select_id = np.where(np.array(selected_indices) > i)[0][0]
                left_select_indice, right_select_indice = (
                    selected_indices[left_select_id],
                    selected_indices[right_select_id],
                )
                left_zc = selected_gripper_3ds[left_select_id][2]
                right_zc = selected_gripper_3ds[right_select_id][2]
                estimated_zc = left_zc * (right_select_indice - i) / (
                    right_select_indice - left_select_indice
                ) + right_zc * (i - left_select_indice) / (
                    right_select_indice - left_select_indice
                )
                gripper_3d = convert_zc_uv_to_xyz(
                    estimated_zc,
                    gripper_info["gripper_centers"],
                    H,
                    W,
                    pcd_h,
                    pcd_w,
                    np.concatenate(
                        [
                            selected_pcds_info["extrinsic"][left_select_id]
                            .cpu()
                            .numpy(),
                            np.array([0, 0, 0, 1]).reshape(1, 4),
                        ],
                        axis=0,
                    ),
                    selected_pcds_info["intrinsic"][left_select_id].cpu().numpy(),
                )
                all_gripper_3ds.append(gripper_3d.tolist())

        pbar.set_postfix_str(
            f"Example {example_index} processed in {time.time() - global_start_time:.2f}s, saving data..."
        )

        # Start Saving
        # 1. 保存每一帧的图像为PNG文件
        for i, img in enumerate(images):
            image_filename = output_path / f"im_{i:04d}.png"
            cv2.imwrite(str(image_filename), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

        # 2. 保存第一帧的object mask
        if object_mask is not None:
            obj_mask_path = output_path / "first_frame_object_mask.png"
            save_mask_as_png(object_mask, obj_mask_path)

        # 3. 保存第一帧的gripper mask
        gripper_mask = gripper_detector.detect_gripper_mask(
            images[0], gripper_info_list[0]
        )

        if gripper_mask is not None:
            gripper_mask_path = output_path / "first_frame_gripper_mask.png"
            save_mask_as_png(gripper_mask, gripper_mask_path)
            intersection = gripper_mask & object_mask
            if (
                intersection.sum() / gripper_mask.sum() > 0.5
                or intersection.sum() / object_mask.sum() > 0.5
            ):
                print(
                    f"Episode {path_stem} has too large intersection between gripper and object mask, skipping."
                )
                fail_episode(
                    output_path,
                    "Too large intersection between gripper and object mask",
                )
                continue
        else:
            print("First frame gripper mask parse failed")
            fail_episode(output_path, "First frame gripper mask parse failed")
            continue

        # 4. 保存第一帧的点云
        if selected_pcds_info is not None:
            point_coords = (
                selected_pcds_info["point_coords"][0].cpu().numpy().reshape(-1, 3)
            )
            point_colors = cv2.resize(images[0], (pcd_w, pcd_h)).reshape(-1, 3) / 255.0
            pcd_path = output_path / "first_frame.ply"
            save_pcd_to_ply(point_coords, point_colors, pcd_path)

        # 5. 保存所有夹爪3D坐标
        gripper_3ds_path = output_path / "gripper_3ds.npy"
        np.save(gripper_3ds_path, all_gripper_3ds)

        # # 6. 保存action_start帧的夹爪3D坐标
        # action_start_gripper_path = output_path / "action_start_gripper_3d.npy"
        # np.save(action_start_gripper_path, all_gripper_3ds[action_start])

        with open(output_path / "lang.txt", "w") as f:
            f.write(lang + "\n")

        # 7. 保存Object点云
        object_coords = selected_pcds_info["point_coords"][0]
        object_colors = selected_pcds_info["point_rgbs"][0]
        object_mask = cv2.resize(
            object_mask.astype(np.uint8), (pcd_w, pcd_h)
        ).astype(bool)
        object_coords = object_coords[object_mask]
        object_colors = object_colors[object_mask]
        object_pcd_path = output_path / "object.ply"
        save_pcd_to_ply(
            object_coords.cpu().numpy(), object_colors.cpu().numpy(), object_pcd_path
        )

        # 8. 保存选择的深度图
        depth_max = selected_pcds_info["depth_map"].max().item()
        depth_min = selected_pcds_info["depth_map"].min().item()
        depth_map = (selected_pcds_info["depth_map"] - depth_min) / (
            depth_max - depth_min
        )
        for i, selected_index in enumerate(selected_indices):
            depth_map_i = depth_map[i].squeeze(-1).cpu().numpy()
            depth_map_path = output_path / f"depth_{selected_index:04d}.png"
            cv2.imwrite(str(depth_map_path), (depth_map_i * 255).astype(np.uint8))

        # 9. 保存其他元数据
        gripper_centers = [
            gripper_info["gripper_centers"].tolist()
            for gripper_info in gripper_info_list
        ]
        data = {
            "action_start": action_start,
            "action_end": action_end,
            "object_name": object_name,
            "gripper_opens": gripper_opens,
            "gripper_actions": gripper_actions,
            "gripper_centers": gripper_centers,
            "depth_max": depth_max,
            "depth_min": depth_min,
            "intrinsic": selected_pcds_info["intrinsic"][0].tolist(),
            "extrinsic": selected_pcds_info["extrinsic"][0].tolist(),
            "selected_indexes": selected_indices,
            "object_trajectory": object_trajectory.tolist(),
        }
        data_path = output_path / "data.json"
        with open(data_path, "w") as f:
            json.dump(data, f, indent=4)

        pbar.set_postfix_str(f"Example {example_index} done, total time {time.time() - global_start_time:.2f}s")


if __name__ == "__main__":
    # this is because SAM2 requires torch>=2.5 and torchvision, but we are using torch 2.1.2 here
    import warnings
    warnings.filterwarnings(
        "ignore",
        category=UserWarning,
        message=".*"
    )
    import logging
    logging.disable(logging.CRITICAL)
    main()
    
    
