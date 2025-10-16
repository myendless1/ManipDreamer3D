import json
import cv2
from typing import Union
import torch
import numpy as np
import os, sys
import yaml
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from manipdreamer3d.path_planning.core.model_pool import ModelPool
from manipdreamer3d.path_planning.core.occupancy import OccupancyGenerator
from manipdreamer3d.path_planning.core.object import ObjectDetector
from manipdreamer3d.path_planning.core.gripper import GripperDetector
from manipdreamer3d.path_planning.core.trajectory import TrajectoryGenerator
from manipdreamer3d.path_planning.core.optimizer import TrajectoryOptimizer
from manipdreamer3d.path_planning.core.visualizer import Visualizer

from manipdreamer3d.path_planning.utils.pose_utils import points2uv
import time

class ManipulationPathPlanPipeline:
    def __init__(self, config_path=None, config=None):
        # Load configuration
        if config is not None:
            self.config = config
        else:
            try:
                with open(config_path, 'r') as f:
                    self.config = yaml.safe_load(f)
            except FileNotFoundError:
                raise FileNotFoundError(f"Either config_path or config must be provided, but got config=None and invalid config_path: {config_path}")

        # Extract paths from config
        perf_config = self.config['performance']

        self.device = torch.device(perf_config.get('device', 'cuda'))
        self.dtype = getattr(torch, perf_config.get('dtype', 'float16'))

        self.model_pool = ModelPool(self.config)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.occupancy_generator = OccupancyGenerator(config=self.config, model_pool=self.model_pool, device=self.device)
        self.object_detector = ObjectDetector(config=self.config, model_pool=self.model_pool)
        self.gripper_detector = GripperDetector(config=self.config, model_pool=self.model_pool)
        self.trajectory_generator = TrajectoryGenerator(config=self.config)
        self.visualizer = Visualizer()

        self.time_recording = {
            "object_detection": [],
            "gripper_detection": [],
            "point_cloud_generation": [],
            "densify_generation": [],
            "occupancy_rasterization": [],
            "trajectory_planning": [],
            "trajectory_optimization": [],
            "total_time": [],
            "save_time": [],
        }


    """
    Input:
    a single third-view image of the scene
    a language instruction describing the process of manipulation (Optional)
    two points, one for the object and another for the destination
    Output:
    gripper open state
    action start
    action end
    first frame object mask
    first frame gripper mask
    gripper 3d path points
    object point cloud
    """
    def plan(
            self,
            image_np_or_path: Union[np.ndarray, str],
            object_point2d=None,
            object_mask=None,
            destination_point2d=None,
            instruction=None,
            visualize=False,
            n_optimizer_iters=100,
            gripper_mask=None,
            save_path=None,
            back_to_idle=True,
        ):
        """
        Plan a manipulation path based on the input image and optional parameters.
        Args:
            image_np_or_path (Union[np.ndarray, str]): Input image as a numpy array or file path.
            object_point2d (tuple, optional): 2D coordinates of the object point in the image.
            destination_point2d (tuple, optional): 2D coordinates of the destination point in the image.
            instruction (str, optional): Instruction for the manipulation task.
            n_optimizer_iters (int, optional): Number of iterations for trajectory optimization.
        Returns:
            None
        """
        assert instruction is not None, "instruction must be given."
        if isinstance(image_np_or_path, str):
            image_np = cv2.imread(image_np_or_path)
            image_np = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
        elif isinstance(image_np_or_path, np.ndarray):
            image_np = image_np_or_path
        else:
            raise ValueError("image_np_or_path must be a numpy array or a file path, but got {}".format(type(image_np_or_path)))
        image_h, image_w = image_np.shape[:2]

        visualize = visualize and (save_path is not None)

        if visualize:
            os.makedirs(save_path, exist_ok=True)

            # vis points on image
            _im = image_np.copy()
            if object_point2d is not None:
                cv2.circle(_im, tuple(object_point2d), 5, (255, 0, 0), -1)
            if destination_point2d is not None:
                cv2.circle(_im, tuple(destination_point2d), 5, (0, 255, 0), -1)
            cv2.imwrite(f"{save_path}/image_with_points.png", cv2.cvtColor(_im, cv2.COLOR_RGB2BGR))


        # Step 1: Detect objects in the scene
        if instruction is not None:
            object_name = self.object_detector.parse_object_name(instruction=instruction)
        else:
            object_name = None
        global_start = start_time = time.time()
        if object_mask is None:
            object_mask = self.object_detector.extract_object_mask(image_np, object_name, object_point2d)
        end_time = time.time()
        self.time_recording['object_detection'].append(end_time - start_time)


        # Step 2: Detect gripper state
        start_time = time.time()
        # TODO: check if this is correct
        # _, gripper_finger_centers = self.gripper_detector.detect_gripper_mask_and_finger_centers(image_np)
        gripper_finger_centers = None
        end_time = time.time()
        self.time_recording['gripper_detection'].append(end_time - start_time)

        # Step 3: Generate occupancy grid from the image
        start_time = time.time()
        scene_info_3d = self.occupancy_generator.generate_scene_info_3d(image_np)
        end_time = time.time()
        self.time_recording['point_cloud_generation'].append(end_time - start_time)
        if visualize:
            self.visualizer.save_point_cloud(
                points=scene_info_3d['point_coords'].cpu().numpy(),
                colors=scene_info_3d['point_rgbs'].cpu().numpy(),
                save_path=f"{save_path}/scene_point_cloud.ply"
            )
        start_time = time.time()
        scene_info_3d = self.occupancy_generator.resample_points_in_scene(scene_info_3d)
        end_time = time.time()
        self.time_recording['densify_generation'].append(end_time - start_time)
        if visualize:
            self.visualizer.save_point_cloud(
                points=scene_info_3d['point_coords'].cpu().numpy(),
                colors=scene_info_3d['point_rgbs'].cpu().numpy(),
                save_path=f"{save_path}/resampled_scene_point_cloud.ply"
            )
        start_time = time.time()
        scene_info_3d = self.occupancy_generator.add_occupancy_grid(scene_info_3d)
        end_time = time.time()
        self.time_recording['occupancy_rasterization'].append(end_time - start_time)

        # Step 4: Plan path using the model pool
        start_time = time.time()
        raw_path_info = self.trajectory_generator.plan_path(
            scene_info_3d=scene_info_3d,
            gripper_finger_centers2d=gripper_finger_centers,
            object_point2d=object_point2d,
            destination_point2d=destination_point2d,
            image_np=image_np, gripper_idle_position3d=np.array([0.5, -0.5, 1]),
            back_to_idle=back_to_idle, gripper_mask=gripper_mask
            )
        end_time = time.time()
        self.time_recording['trajectory_planning'].append(end_time - start_time)
        if raw_path_info is None:
            return None
        start_time = time.time()
        occupancy_config = self.config['occupancy_path_planning']
        trajectory_optimizer = TrajectoryOptimizer(
            config=self.config,
            sdf_grid=TrajectoryOptimizer.occupancy_to_sdf(scene_info_3d['grid_occupancy']),
            torch_device=self.device
        )
        key_point_indexes = raw_path_info['key_point_indexes']
        optimized_path_voxel = trajectory_optimizer.optimize(
            trajectory=raw_path_info['raw_path_voxel'],
            key_point_indexes=key_point_indexes,
            num_iter=occupancy_config['optimizer_iterations'],
            lr=occupancy_config['learning_rate'],
            loss_weights={
                "Collision": occupancy_config['loss_weights']['collision'],
                "Length": occupancy_config['loss_weights']['length'],
                "Uniform": occupancy_config['loss_weights']['uniform'],
                "SmoothAccel": occupancy_config['loss_weights']['smooth_accel'],
                "SmoothCurv": occupancy_config['loss_weights']['smooth_curv'],
                "Jerk": occupancy_config['loss_weights']['jerk'],
                "VelBoundary": occupancy_config['loss_weights']['vel_boundary']
            },
            safety_margin=occupancy_config['safety_margin'],
        )
        optimized_path_voxel, key_point_indexes = trajectory_optimizer.post_process_optimized_path(optimized_path_voxel, key_point_indexes)
        end_time = time.time()
        self.time_recording['trajectory_optimization'].append(end_time - start_time)

        # optimized_path = np.array([
        #     scene_info_3d['true_grid_centers'][tuple(i.astype(int))] for i in optimized_path_voxel
        # ])
        # Use interpolate_continuous_values to get the optimized path in continuous space
        start_time = time.time()
        from manipdreamer3d.path_planning.utils.geometry import interpolate_continuous_values
        raw_path = interpolate_continuous_values(
            sdf_grid=scene_info_3d['true_grid_centers'].cpu().numpy(),
            indices=raw_path_info['raw_path_voxel'],
            bbox=[0, scene_info_3d['voxel_size'] - 1]
        )
        optimized_path = interpolate_continuous_values(
            sdf_grid=scene_info_3d['true_grid_centers'].cpu().numpy(),
            indices=optimized_path_voxel,
            bbox=[0, scene_info_3d['voxel_size'] - 1]
        )


        if visualize:
            bbox = np.array(scene_info_3d['bbox'])
            occupancy_size = (bbox[:, 1] - bbox[:, 0]) / scene_info_3d['voxel_size']
            self.visualizer.save_occupancy(
                occupancy_centers=scene_info_3d['true_occupied_grid_centers'].cpu().numpy(),
                occupancy_colors=scene_info_3d['occupied_grid_color'].cpu().numpy(),
                occupancy_size=occupancy_size,
                save_path=f"{save_path}/occupancy.ply",
            )
            self.visualizer.save_trajectory(
                trajectory=raw_path,
                color=(0, 1, 0),
                path=f"{save_path}/raw_trajectory.ply"
            )
            self.visualizer.save_trajectory(
                trajectory=optimized_path,
                color=(0, 0, 1),
                path=f"{save_path}/optimized_trajectory.ply"
            )
        print("Optimized path finished")

        # construct data
        # 1. gripper open state
        if back_to_idle:
            _, frame_idx_start, frame_idx_end, total_frames = key_point_indexes
        else:
            _, frame_idx_start, frame_idx_end = key_point_indexes
            total_frames = frame_idx_end
        total_frames = total_frames + 1
        gripper_opens = [1] * frame_idx_start + [0] * (frame_idx_end - frame_idx_start) + [1] * (total_frames - frame_idx_end)
        # 2. action_start and action_end
        action_start = frame_idx_start
        action_end = frame_idx_end
        # 3. object trajectory
        pcd_2d = points2uv(scene_info_3d['point_coords'].cpu().numpy(), scene_info_3d['extrinsic'].cpu().numpy(), scene_info_3d['intrinsic'].cpu().numpy()).astype(int)
        pcd_h, pcd_w = scene_info_3d['points_image_height'], scene_info_3d['points_image_width']
        kernel = np.ones((3, 3), np.uint8)
        object_mask = cv2.erode(object_mask.astype(np.uint8), kernel, iterations=2).astype(bool)
        pcd_object_mask = cv2.resize(object_mask.astype(np.uint8), (pcd_w, pcd_h), interpolation=cv2.INTER_NEAREST)
        # erode the mask to avoid boundary issues
        in_image_mask = (pcd_2d[:, 0] >= 0) & (pcd_2d[:, 0] < pcd_w) & (pcd_2d[:, 1] >= 0) & (pcd_2d[:, 1] < pcd_h)
        in_object_mask_mask = pcd_object_mask[pcd_2d[in_image_mask, 1], pcd_2d[in_image_mask, 0]]
        object_pcd = scene_info_3d['point_coords'][in_image_mask][in_object_mask_mask]
        object_rgb = scene_info_3d['point_rgbs'][in_image_mask][in_object_mask_mask]
        object_center3d = object_pcd.mean(dim=0)

        gripper_position_interaction = torch.from_numpy(optimized_path[action_start]).to(object_center3d.device)
        gripper_to_object_vector = object_center3d - gripper_position_interaction

        object_positions3d = []
        last_object_position = object_center3d
        for i in range(total_frames):
            if i < action_start: # object is static before action
                object_positions3d.append(object_center3d)
            elif action_start <= i < action_end:  # during action, find object position using gripper position and a bias vector
                gripper_position = torch.from_numpy(optimized_path[i]).to(object_center3d.device)
                last_object_position = gripper_position + gripper_to_object_vector
                object_positions3d.append(last_object_position)
            else: # after action, object is static again
                object_positions3d.append(last_object_position)

        object_positions3d = torch.stack(object_positions3d, dim=0)
        object_positions2d = points2uv(
            object_positions3d.cpu().numpy(),
            scene_info_3d['extrinsic'].cpu().numpy(),
            scene_info_3d['intrinsic'].cpu().numpy()
        )
        object_positions2d = object_positions2d / np.array([pcd_w, pcd_h]) * np.array([image_w, image_h])


        # debug visualization
        # vis_object_pcd = torch.cat([
        #     object_pcd,
        #     object_center3d.unsqueeze(0),
        #     torch.from_numpy(object_position_interaction).unsqueeze(0).to(object_pcd.device)
        # ], dim=0)
        # vis_object_rgb = torch.cat([
        #     object_rgb,
        #     torch.tensor([0.5, 0.5, 0.5], device=object_rgb.device).unsqueeze(0),
        #     torch.tensor([1.0, 0.0, 0.0], device=object_rgb.device).unsqueeze(0)
        # ], dim=0)
        # import open3d as o3d
        # object_pcd_o3d = o3d.geometry.PointCloud()
        # object_pcd_o3d.points = o3d.utility.Vector3dVector(vis_object_pcd.cpu().numpy())
        # object_pcd_o3d.colors = o3d.utility.Vector3dVector(vis_object_rgb.cpu().numpy())
        # o3d.io.write_point_cloud(os.path.join(save_path, f"{file_name}_object.ply"), object_pcd_o3d)

        # 4. intrinsic and extrinsic
        intrinsic = scene_info_3d['intrinsic'].cpu().numpy()
        extrinsic = scene_info_3d['extrinsic'].cpu().numpy()

        # 5. first_frame_object_mask and first_frame_gripper_mask
        first_frame_object_mask = object_mask.copy()
        first_frame_gripper_mask = gripper_mask.copy()
        if visualize:
            cv2.imwrite(os.path.join(save_path, f"first_frame_object_mask.png"), first_frame_object_mask * 255)
            cv2.imwrite(os.path.join(save_path, f"first_frame_gripper_mask.png"), first_frame_gripper_mask * 255)

        # 6. gripper 3d path points to gripper_3ds.npy
        gripper_3d_path = optimized_path
        gripper_3d_path = np.array(gripper_3d_path, dtype=np.float32)
        raw_path = np.array(raw_path, dtype=np.float32)
        if visualize:
            np.save(os.path.join(save_path, f"gripper_3ds.npy"), gripper_3d_path)
            np.save(os.path.join(save_path, f"raw_gripper_3ds.npy"), raw_path)

        # 7. object point cloud to object.ply
        if visualize:
            import open3d as o3d
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(object_pcd.cpu().numpy())
            pcd.colors = o3d.utility.Vector3dVector(object_rgb.cpu().numpy())
            # Save the point cloud to a file
            o3d.io.write_point_cloud(os.path.join(save_path, f"object.ply"), pcd)

        # 8. save path data
        data = {
            "gripper_opens": gripper_opens,
            "action_start": action_start,
            "action_end": action_end,
            "object_trajectory": object_positions2d.tolist(),
            "intrinsic": intrinsic.tolist(),
            "extrinsic": extrinsic.tolist(),
            "key_point_indexes": key_point_indexes,
        }
        if visualize:
            json.dump(data, open(os.path.join(save_path, f"data.json"), "w"), indent=4)

        # 9. save prompt
        if instruction is not None and visualize:
            with open(os.path.join(save_path, f"lang.txt"), "w") as f:
                f.write(instruction)

        # 10. save first frame image
        if visualize:
            cv2.imwrite(os.path.join(save_path, f"im_0.png"), cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR))
        end_time = time.time()
        self.time_recording['save_time'].append(end_time - start_time)
        self.time_recording['total_time'].append(end_time - global_start)

        return {
            "gripper_opens": gripper_opens,
            "action_start": action_start,
            "action_end": action_end,
            "first_frame_object_mask": first_frame_object_mask,
            "first_frame_gripper_mask": first_frame_gripper_mask,
            "gripper_3d_path": gripper_3d_path,
            "object_pcd": object_pcd.cpu().numpy(),
            "object_rgb": object_rgb.cpu().numpy(),
            "intrinsic": intrinsic,
            "extrinsic": extrinsic,
            "data": data,
            "scene_info_3d": scene_info_3d,
            "raw_path": raw_path,
            "optimized_path": optimized_path,
        }


if __name__ == "__main__":
    path_plan_pipe = ManipulationPathPlanPipeline()
    image_path = "path_planning/example1.png"
    path = path_plan_pipe.plan(
        image_path, [300, 180], [400, 190],
        instruction="put the corn in sink",
        n_optimizer_iters=200, visualize=False,
        save_path="path_planning/example1"
        )
    # reset time recording, as the first step loads all models and takes a long time
    path_plan_pipe.time_recording = {
        k:[] for k in path_plan_pipe.time_recording.keys()
    }

    # image_path = "path_planning/example2.png"
    # path = path_plan_pipe.plan(
    #     image_path, [380, 60], [370, 300],
    #     instruction="put the balsam pear in sink",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example2_variation1"
    # )

    # image_path = "path_planning/example2.png"
    # path = path_plan_pipe.plan(
    #     image_path, [380, 60], [80, 200],
    #     instruction="put the balsam pear in pot",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example2_variation2"
    # )


    # image_path = "path_planning/example2.png"
    # path = path_plan_pipe.plan(
    #     image_path, [80, 118], [370, 300],
    #     instruction="put the pot in sink",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example2_variation3"
    # )

    # image_path = "path_planning/example2.png"
    # path = path_plan_pipe.plan(
    #     image_path, [98, 243], [370, 300],
    #     instruction="put the pot in sink",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example2_variation4"
    # )


    image_path = "path_planning/example2.png"
    path = path_plan_pipe.plan(
        image_path, [171, 182], [370, 300],
        instruction="put the pot in sink",
        n_optimizer_iters=200, visualize=False,
        save_path="path_planning/example2_variation5"
    )

    # image_path = "path_planning/example2.png"
    # path = path_plan_pipe.plan(
    #     image_path, [18, 147], [370, 300],
    #     instruction="put the pot in sink",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example2_variation6"
    # )

    # image_path = "path_planning/example2.png"
    # path = path_plan_pipe.plan(
    #     image_path, [31, 240], [370, 300],
    #     instruction="put the pot in sink",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example2_variation7"
    # )


    # image_path = "path_planning/example3.png"
    # path = path_plan_pipe.plan(
    #     image_path, [367, 158], [483, 375],
    #     instruction="put the pepper in sink",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example3_variation1"
    # )


    # image_path = "path_planning/example3.png"
    # path = path_plan_pipe.plan(
    #     image_path, [112, 232], [483, 375],
    #     instruction="put the carrot in sink",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example3_variation2"
    # )

    # image_path = "path_planning/example3.png"
    # path = path_plan_pipe.plan(
    #     image_path, [350, 350], [483, 375],
    #     instruction="put the eggplant in sink",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example3_variation3"
    # )

    # image_path = "path_planning/example3.png"
    # path = path_plan_pipe.plan(
    #     image_path, [511, 99], [483, 375],
    #     instruction="put the corn in sink",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example3_variation4"
    # )

    # image_path = "path_planning/example3.png"
    # path = path_plan_pipe.plan(
    #     image_path, [177, 84], [483, 375],
    #     instruction="put the knife in sink",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example3_variation5"
    # )
    # # 114.60s for 10 examples, about 11.5s per example


    # image_path = "path_planning/example3.png"
    # path = path_plan_pipe.plan(
    #     image_path, [222, 131], [483, 375],
    #     instruction="put the pot in sink",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example3_variation6"
    # )


    # image_path = "path_planning/example3.png"
    # path = path_plan_pipe.plan(
    #     image_path, [580, 155], [483, 375],
    #     instruction="put the lip in sink",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example3_variation7"
    # )


    # image_path = "path_planning/example3.png"
    # path = path_plan_pipe.plan(
    #     image_path, [536, 354], [222, 218],
    #     instruction="take the pumpkin out and put to the left of the burners",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example3_variation8"
    # )


    # image_path = "path_planning/example4.png"
    # path = path_plan_pipe.plan(
    #     image_path, [268, 160], [398, 325],
    #     instruction="put the carrot in pot",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example4_variation1"
    # )


    # image_path = "path_planning/example4.png"
    # path = path_plan_pipe.plan(
    #     image_path, [278, 370], [398, 325],
    #     instruction="put the strawberry in pot",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example4_variation2"
    # )


    # image_path = "path_planning/example4.png"
    # path = path_plan_pipe.plan(
    #     image_path, [177, 260], [398, 325],
    #     instruction="put the broccoli in pot",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example4_variation3"
    # )


    # image_path = "path_planning/example4.png"
    # path = path_plan_pipe.plan(
    #     image_path, [548, 344], [398, 325],
    #     instruction="put the onion in pot",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example4_variation4"
    # )

    # image_path = "path_planning/example4.png"
    # path = path_plan_pipe.plan(
    #     image_path, [334, 295], [514, 438],
    #     instruction="put the pot in sink",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example4_variation5"
    # )

    # image_path = "path_planning/example5.png"
    # path = path_plan_pipe.plan(
    #     image_path, [277, 295], [342, 277],
    #     instruction="pickup the cube and place it on top of the blue arch",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example5_variation1"
    # )


    # image_path = "path_planning/example6.png"
    # path = path_plan_pipe.plan(
    #     image_path, [303, 407], [216, 310],
    #     instruction="Put the blue triangle on top of the cube",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example6_variation1"
    # )


    # image_path = "path_planning/example6.png"
    # path = path_plan_pipe.plan(
    #     image_path, [276, 246], [216, 310],
    #     instruction="Put the triangular prism on top of the cube",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example6_variation2"
    # )


    # image_path = "path_planning/example7.png"
    # path = path_plan_pipe.plan(
    #     image_path, [218, 144], [440, 183],
    #     instruction="put the green object between two right burners",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example7_variation1"
    # )


    # image_path = "path_planning/example8.png"
    # path = path_plan_pipe.plan(
    #     image_path, [422, 328], [307, 216],
    #     instruction="moved the silver lid over the silver pot to close it",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example8_variation1"
    # )


    # image_path = "path_planning/example8.png"
    # path = path_plan_pipe.plan(
    #     image_path, [402, 233], [307, 216],
    #     instruction="moved the strawberry into the silver pot",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example8_variation2"
    # )


    # image_path = "path_planning/example10.png"
    # path = path_plan_pipe.plan(
    #     image_path, [352, 281], [192, 89],
    #     instruction="put the green object to the upper left of the table",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example10_variation1"
    # )


    # image_path = "path_planning/example10.png"
    # path = path_plan_pipe.plan(
    #     image_path, [165, 273], [192, 89],
    #     instruction="put the fork to the upper left of the table",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example10_variation2"
    # )

    # image_path = "path_planning/example10.png"
    # path = path_plan_pipe.plan(
    #     image_path, [524, 140], [192, 89],
    #     instruction="put the toy to the upper left of the table",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example10_variation3"
    # )

    # image_path = "path_planning/example10.png"
    # path = path_plan_pipe.plan(
    #     image_path, [305, 232], [192, 89],
    #     instruction="put the pot to the upper left of the table",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example10_variation4"
    # )

    # image_path = "path_planning/example11.png"
    # path = path_plan_pipe.plan(
    #     image_path, [410, 341], [580, 277],
    #     instruction="put the green pepper on the top right of the table",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example11_variation1"
    # )


    # image_path = "path_planning/example11.png"
    # path = path_plan_pipe.plan(
    #     image_path, [275, 410], [580, 277],
    #     instruction="put the tomato on the top right of the table",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example11_variation2"
    # )


    # image_path = "path_planning/example11.png"
    # path = path_plan_pipe.plan(
    #     image_path, [36, 228], [580, 277],
    #     instruction="put the broccoli on the top right of the table",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example11_variation3"
    # )

    # image_path = "path_planning/example12.png"
    # path = path_plan_pipe.plan(
    #     image_path, [267, 200], [99, 249],
    #     instruction="put the red spoon on the left lower edge of stove",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example12_variation1"
    # )

    # image_path = "path_planning/example12.png"
    # path = path_plan_pipe.plan(
    #     image_path, [257, 333], [99, 249],
    #     instruction="put the orange object on the left lower edge of stove",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example12_variation2"
    # )


    # image_path = "path_planning/example13.png"
    # path = path_plan_pipe.plan(
    #     image_path, [63, 213], [581, 393],
    #     instruction="put the red wine on the right part of the stove",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example13_variation1"
    # )

    # image_path = "path_planning/example13.png"
    # path = path_plan_pipe.plan(
    #     image_path, [190, 129], [581, 393],
    #     instruction="put the carrot on the right part of the stove",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example13_variation2"
    # )

    # image_path = "path_planning/example13.png"
    # path = path_plan_pipe.plan(
    #     image_path, [66, 133], [581, 393],
    #     instruction="put the plate on the right part of the stove",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example13_variation3"
    # )


    # image_path = "path_planning/example13.png"
    # path = path_plan_pipe.plan(
    #     image_path, [111, 83], [581, 393],
    #     instruction="put the cabbage on the right part of the stove",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example13_variation4"
    # )

    # image_path = "path_planning/example13.png"
    # path = path_plan_pipe.plan(
    #     image_path, [161, 99], [581, 393],
    #     instruction="put the broccoli on the right part of the stove",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example13_variation5"
    # )

    # image_path = "path_planning/example13.png"
    # path = path_plan_pipe.plan(
    #     image_path, [172, 57], [581, 393],
    #     instruction="put the green can on the right part of the stove",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example13_variation6"
    # )

    # image_path = "path_planning/example13.png"
    # path = path_plan_pipe.plan(
    #     image_path, [341, 294], [581, 393],
    #     instruction="put the onion on the right part of the stove",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example13_variation7"
    # )


    # image_path = "path_planning/example13.png"
    # path = path_plan_pipe.plan(
    #     image_path, [434, 329], [581, 393],
    #     instruction="put the red pepper on the right part of the stove",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example13_variation8"
    # )


    # image_path = "path_planning/example14.png"
    # path = path_plan_pipe.plan(
    #     image_path, [232, 203], [581, 393],
    #     instruction="put the onion into silver pot",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example14_variation1"
    # )

    # image_path = "path_planning/example14.png"
    # path = path_plan_pipe.plan(
    #     image_path, [295, 194], [581, 393],
    #     instruction="put the carrot into silver pot",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example14_variation2"
    # )

    # image_path = "path_planning/example14.png"
    # path = path_plan_pipe.plan(
    #     image_path, [332, 316], [581, 393],
    #     instruction="put the pumpkin into silver pot",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example14_variation3"
    # )


    # image_path = "path_planning/example14.png"
    # path = path_plan_pipe.plan(
    #     image_path, [485, 189], [581, 393],
    #     instruction="put the cabbage into silver pot",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example14_variation4"
    # )


    # image_path = "path_planning/example14.png"
    # path = path_plan_pipe.plan(
    #     image_path, [526, 286], [581, 393],
    #     instruction="put the green can into silver pot",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example14_variation5"
    # )

    # image_path = "path_planning/example14.png"
    # path = path_plan_pipe.plan(
    #     image_path, [617, 328], [581, 393],
    #     instruction="put the banana into silver pot",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example14_variation6"
    # )


    # image_path = "path_planning/example14.png"
    # path = path_plan_pipe.plan(
    #     image_path, [427, 79], [581, 393],
    #     instruction="put the white bottle into silver pot",
    #     n_optimizer_iters=200, visualize=False,
    #     save_path="path_planning/example14_variation7"
    # )

    # print("Time recording:")
    # for k, v in path_plan_pipe.time_recording.items():
    #     print(f"{k}: {np.mean(v):.4f} seconds, total {len(v)} runs")
    # print("All done!")
