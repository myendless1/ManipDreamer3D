import os
import nksr
import torch
import torch.nn.functional as F
import numpy as np
import open3d as o3d
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.utils.geometry import unproject_depth_map_to_point_map
from torchvision import transforms as TF
from PIL import Image


def process_image_np_arrays(image_np_arrays, mode="crop"):
    images = []
    shapes = set()
    to_tensor = TF.ToTensor()
    target_size = 518
    for img in image_np_arrays:
        img = Image.fromarray(img)
        img = img.convert("RGB")
        width, height = img.size
        if mode == "pad":
            # Make the largest dimension 518px while maintaining aspect ratio
            if width >= height:
                new_width = target_size
                # Make divisible by 14
                new_height = round(height * (new_width / width) / 14) * 14
            else:
                new_height = target_size
                # Make divisible by 14
                new_width = round(width * (new_height / height) / 14) * 14
        else:  # mode == "crop"
            # Original behavior: set width to 518px
            new_width = target_size
            # Calculate height maintaining aspect ratio, divisible by 14
            new_height = round(height * (new_width / width) / 14) * 14
        # Resize with new dimensions (width, height)
        img = img.resize((new_width, new_height), Image.Resampling.BICUBIC)
        img = to_tensor(img)  # Convert to tensor (0, 1)
        # Center crop height if it's larger than 518 (only in crop mode)
        if mode == "crop" and new_height > target_size:
            start_y = (new_height - target_size) // 2
            img = img[:, start_y : start_y + target_size, :]
        # For pad mode, pad to make a square of target_size x target_size
        if mode == "pad":
            h_padding = target_size - img.shape[1]
            w_padding = target_size - img.shape[2]
            if h_padding > 0 or w_padding > 0:
                pad_top = h_padding // 2
                pad_bottom = h_padding - pad_top
                pad_left = w_padding // 2
                pad_right = w_padding - pad_left
                # Pad with white (value=1.0)
                img = torch.nn.functional.pad(
                    img,
                    (pad_left, pad_right, pad_top, pad_bottom),
                    mode="constant",
                    value=1.0,
                )
        shapes.add((img.shape[1], img.shape[2]))
        images.append(img)
    # Check if we have different shapes
    # In theory our model can also work well with different shapes
    if len(shapes) > 1:
        print(f"Warning: Found images with different shapes: {shapes}")
        # Find maximum dimensions
        max_height = max(shape[0] for shape in shapes)
        max_width = max(shape[1] for shape in shapes)
        # Pad images if necessary
        padded_images = []
        for img in images:
            h_padding = max_height - img.shape[1]
            w_padding = max_width - img.shape[2]
            if h_padding > 0 or w_padding > 0:
                pad_top = h_padding // 2
                pad_bottom = h_padding - pad_top
                pad_left = w_padding // 2
                pad_right = w_padding - pad_left
                img = torch.nn.functional.pad(
                    img,
                    (pad_left, pad_right, pad_top, pad_bottom),
                    mode="constant",
                    value=1.0,
                )
            padded_images.append(img)
        images = padded_images
    images = torch.stack(images)  # concatenate images
    # Ensure correct shape when single image
    if len(image_np_arrays) == 1:
        # Verify shape is (1, C, H, W)
        if images.dim() == 3:
            images = images.unsqueeze(0)
    return images


class OccupancyGenerator:
    def __init__(self, config, model_pool, device="cuda", dtype=torch.float16):
        self.device = device
        self.dtype = dtype
        self.voxel_size = config['occupancy_path_planning']['voxel_size']
        self.model_pool = model_pool  # Initialize ModelPool with required arguments
        self.bbox = None
        self.origin_indexed_coords = None

    @property
    def vggt(self):
        return self.model_pool.vggt_model

    def generate_from_images(self, image_names, conf_thres=1.0, ply_path=None):
        if isinstance(image_names, list) and isinstance(image_names[0], str):
            images = load_and_preprocess_images(image_names).to(self.device)
        elif isinstance(image_names, list) and isinstance(image_names[0], np.ndarray):
            images = process_image_np_arrays(image_names).to(self.device)

        with torch.no_grad():
            with torch.cuda.amp.autocast(dtype=self.dtype):
                images = images[None]  # add batch dimension
                aggregated_tokens_list, ps_idx = self.vggt.aggregator(images)

            pose_enc = self.vggt.camera_head(aggregated_tokens_list)[-1]
            extrinsic, intrinsic = pose_encoding_to_extri_intri(
                pose_enc, images.shape[-2:]
            )

            depth_map, depth_conf = self.vggt.depth_head(
                aggregated_tokens_list, images, ps_idx
            )

            batch_idx = 0
            point_map = unproject_depth_map_to_point_map(
                depth_map[batch_idx], extrinsic[batch_idx], intrinsic[batch_idx]
            )

            conf_mask = depth_conf >= conf_thres
            point_rgbs = images[batch_idx].permute(0, 2, 3, 1).reshape(-1, 3)
            point_coords = torch.tensor(point_map.reshape(-1, 3))

            if ply_path:
                self._save_point_cloud(
                    point_coords.cpu().numpy(), point_rgbs.cpu().numpy(), ply_path
                )

            self.point_info = {
                "point_coords": point_coords.cpu(),
                "point_rgbs": point_rgbs.cpu(),
                "extrinsic": extrinsic[batch_idx].cpu(),
                "intrinsic": intrinsic[batch_idx].cpu(),
                "depth_map": depth_map.cpu(),
                "depth_conf": depth_conf.cpu(),
                "conf_mask": conf_mask.cpu(),
                "points_image_height": point_map.shape[1],
                "points_image_width": point_map.shape[2],
            }
            return self.point_info

    def generate_from_images_multi_timesteps(
        self, image_names, conf_thres=1.0, ply_path=None
    ):
        if isinstance(image_names, list) and isinstance(image_names[0], str):
            images = load_and_preprocess_images(image_names).to(self.device)
        elif isinstance(image_names, list) and isinstance(image_names[0], np.ndarray):
            images = process_image_np_arrays(image_names).to(self.device)

        with torch.no_grad():
            with torch.cuda.amp.autocast(dtype=self.dtype):
                images = images[None]  # add batch dimension
                aggregated_tokens_list, ps_idx = self.vggt.aggregator(images)

            pose_enc = self.vggt.camera_head(aggregated_tokens_list)[-1]
            extrinsic, intrinsic = pose_encoding_to_extri_intri(
                pose_enc, images.shape[-2:]
            )

            depth_map, depth_conf = self.vggt.depth_head(
                aggregated_tokens_list, images, ps_idx
            )

            batch_idx = 0
            point_map = unproject_depth_map_to_point_map(
                depth_map[batch_idx], extrinsic[batch_idx], intrinsic[batch_idx]
            )

            conf_mask = depth_conf >= conf_thres
            point_rgbs = images[batch_idx].permute(0, 2, 3, 1)
            point_coords = torch.tensor(point_map)

            if ply_path:
                self._save_point_cloud(
                    point_coords.reshape(-1, 3).cpu().numpy(),
                    point_rgbs.reshape(-1, 3).cpu().numpy(),
                    ply_path,
                )

            self.point_info = {
                "point_coords": point_coords.cpu(),
                "point_rgbs": point_rgbs.cpu(),
                "extrinsic": extrinsic[batch_idx].cpu(),
                "intrinsic": intrinsic[batch_idx].cpu(),
                "depth_map": depth_map[batch_idx].cpu(),
                "depth_conf": depth_conf[batch_idx].cpu(),
                "conf_mask": conf_mask[batch_idx].cpu(),
                "points_image_height": point_map.shape[1],
                "points_image_width": point_map.shape[2],
            }
            return self.point_info

    def resample_with_nksr(
        self,
        input_xyz=None,
        input_rgb=None,
        chunk_size=-1,
        mesh_ply_path=None,
        resampled_ply_path=None,
        n_points=None,
    ):
        if input_xyz is None or input_rgb is None:
            input_xyz = self.point_info["point_coords"].to(self.device).to(self.dtype)
            input_rgb = self.point_info["point_rgbs"].to(self.device).to(self.dtype)
        else:
            input_xyz = torch.tensor(input_xyz, dtype=self.dtype, device=self.device)
            input_rgb = torch.tensor(input_rgb, dtype=self.dtype, device=self.device)
        input_sensor = (
            torch.tensor([0, 0, 0], dtype=self.dtype)
            .view(1, 3)
            .repeat(input_xyz.shape[0], 1)
            .to(self.device)
        )

        reconstructor = self.model_pool.reconstructor

        # Reconstruct mesh with colors
        field = reconstructor.reconstruct(
            input_xyz.float(),
            sensor=input_sensor.float(),
            chunk_size=chunk_size,
            preprocess_fn=nksr.get_estimate_normal_preprocess_fn(64, 85.0),
        )
        mesh = field.extract_dual_mesh()

        # Create Open3D point cloud from original points for color mapping
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(input_xyz.cpu().numpy())
        pcd.colors = o3d.utility.Vector3dVector(input_rgb.cpu().numpy())

        # Create Open3D mesh and paint with nearest neighbor colors
        o3d_mesh = o3d.geometry.TriangleMesh(
            vertices=o3d.utility.Vector3dVector(mesh.v.cpu().numpy()),
            triangles=o3d.utility.Vector3iVector(mesh.f.cpu().numpy()),
        )

        # Compute vertex colors by finding nearest neighbors from original
        # point cloud
        kdtree = o3d.geometry.KDTreeFlann(pcd)
        mesh_colors = np.zeros_like(mesh.v.cpu().numpy())

        for i in range(len(mesh.v)):
            _, idx, _ = kdtree.search_knn_vector_3d(o3d_mesh.vertices[i], 1)
            mesh_colors[i] = pcd.colors[idx[0]]

        o3d_mesh.vertex_colors = o3d.utility.Vector3dVector(mesh_colors)

        if mesh_ply_path:
            o3d.io.write_triangle_mesh(mesh_ply_path, o3d_mesh)

        # Sample points uniformly from the colored mesh
        num_points = n_points or input_xyz.shape[0]
        sampled_pcd = o3d_mesh.sample_points_uniformly(number_of_points=num_points)
        sampled_points = np.asarray(sampled_pcd.points)
        sampled_colors = np.asarray(sampled_pcd.colors)

        if resampled_ply_path:
            self._save_point_cloud(sampled_points, sampled_colors, resampled_ply_path)

        # Update point_info with resampled points and colors
        self.point_info["point_coords"] = torch.from_numpy(sampled_points)
        self.point_info["point_rgbs"] = torch.from_numpy(sampled_colors)

        return sampled_points, sampled_colors

    def init_origin_coord(self):
        origin_coord = torch.tensor([0, 0, 0], device=self.device, dtype=self.dtype)
        normalized_origin_coord = self.minmax_normalize_point_coords(
            origin_coord[None, :]
        )[0]
        origin_indexed_coord = self.normalized_to_indexed_coords(
            normalized_origin_coord
        )
        self.origin_indexed_coords = origin_indexed_coord.long().cpu().squeeze(0)
        return origin_indexed_coord

    def minmax_normalize_point_coords(self, point_coords, bbox=None):
        if self.bbox is not None:
            bbox = self.bbox

        if bbox is not None:
            assert (
                len(bbox) == 3
            ), "bbox must be a list of three tuples: [(x_min, x_max), (y_min, y_max), (z_min, z_max)]"
            x_min, x_max = bbox[0]
            y_min, y_max = bbox[1]
            z_min, z_max = bbox[2]
        else:
            assert point_coords.shape[-1] == 3, "point_coords must be of shape [N, 3]"
            x_min, x_max = (
                point_coords[:, 0].min().item(),
                point_coords[:, 0].max().item(),
            )
            y_min, y_max = (
                point_coords[:, 1].min().item(),
                point_coords[:, 1].max().item(),
            )
            z_min, z_max = (
                point_coords[:, 2].min().item(),
                point_coords[:, 2].max().item(),
            )

        shape = point_coords.shape
        point_coords = point_coords.reshape(-1, 3)
        out = torch.zeros_like(
            point_coords, dtype=point_coords.dtype, device=point_coords.device
        )
        out[:, 0] = (point_coords[:, 0] - x_min) / (x_max - x_min) * 2 - 1
        out[:, 1] = (point_coords[:, 1] - y_min) / (y_max - y_min) * 2 - 1
        out[:, 2] = (point_coords[:, 2] - z_min) / (z_max - z_min) * 2 - 1
        return out.reshape(shape), [(x_min, x_max), (y_min, y_max), (z_min, z_max)]

    def minmax_denormalize_point_coords(self, point_coords, bbox):
        shape = point_coords.shape
        point_coords = point_coords.reshape(-1, 3)
        out = torch.zeros_like(
            point_coords, dtype=point_coords.dtype, device=point_coords.device
        )
        x_min, x_max = bbox[0]
        y_min, y_max = bbox[1]
        z_min, z_max = bbox[2]
        out[:, 0] = (point_coords[:, 0] + 1) / 2 * (x_max - x_min) + x_min
        out[:, 1] = (point_coords[:, 1] + 1) / 2 * (y_max - y_min) + y_min
        out[:, 2] = (point_coords[:, 2] + 1) / 2 * (z_max - z_min) + z_min
        return out.reshape(shape)

    def normalized_to_indexed_coords(self, normalized_coords):
        shape = normalized_coords.shape
        normalized_coords = normalized_coords.reshape(-1)
        delta = 1 / self.voxel_size
        indexed_coords = (normalized_coords + 1) / delta / 2 - 1
        return indexed_coords.reshape(shape)

    def generate_occupancy_grid(
        self,
        point_coords=None,
        point_colors=None,
        torch_device="cuda",
        torch_dtype=torch.float32,
        handle_color=True,
    ):
        point_coords = (
            (
                point_coords
                if point_coords is not None
                else self.point_info["point_coords"]
            )
            .to(torch_device)
            .to(torch_dtype)
        )  # [N, 3]
        point_colors = (
            (
                point_colors
                if point_colors is not None
                else self.point_info["point_rgbs"]
            )
            .to(torch_device)
            .to(torch_dtype)
        )

        normalized_point_coords, bbox = self.minmax_normalize_point_coords(point_coords)
        self.bbox = bbox
        self.init_origin_coord()
        if handle_color:
            points_info = torch.cat(
                [
                    point_colors,
                    torch.ones(
                        (normalized_point_coords.shape[0], 1), device=torch_device
                    ),
                ],
                dim=-1,
            )  # [N, 4] (R, G, B, occupancy)

        x_centers = y_centers = z_centers = (
            2
            * torch.arange(
                -self.voxel_size / 2 + 0.5,
                self.voxel_size / 2,
                1,
                device=point_coords.device,
            )
            / self.voxel_size
        )

        grid_centers = torch.stack(
            torch.meshgrid(x_centers, y_centers, z_centers, indexing="ij"), dim=-1
        ).to(
            torch_device
        )  # [voxel_size, voxel_size, voxel_size, 3]
        grid_centers_flat = grid_centers.reshape(-1, 3)
        true_grid_centers = self.minmax_denormalize_point_coords(
            grid_centers, bbox
        )  # [voxel_size^3, 3]

        max_matrix_size = 1024 * 1024 * 1024 * 4  # ~ 33GB Memory required
        voxel_distance = 2 / self.voxel_size
        neighbor_distance_threshold = voxel_distance  # * 0.5
        grid_num_trunk_size = max_matrix_size // point_coords.shape[0]
        num_trunks = (
            grid_centers_flat.shape[0] + grid_num_trunk_size - 1
        ) // grid_num_trunk_size
        K = 5  # Number of nearest neighbors to consider
        feat_dim = 4 if handle_color else 1

        grid_info = torch.zeros(
            (grid_centers_flat.shape[0], feat_dim),
            device=torch_device,
            dtype=torch.float32,
        )

        for i in range(num_trunks):
            start_idx = i * grid_num_trunk_size
            end_idx = min((i + 1) * grid_num_trunk_size, grid_centers_flat.shape[0])
            grid_centers_trunk = grid_centers_flat[start_idx:end_idx]

            # Calculate distances to all points in the trunk
            distances = torch.cdist(grid_centers_trunk, normalized_point_coords, p=2)

            # Find K nearest neighbors
            k_neighbor_dists, k_neighbor_indices = torch.topk(
                distances, k=K, largest=False, sorted=False
            )
            # (B, K, 3)
            k_negihbor_points = normalized_point_coords[k_neighbor_indices]
            max_distance_xyzs = (
                (grid_centers_trunk.unsqueeze(1) - k_negihbor_points)
                .abs()
                .max(dim=-1)[0]
            )  # as the occ is cube, the distance is the max distance in x, y, z direction

            # Gather colors and occupancy from nearest neighbors
            invalid_mask = max_distance_xyzs > neighbor_distance_threshold
            k_neighbor_dists[invalid_mask] = torch.inf
            nearest_info = points_info[k_neighbor_indices].reshape(-1, K, feat_dim)
            # Avoid division by zero
            nearest_weight = 1 / (k_neighbor_dists + 1e-6)
            nearest_weight = nearest_weight / (
                nearest_weight.sum(dim=1, keepdim=True) + 1e-6
            )  # Normalize weights

            grid_info_trunk = torch.sum(
                nearest_info * nearest_weight.unsqueeze(-1), dim=1
            )  # Weighted average
            grid_info[start_idx:end_idx] = grid_info_trunk
            del (
                distances,
                k_neighbor_dists,
                k_neighbor_indices,
                k_negihbor_points,
                max_distance_xyzs,
                nearest_info,
                nearest_weight,
                grid_info_trunk,
            )

        if handle_color:
            grid_color = grid_info[..., :3].reshape(
                self.voxel_size, self.voxel_size, self.voxel_size, 3
            )
            grid_occupancy = grid_info[..., 3].reshape(
                self.voxel_size, self.voxel_size, self.voxel_size
            )
        else:
            grid_color = None
            grid_occupancy = grid_info.reshape(
                self.voxel_size, self.voxel_size, self.voxel_size
            )

        occupied_mask = grid_occupancy > 0.5
        occupied_grid_centers = grid_centers[occupied_mask]
        occupied_grid_color = (
            grid_color[occupied_mask] if grid_color is not None else None
        )
        true_occupied_grid_centers = true_grid_centers[occupied_mask]
        x, y, z = np.where(occupied_mask.cpu().numpy())
        occupied_coord = np.stack([x, y, z], axis=-1)  # [N, 3]

        self.grid_occupancy = grid_occupancy.cpu()
        self.grid_centers = grid_centers.cpu()
        self.true_grid_centers = true_grid_centers.cpu()
        self.occupied_grid_centers = occupied_grid_centers.cpu()
        self.occupied_grid_color = (
            occupied_grid_color.cpu() if occupied_grid_color is not None else None
        )
        self.true_occupied_grid_centers = true_occupied_grid_centers.cpu()
        self.occupied_coord = occupied_coord

        return {
            "grid_centers": self.grid_centers,
            "true_grid_centers": self.true_grid_centers,
            "grid_occupancy": self.grid_occupancy,
            "occupied_grid_centers": self.occupied_grid_centers,
            "occupied_grid_color": self.occupied_grid_color,
            "true_occupied_grid_centers": self.true_occupied_grid_centers,
            "occupied_coord": self.occupied_coord,
            "voxel_size": self.voxel_size,
            "bbox": self.bbox,
        }

    def _save_point_cloud(self, points, colors, path):
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        if colors is not None:
            pcd.colors = o3d.utility.Vector3dVector(colors)
        o3d.io.write_point_cloud(path, pcd)

    def generate_scene_info_3d(self, image_np):
        """
        从单张图片生成3D场景信息

        参数:
            image_np: numpy数组形式的单张图片

        返回:
            包含点云、颜色、相机参数等信息的字典
        """
        # 使用generate_from_images处理单张图片
        scene_info = self.generate_from_images([image_np])

        # 返回精简后的3D场景信息
        return {
            "point_coords": scene_info["point_coords"],  # 点云坐标 [N, 3]
            "point_rgbs": scene_info["point_rgbs"],  # 点云颜色 [N, 3]
            "extrinsic": scene_info["extrinsic"][0],  # 相机外参 [3, 4]
            "intrinsic": scene_info["intrinsic"][0],  # 相机内参 [3, 3]
            # 深度图 [H, W]
            "depth_map": scene_info["depth_map"][0, 0].unsqueeze(-1),
            "depth_conf": scene_info["depth_conf"][0, 0],  # 深度置信度 [H, W]
            "conf_mask": scene_info["conf_mask"][0, 0],  # 置信度掩码 [H, W]
            # 点云对应的图片高度
            "points_image_height": scene_info["points_image_height"],
            # 点云对应的图片宽度
            "points_image_width": scene_info["points_image_width"],
        }

    def resample_points_in_scene(self, scene_info_3d):
        """
        使用NKSR对点云进行重建和重采样

        参数:
            scene_info_3d: generate_scene_info_3d返回的3D场景信息

        返回:
            更新后的3D场景信息，点云和颜色已被重采样
        """
        # 从场景信息中提取点云和颜色
        point_coords = scene_info_3d["point_coords"]
        point_rgbs = scene_info_3d["point_rgbs"]

        # 使用NKSR进行重建和重采样
        resampled_points, resampled_colors = self.resample_with_nksr(
            input_xyz=point_coords, input_rgb=point_rgbs
        )

        # 更新场景信息中的点云和颜色
        scene_info_3d["point_coords"] = torch.from_numpy(resampled_points)
        scene_info_3d["point_rgbs"] = torch.from_numpy(resampled_colors)
        # remove these keys as they are not corresponding to the point cloud
        scene_info_3d.pop("depth_map", None)
        scene_info_3d.pop("depth_conf", None)
        scene_info_3d.pop("conf_mask", None)

        return scene_info_3d

    def add_occupancy_grid(self, scene_info_3d):
        """
        为3D场景信息添加占据网格

        参数:
            scene_info_3d: generate_scene_info_3d返回的3D场景信息

        返回:
            包含占据网格的更新后的3D场景信息
        """
        # 从场景信息中提取点云坐标和颜色
        point_coords = scene_info_3d["point_coords"]
        point_rgbs = scene_info_3d["point_rgbs"]

        # 生成占据网格
        occupancy_grid = self.generate_occupancy_grid(
            point_coords=point_coords, point_colors=point_rgbs
        )

        # 将占据网格信息添加到场景信息中
        scene_info_3d.update(occupancy_grid)

        return scene_info_3d
