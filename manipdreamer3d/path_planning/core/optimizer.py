import torch
import numpy as np
from scipy.ndimage import distance_transform_edt
from tqdm import tqdm
from manipdreamer3d.path_planning.utils.geometry import interpolate_continuous_values


class TrajectoryOptimizer:
    def __init__(self, config, sdf_grid, torch_device="cpu"):
        self.config = config
        self.sdf_grid = torch.tensor(sdf_grid, dtype=torch.float32).to(torch_device)
        self.torch_device = torch_device
        # Safety margin for collision avoidance, can be adjusted based on the
        # scale of the SDF grid
        self.safety_margin = config['occupancy_path_planning']['safety_margin']

    def optimize_single_trajectorys(
        self,
        trajectory,
        key_point_indexes=None,
        num_iter=100,
        lr=0.1,
        loss_weights={},
        safety_margin=10,
    ):
        """Optimize trajectory while keeping key points fixed."""
        original_safety_margin = self.safety_margin
        self.safety_margin = safety_margin
        if key_point_indexes is None:
            key_point_indexes = [0, len(trajectory) - 1]

        # Prepare indices and ensure sorted order
        key_point_indexes = sorted(set(key_point_indexes))
        all_indices = range(len(trajectory))
        optim_indices = [i for i in all_indices if i not in key_point_indexes]

        # Handle case with nothing to optimize
        if not optim_indices:
            return trajectory

        # Create base trajectory tensor (detached)
        traj_init = torch.tensor(
            trajectory, dtype=torch.float32, device=self.torch_device
        )

        # Create optimizable parameter only for non-key points
        optim_traj = torch.nn.Parameter(
            traj_init[optim_indices].clone(), requires_grad=True
        )
        optimizer = torch.optim.Adam([optim_traj], lr=lr)

        # Track key point positions (for loss computation)
        key_point_positions = traj_init[key_point_indexes]

        # Optimization loop
        p_bar = tqdm(range(num_iter), desc="Optimizing Trajectory")
        for i in p_bar:
            optimizer.zero_grad()

            # Construct full trajectory combining fixed and optim points
            full_traj = torch.zeros_like(traj_init)
            full_traj[key_point_indexes] = key_point_positions
            full_traj[optim_indices] = optim_traj

            # Compute loss
            loss, losses = self._compute_loss(
                full_traj, optim_indices=optim_indices, loss_weights=loss_weights
            )

            # Gradient update
            loss.backward()
            torch.nn.utils.clip_grad_norm_([optim_traj], max_norm=0.5)
            optimizer.step()
            p_bar.set_postfix({k: v.item() for k, v in losses.items()})

        # Construct final trajectory
        with torch.no_grad():
            final_traj = torch.zeros_like(traj_init)
            final_traj[key_point_indexes] = key_point_positions
            final_traj[optim_indices] = optim_traj

        self.safety_margin = original_safety_margin  # Restore original safety margin

        return final_traj.cpu().numpy()

    def optimize(
        self,
        trajectory,
        key_point_indexes=None,
        num_iter=100,
        lr=0.1,
        loss_weights={},
        safety_margin=10,
    ):
        """Optimize trajectory while keeping key points fixed."""
        n_splits = len(key_point_indexes) - 1
        final_traj = np.zeros(list(trajectory.shape), dtype=np.float32)
        for split_idx in range(n_splits):
            start_idx = key_point_indexes[split_idx]
            end_idx = key_point_indexes[split_idx + 1]
            sub_trajectory = trajectory[start_idx : end_idx + 1]

            # Optimize the sub-trajectory
            optimized_sub_traj = self.optimize_single_trajectorys(
                sub_trajectory,
                key_point_indexes=[0, len(sub_trajectory) - 1],
                num_iter=num_iter,
                lr=lr,
                loss_weights=loss_weights,
                safety_margin=safety_margin,
            )

            # Replace the original segment with the optimized one
            final_traj[start_idx : end_idx + 1] = optimized_sub_traj

        return final_traj

    def post_process_optimized_path(self, optimized_path_voxel, key_point_indexes, target_length=-1):
        """Post-process optimized path to ensure key points are preserved."""
        # Ensure key points are at their original positions
        target_length = target_length if target_length > 0 else len(optimized_path_voxel)
        path_length_total = np.linalg.norm(
            optimized_path_voxel[1:] - optimized_path_voxel[:-1], axis=-1
        ).sum()
        sub_path_lengths = []
        for key_point_idx in range(len(key_point_indexes) - 1):
            start_idx = key_point_indexes[key_point_idx]
            end_idx = key_point_indexes[key_point_idx + 1]
            sub_path = optimized_path_voxel[start_idx : end_idx + 1]
            sub_path_length = np.linalg.norm(
                sub_path[1:] - sub_path[:-1], axis=-1
            ).sum()
            sub_path_lengths.append(sub_path_length)
        resampled_key_point_indexes = [0]
        key_point_voxel = optimized_path_voxel[key_point_indexes]
        for sub_path_length_index in range(1, len(sub_path_lengths) + 1):
            resampled_key_point_indexes.append(
                round(
                    sum(sub_path_lengths[:sub_path_length_index])
                    * (target_length - 1)
                    / path_length_total
                )
            )

        # resample path
        def resample_position_based_on_travelled_distance(
            travelled, all_points_current_travelled, all_points
        ):
            """Resample position based on travelled distance."""
            if travelled <= 0:
                return all_points[0]
            for i in range(1, len(all_points)):
                if all_points_current_travelled[i] >= travelled:
                    return all_points[i - 1] + (
                        travelled - all_points_current_travelled[i - 1]
                    ) / (
                        all_points_current_travelled[i]
                        - all_points_current_travelled[i - 1]
                    ) * (
                        all_points[i] - all_points[i - 1]
                    )
            return all_points[-1]

        all_points_current_travelled = np.linalg.norm(
            optimized_path_voxel[1:] - optimized_path_voxel[:-1], axis=-1
        ).cumsum()
        # Insert 0 at the beginning for the first point
        all_points_current_travelled = np.insert(all_points_current_travelled, 0, 0)
        resampled_path_voxel = np.zeros((target_length,3))
        for point_idx in range(target_length - 1):
            previous_keypoint_idx = (
                np.searchsorted(resampled_key_point_indexes, point_idx, side="right")
                - 1
            )
            travelled = sum(sub_path_lengths[:previous_keypoint_idx])
            current_path_length = sub_path_lengths[previous_keypoint_idx]
            current_T = (
                resampled_key_point_indexes[previous_keypoint_idx + 1]
                - resampled_key_point_indexes[previous_keypoint_idx]
            )
            current_t = point_idx - resampled_key_point_indexes[previous_keypoint_idx]

            def F_travelled(t):
                return -current_path_length * np.cos(np.pi * t / current_T) / 2

            current_travelled = travelled + F_travelled(current_t) - F_travelled(0)
            resampled_path_voxel[point_idx] = (
                resample_position_based_on_travelled_distance(
                    current_travelled,
                    all_points_current_travelled,
                    optimized_path_voxel,
                ).copy()
            )
        resampled_path_voxel[resampled_key_point_indexes] = key_point_voxel
        return resampled_path_voxel, resampled_key_point_indexes

    def _compute_loss(self, trajectory, optim_indices, loss_weights={}):
        """Compute losses accounting for key point constraints."""
        w_collision = loss_weights.get("Collision", 3.0)
        w_length = loss_weights.get("Length", 0.1)
        w_uniform = loss_weights.get("Uniform", 5.0)
        w_smooth_accel = loss_weights.get("SmoothAccel", 1.0)
        w_smooth_curvature = loss_weights.get("SmoothCurv", 0.5)
        w_jerk = loss_weights.get("Jerk", 0.1)
        w_vel_boundary = loss_weights.get("VelBoundary", 0.1)

        # Collision loss - apply only to optimizable points
        optim_points = trajectory[optim_indices]
        sdf_vals = self._query_sdf(optim_points)
        collision_loss = torch.mean(torch.clamp(self.safety_margin - sdf_vals, min=0))

        # Length loss - focus on segments connected to optim points
        seg_lengths = torch.norm(trajectory[1:] - trajectory[:-1], dim=-1)
        length_loss = torch.sum(seg_lengths) if seg_lengths is not None else 0.0

        # Uniformity loss - consider key points as anchors
        if seg_lengths is not None:
            avg_length = torch.mean(seg_lengths)
            uniformity_loss = torch.mean((seg_lengths - avg_length) ** 2)
        else:
            uniformity_loss = torch.tensor(0.0, device=self.torch_device)

        # Smoothness loss - minimal acceleration (second derivative)
        if len(trajectory) >= 3:
            # Compute second differences (approximate acceleration)
            accel = trajectory[2:] - 2 * trajectory[1:-1] + trajectory[:-2]
            smooth_accel_loss = 0.5 * torch.sum(accel**2)
        else:
            smooth_accel_loss = torch.tensor(0.0, device=self.torch_device)

        # Curvature loss - minimal path curvature
        if len(trajectory) >= 3:
            # Compute first and second differences (velocity and acceleration)
            vel = trajectory[1:] - trajectory[:-1]
            accel = trajectory[2:] - 2 * trajectory[1:-1] + trajectory[:-2]

            # Pad to match dimensions
            vel_pad = vel[:-1]  # Remove last element to match accel shape
            accel_pad = accel

            # Cross product and curvature calculation
            cross_prod = torch.norm(torch.cross(vel_pad, accel_pad, dim=-1), dim=-1)
            # Add small epsilon to avoid division by zero
            vel_mag_cubed = torch.norm(vel_pad, dim=-1) ** 3 + 1e-6
            curvature = cross_prod / vel_mag_cubed
            smooth_curvature_loss = torch.sum(curvature**2)
        else:
            smooth_curvature_loss = torch.tensor(0.0, device=self.torch_device)

        # Jerk loss - minimal jerk (third derivative)
        if len(trajectory) >= 4:
            jerk = (
                trajectory[3:]
                - 3 * trajectory[2:-1]
                + 3 * trajectory[1:-2]
                - trajectory[:-3]
            )
            smooth_jerk_loss = 0.5 * torch.sum(jerk**2)
        else:
            smooth_jerk_loss = torch.tensor(0.0, device=self.torch_device)

        # Velocity distrubution sine distribution loss
        if len(trajectory) >= 2:
            # the area of the sine wave
            path_length = torch.norm(trajectory[1:] - trajectory[:-1], dim=-1).sum()
            T = len(trajectory) - 1
            amplitude = path_length

            def F_x(x):
                return -amplitude * torch.cos(np.pi * x / T) / 2

            F_x_values = F_x(torch.arange(0, T + 1, device=self.torch_device))
            path_length_label = F_x_values[1:] - F_x_values[:-1]
            vel_dist_loss = torch.mean(
                torch.sqrt((path_length - path_length_label) ** 2)
            )
        else:
            vel_dist_loss = torch.tensor(0.0, device=self.torch_device)

        # Combined loss
        total_loss = (
            w_collision * collision_loss
            + w_length * length_loss
            + w_uniform * uniformity_loss
            + w_smooth_accel * smooth_accel_loss
            + w_smooth_curvature * smooth_curvature_loss
            + w_jerk * smooth_jerk_loss
            + w_vel_boundary * vel_dist_loss
        )

        losses = {
            "Total": total_loss,
            "Collision": collision_loss,
            "Length": length_loss,
            "Uniform": uniformity_loss,
            "SmoothAccel": smooth_accel_loss,
            "SmoothCurv": smooth_curvature_loss,
            "Jerk": smooth_jerk_loss,
            "VelBoundary": vel_dist_loss,
        }
        return total_loss, losses

    def _query_sdf(self, points):
        """Trilinear interpolation of SDF values"""
        x, y, z = points[:, 0], points[:, 1], points[:, 2]
        indices = torch.stack([x, y, z], dim=-1)
        bbox = [0, self.sdf_grid.shape[0] - 1]
        return interpolate_continuous_values(self.sdf_grid, indices, bbox)

    @staticmethod
    def occupancy_to_sdf(occupancy_grid):
        """Convert occupancy grid to signed distance field"""
        free_dist = distance_transform_edt(~occupancy_grid.to(torch.bool))
        obs_dist = distance_transform_edt(occupancy_grid.to(torch.bool))
        return free_dist - obs_dist
