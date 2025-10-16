import cv2
import numpy as np
import time
import heapq

import torch
from utils.pose_utils import points2uv


class TrajectoryGenerator:
    def __init__(self, config):
        self.voxel_size = config["occupancy_path_planning"]['voxel_size']

    def astar_trajectory(self, start, goal, grid_occupancy):
        """A* algorithm to find path from start to goal avoiding occupied cells"""
        print(
            f"Finding trajectory from {start} to {goal} with voxel size {self.voxel_size}"
        )
        start_time = time.time()

        class Node:
            def __init__(self, position, parent=None):
                self.position = position
                self.parent = parent
                self.g = 0  # Cost from start
                self.h = 0  # Heuristic to goal
                self.f = 0  # Total cost

            def __eq__(self, other):
                return np.all(self.position == other.position)

            def __lt__(self, other):
                # Compare nodes based on total cost (f value)
                return self.f < other.f

        def heuristic(a, b):
            return np.linalg.norm(a - b)

        def get_neighbors(node, goal_node):
            neighbors = []
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    for dz in [-1, 0, 1]:
                        if dx == 0 and dy == 0 and dz == 0:
                            continue
                        pos = node.position + np.array([dx, dy, dz])
                        if self._is_valid(pos) and not grid_occupancy[tuple(pos)]:
                            neighbors.append(Node(pos, node))
                        elif np.all(pos == goal_node.position):
                            neighbors.append(Node(pos, node))
            return neighbors

        open_set = []
        heapq.heappush(open_set, (0, Node(np.array(start))))
        closed_set = set()
        goal_node = Node(np.array(goal))

        while open_set:
            # if time.time() - find_time > 10:
            #     print("A* search timed out after 10 seconds")
            #     return np.array([])
            _, current = heapq.heappop(open_set)

            if np.all(current.position == goal_node.position):
                path = []
                while current:
                    path.append(current.position)
                    current = current.parent
                print(f"Trajectory found in {time.time() - start_time:.2f} seconds")
                return np.array(path[::-1])

            closed_set.add(tuple(current.position))

            for neighbor in get_neighbors(current, goal_node):
                if tuple(neighbor.position) in closed_set:
                    continue
                
                dxdydz = np.array(neighbor.position - current.position)
                distance = np.linalg.norm(dxdydz)
                neighbor.g = current.g + distance.item()
                neighbor.h = heuristic(neighbor.position, goal_node.position)
                neighbor.f = neighbor.g + neighbor.h

                existing = next((n for _, n in open_set if n == neighbor), None)
                if existing and neighbor.g >= existing.g:
                    continue

                if existing:
                    open_set = [(f, n) for f, n in open_set if n != existing]
                    heapq.heapify(open_set)
                heapq.heappush(open_set, (neighbor.f, neighbor))

        print("No valid trajectory found")
        print(f"Time taken: {time.time() - start_time:.2f} seconds")
        return np.array([])

    def _is_valid(self, position):
        return (
            0 <= position[0] < self.voxel_size
            and 0 <= position[1] < self.voxel_size
            and 0 <= position[2] < self.voxel_size
        )

    def plan_path(
        self,
        scene_info_3d,
        gripper_finger_centers2d,
        object_point2d,
        destination_point2d,
        image_np=None,
        gripper_idle_position3d=[1, 0.1, 0],
        back_to_idle=False,
        gripper_mask=None,
    ):
        """
        Plan a path from gripper to destination while avoiding obstacles.

        Args:
            scene_info_3d: Dictionary containing 3D scene information including occupancy grid
            object_mask: Binary mask of object (H,W) where True indicates object pixels
            gripper_mask: Binary mask of gripper (H,W) where True indicates gripper pixels
            gripper_finger_centers2d: Array of finger center coordinates (N,2)
            destination_point: Target destination in image coordinates [x,y]
            object_point: Object point in image coordinates [x,y]

        Returns:
            Dictionary containing:
            - raw_path: Original A* path as list of 3D coordinates
            - optimized_path: Optimized path as list of 3D coordinates
            - path_2d: 2D projection of path in image coordinates
        """
        # Convert the 2D position to point cloud image size
        original_size = image_np.shape[:2] if image_np is not None else (480, 640)
        pcd_size = (
            scene_info_3d["points_image_height"],
            scene_info_3d["points_image_width"],
        )

        def convert_to_pcd_coords(point_2d):
            """Convert 2D image coordinates to point cloud coordinates"""
            x = int(point_2d[0] * pcd_size[1] / original_size[1])
            y = int(point_2d[1] * pcd_size[0] / original_size[0])
            return np.array([x, y])

        object_point2d = convert_to_pcd_coords(object_point2d)
        destination_point2d = convert_to_pcd_coords(destination_point2d)
        if gripper_finger_centers2d is not None:
            gripper_finger_centers2d = np.array(
                [convert_to_pcd_coords(pt) for pt in gripper_finger_centers2d]
            )
        image_np = (
            cv2.resize(image_np, pcd_size[::-1]) if image_np is not None else None
        )

        # 1. Convert 2D points to 3D coordinates using depth information
        point_coords = scene_info_3d["point_coords"].cpu().numpy()
        point_rgbs = scene_info_3d["point_rgbs"].cpu().numpy()
        if point_coords is None:
            raise ValueError("Point coordinates not found in scene_info_3d")

        intrinsic = scene_info_3d["intrinsic"]
        extrinsic = scene_info_3d["extrinsic"]

        point_coords_2d = points2uv(point_coords, extrinsic, intrinsic)

        def find_nearest_point_in_3d(point_2d, point_coords, point_coords_2d=None):
            """Convert 2D image point to 3D world coordinates"""

            if point_coords_2d is None:
                point_coords_2d = points2uv(point_coords, extrinsic, intrinsic)
            distances = np.linalg.norm(point_coords_2d - point_2d, axis=1)
            nearest_index = np.argmin(distances)
            return point_coords[nearest_index], distances[nearest_index]

        # Get 3D positions of key points
        if gripper_finger_centers2d is not None:
            gripper_center_3d = np.stack(
                [
                    find_nearest_point_in_3d(
                        gripper_finger_center2d, point_coords, point_coords_2d
                    )[0]
                    for gripper_finger_center2d in gripper_finger_centers2d
                ]
            ).mean(axis=0)
        elif gripper_mask is not None and gripper_mask.sum() > 0:
            point_coords_2d_int = (
                point_coords_2d.round()
                .astype(int)
                .clip(np.array([0, 0]), np.array([pcd_size[1] - 1, pcd_size[0] - 1]))
            )
            gripper_mask = cv2.resize(
                gripper_mask.astype(np.uint8),
                pcd_size[::-1],
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
            point_in_gripper_mask = gripper_mask[
                point_coords_2d_int[:, 1], point_coords_2d_int[:, 0]
            ]
            if point_in_gripper_mask.sum() > 0:
                gripper_center_3d = point_coords[point_in_gripper_mask].mean(axis=0)
            else:
                gripper_center_3d = gripper_idle_position3d
        else:
            gripper_center_3d = gripper_idle_position3d

        destination_3d, _ = find_nearest_point_in_3d(
            destination_point2d, point_coords, point_coords_2d
        )
        object_3d, _ = find_nearest_point_in_3d(
            object_point2d, point_coords, point_coords_2d
        )

        # 2. Convert 3D points to voxel grid coordinates
        def world_to_voxel(world_point, clip=True):
            """Convert world coordinates to voxel indices"""
            normalized_point = (
                world_point
                - np.array([dim_min_max[0] for dim_min_max in scene_info_3d["bbox"]])
            ) / (
                np.array(
                    [
                        dim_min_max[1] - dim_min_max[0]
                        for dim_min_max in scene_info_3d["bbox"]
                    ]
                )
            )
            voxel_coord = (normalized_point * scene_info_3d["voxel_size"]).astype(int)
            return (
                np.clip(voxel_coord, 0, scene_info_3d["voxel_size"] - 1)
                if clip
                else voxel_coord
            )

        def voxel_to_world(voxel_coord):
            """Convert voxel indices back to world coordinates"""
            normalized = voxel_coord / scene_info_3d["voxel_size"]
            world_point = np.array(
                [
                    bbox[0] + (bbox[1] - bbox[0]) * normalized[i]
                    for i, bbox in enumerate(scene_info_3d["bbox"])
                ]
            )
            return world_point

        gripper_idle_position3d = gripper_center_3d
        start_voxel = world_to_voxel(gripper_center_3d)
        object_voxel = world_to_voxel(object_3d)
        goal_voxel = world_to_voxel(destination_3d)
        idle_voxel = world_to_voxel(gripper_idle_position3d)

        # Get camera position in world coordinates
        # VGGT treats the camera as the origin
        camera_pos = np.array([0, 0, 0])
        camera_pos_voxel = world_to_voxel(camera_pos, clip=False)

        # Function to find first occupied voxel along ray
        def find_first_occupied_on_ray(start_vox, end_vox, occupancy_grid):
            """Find first occupied voxel along ray from start to end"""

            def inside_voxel_space(voxel):
                return (
                    0 <= voxel[0] < occupancy_grid.shape[0]
                    and 0 <= voxel[1] < occupancy_grid.shape[1]
                    and 0 <= voxel[2] < occupancy_grid.shape[2]
                )

            # Bresenham's line algorithm in 3D
            x0, y0, z0 = start_vox
            x1, y1, z1 = end_vox

            dx = abs(x1 - x0)
            dy = abs(y1 - y0)
            dz = abs(z1 - z0)

            xs = 1 if x1 > x0 else -1
            ys = 1 if y1 > y0 else -1
            zs = 1 if z1 > z0 else -1

            # Driving axis is X
            if dx >= dy and dx >= dz:
                err_1 = 2 * dy - dx
                err_2 = 2 * dz - dx
                while x0 != x1:
                    if occupancy_grid[x0, y0, z0] and inside_voxel_space((x0, y0, z0)):
                        return (x0, y0, z0)
                    if err_1 > 0:
                        y0 += ys
                        err_1 -= 2 * dx
                    if err_2 > 0:
                        z0 += zs
                        err_2 -= 2 * dx
                    err_1 += 2 * dy
                    err_2 += 2 * dz
                    x0 += xs
            # Driving axis is Y
            elif dy >= dx and dy >= dz:
                err_1 = 2 * dx - dy
                err_2 = 2 * dz - dy
                while y0 != y1:
                    if occupancy_grid[x0, y0, z0] and inside_voxel_space((x0, y0, z0)):
                        return (x0, y0, z0)
                    if err_1 > 0:
                        x0 += xs
                        err_1 -= 2 * dy
                    if err_2 > 0:
                        z0 += zs
                        err_2 -= 2 * dy
                    err_1 += 2 * dx
                    err_2 += 2 * dz
                    y0 += ys
            # Driving axis is Z
            else:
                err_1 = 2 * dy - dz
                err_2 = 2 * dx - dz
                while z0 != z1:
                    if occupancy_grid[x0, y0, z0] and inside_voxel_space((x0, y0, z0)):
                        return (x0, y0, z0)
                    if err_1 > 0:
                        y0 += ys
                        err_1 -= 2 * dz
                    if err_2 > 0:
                        x0 += xs
                        err_2 -= 2 * dz
                    err_1 += 2 * dy
                    err_2 += 2 * dx
                    z0 += zs

            return end_vox  # Return end if no occupied voxel found

        # 3. A* pathfinding on occupancy grid
        occupancy_grid = scene_info_3d["grid_occupancy"].numpy() > 0

        # start_voxel could be in the air thus no need to find first occupied
        # voxel on ray
        object_voxel = find_first_occupied_on_ray(
            camera_pos_voxel, object_voxel, occupancy_grid
        )
        goal_voxel = find_first_occupied_on_ray(
            camera_pos_voxel, goal_voxel, occupancy_grid
        )
        # object_index_mask = ((grid_centers - scene_info_3d['grid_centers'][tuple(object_voxel)][None])**2).sum(axis=-1)<=0

        approaching_path = self.astar_trajectory(
            start_voxel, object_voxel, occupancy_grid
        )
        interaction_path = self.astar_trajectory(
            object_voxel, goal_voxel, occupancy_grid
        )
        if len(approaching_path) == 0:
            print("No valid path found from gripper to object")
            return None
        if len(interaction_path) == 0:
            print("No valid path found from object to destination")
            return None
        if back_to_idle:
            back_to_idle_path = self.astar_trajectory(
                goal_voxel, idle_voxel, occupancy_grid
            )
            if len(back_to_idle_path) == 0:
                print("No valid path found from destination back to idle position")
                return None

        # the key points has special meaning, they can not be moved during optimization,
        # including the start point, the object point, and the end point
        key_point_indexes = [0, len(approaching_path) - 1]

        raw_path_voxel = np.concatenate(
            [approaching_path, interaction_path[1:]], axis=0
        )
        key_point_indexes += [len(raw_path_voxel) - 1]

        if back_to_idle:
            raw_path_voxel = np.concatenate(
                [raw_path_voxel, back_to_idle_path[1:]], axis=0
            )
            key_point_indexes += [len(raw_path_voxel) - 1]

        if raw_path_voxel is None:
            raise RuntimeError("No valid path found from gripper to destination")

        # 5. Convert voxel path back to 3D world coordinates
        raw_path_3d = np.array([voxel_to_world(np.array(p)) for p in raw_path_voxel])

        return {
            "raw_path": raw_path_3d,
            "raw_path_voxel": raw_path_voxel,
            "key_point_indexes": key_point_indexes,
            "start_point": gripper_center_3d,
            "goal_point": destination_3d,
            "object_point": object_3d,
        }
