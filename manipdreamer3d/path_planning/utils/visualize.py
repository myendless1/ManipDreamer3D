import numpy as np
import cv2
from PIL import Image, ImageDraw
import open3d as o3d
import imageio

from utils.pose_utils import points2uv


class Visualizer:
    @staticmethod
    def plot_points_on_image(points, colors, image, extrinsic, intrinsic, point_size=2):
        """Project 3D points onto 2D image"""
        if isinstance(image, Image.Image):
            image_np = np.array(image)
        else:
            image_np = image.copy()

        uv = points2uv(points, extrinsic, intrinsic)
        uv = uv.astype(np.int32)

        for (u, v), color in zip(uv, colors):
            u = np.clip(u, 0, image_np.shape[1] - 1)
            v = np.clip(v, 0, image_np.shape[0] - 1)
            cv2.circle(image_np, (u, v), point_size, color.tolist(), -1)

        return Image.fromarray(image_np)

    @staticmethod
    def create_trajectory_animation(
        trajectory, colors, image, extrinsic, intrinsic, output_path
    ):
        """Create animation of trajectory points moving on image"""
        frames = []
        for point, color in zip(trajectory, colors):
            frame = Visualizer.plot_points_on_image(
                point[None], color[None], image, extrinsic, intrinsic
            )
            frames.append(np.array(frame))

        imageio.mimsave(output_path, frames, fps=10)

    @staticmethod
    def save_point_cloud(points, colors, path):
        """Save point cloud to PLY file"""
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors)
        o3d.io.write_point_cloud(path, pcd)
