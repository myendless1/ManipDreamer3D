import numpy as np

class Visualizer:
    def __init__(self):
        pass

    def save_occupancy(
        self,
        occupancy_centers,
        occupancy_colors,
        occupancy_size,
        save_path="example_trajectory.ply",
    ):
        """
        Visualize occupancy grid (as colored cubes) and trajectory in 3D space.

        Parameters:
            occupancy_centers (np.ndarray): (N, 3) array of cube center coordinates
            occupancy_colors (np.ndarray): (N, 4) array of RGBA colors (0-1 range)
            occupancy_size (float): uniform size of all cubes, or (3, 2) for varying xyz sizes
            trajectory (np.ndarray): (M, 3) array of trajectory points
            trajectory_color (tuple): RGB color for trajectory (0-1 range)
            save_path (str): path to save PLY file (optional)
            save_png (str): path to save PNG image
        """

        # Draw occupancy cubes
        vertices, face_indices, colors = self.gen_occ_vertices_and_face_indices(
            occupancy_centers, occupancy_colors, occupancy_size
        )

        # Optional: Save as PLY file (would need additional implementation)
        if save_path:
            self._save_occupancy(vertices, face_indices, colors, save_path)

    def gen_occ_vertices_and_face_indices(self, centers, colors, size):
        """Draw cubes at given centers with specified colors and size."""
        if isinstance(size, (int, float)):
            size = np.array([size, size, size])
        elif isinstance(size, (list, tuple)):
            size = np.array(size)
        elif isinstance(size, np.ndarray) and size.ndim == 1:
            size = size.reshape(3)
        vertices_template = np.array(
            [
                [-1, -1, -1],
                [1, -1, -1],
                [1, 1, -1],
                [-1, 1, -1],
                [-1, -1, 1],
                [1, -1, 1],
                [1, 1, 1],
                [-1, 1, 1],
            ]
        ) * (size.reshape(1, 3) / 2)
        vertices = vertices_template[None] + centers[:, None, :]  # [N, 8, 3]
        colors = np.repeat(colors[:, None, :3], 8, axis=1)  # [N, 8, 3] for RGB
        face_indice_template = np.array(
            [
                [0, 1, 2, 3],  # bottom
                [4, 5, 6, 7],  # top
                [0, 1, 5, 4],  # front
                [2, 3, 7, 6],  # back
                [1, 2, 6, 5],  # right
                [0, 3, 7, 4],  # left
            ]
        ).reshape(
            1, -1
        )  # [1, 6*4] for 6 faces, each with 4 vertices
        vertice_base = np.arange(0, centers.shape[0] * 8, 8).reshape(-1, 1)  # [N, 1]
        face_indices = vertice_base + face_indice_template  # [N, 24]
        face_indices = face_indices.reshape(-1, 4)  # [N*6, 4]
        return vertices, face_indices, colors

    def _save_occupancy(self, vertices, face_indices, colors, path):
        """Export occupancy grid and trajectory to PLY format using Open3D.

        Parameters:
            vertices (np.ndarray): Array of shape [N, 8, 3] containing vertices for N cubes
            colors (np.ndarray): Array of shape [N, 1, 3] or [N, 1, 4] containing colors
            trajectory (np.ndarray): Array of shape [M, 3] containing trajectory points
            path (str): Output file path
        """
        try:
            import open3d as o3d
        except ImportError:
            raise ImportError(
                "Open3D package is required for PLY export. Install with: pip install open3d"
            )

        # Reshape vertices and colors for all cubes
        vertices = vertices.reshape(-1, 3)  # Flatten to [N*8, 3]
        vertice_colors = colors.reshape(-1, 3)  # Flatten to [N*8, 3]
        face_indices = face_indices.reshape(-1, 4)  # Flatten to [N*6, 4]

        # Create mesh for cubes
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(vertices)

        # Convert quads to triangles (two triangles per quad face)
        triangles = []
        quad_template = np.array(
            [
                [0, 1, 2],
                [0, 2, 3],
            ]
        )
        triangles = face_indices[:, quad_template].reshape(-1, 3)
        mesh.triangles = o3d.utility.Vector3iVector(triangles)

        # Set vertex colors
        mesh.vertex_colors = o3d.utility.Vector3dVector(vertice_colors)

        o3d.io.write_triangle_mesh(path, mesh)
        print(f"Successfully saved PLY file to {path}")

    def save_trajectory(self, trajectory, color, path="trajectory.ply"):
        """Save trajectory points to a PLY file."""
        try:
            import open3d as o3d
        except ImportError:
            raise ImportError(
                "Open3D package is required for PLY export. Install with: pip install open3d"
            )

        # Create point cloud for trajectory
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(trajectory)
        pcd.paint_uniform_color(color)

        o3d.io.write_point_cloud(path, pcd)
        print(f"Successfully saved trajectory PLY file to {path}")

    def save_point_cloud(self, points, colors, save_path="point_cloud.ply"):
        """Save point cloud data to a PLY file."""
        try:
            import open3d as o3d
        except ImportError:
            raise ImportError(
                "Open3D package is required for PLY export. Install with: pip install open3d"
            )

        # Create point cloud
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors)

        o3d.io.write_point_cloud(save_path, pcd)
        print(f"Successfully saved point cloud PLY file to {save_path}")
