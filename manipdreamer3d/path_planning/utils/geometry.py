import numpy as np
import torch
from sklearn.cluster import DBSCAN
from sklearn.metrics import pairwise_distances
from sklearn.cluster import KMeans


def unproject_depth_map_to_point_map(depth_map, extrinsic, intrinsic):
    """Convert depth map to 3D point cloud"""
    height, width = depth_map.shape[-2:]

    # Create pixel coordinates
    u = torch.arange(width, device=depth_map.device)
    v = torch.arange(height, device=depth_map.device)
    u, v = torch.meshgrid(u, v, indexing="xy")

    # Convert to normalized device coordinates
    x = (u - intrinsic[0, 2]) / intrinsic[0, 0]
    y = (v - intrinsic[1, 2]) / intrinsic[1, 1]
    z = torch.ones_like(x)

    # Homogeneous coordinates
    points_cam = torch.stack([x, y, z], dim=-1) * depth_map.unsqueeze(-1)
    points_cam = torch.cat([points_cam, torch.ones_like(points_cam[..., :1])], dim=-1)

    # Transform to world coordinates
    points_world = torch.einsum("ij,hwj->hwi", extrinsic.inverse(), points_cam)
    return points_world[..., :3]



def ray_plane_intersection(ray_origin, ray_dir, plane_normal, plane_point):
    """Find intersection between ray and plane"""
    denom = np.dot(plane_normal, ray_dir)
    if abs(denom) < 1e-6:
        return None  # Parallel

    t = np.dot(plane_normal, plane_point - ray_origin) / denom
    if t < 0:
        return None  # Behind ray

    return ray_origin + t * ray_dir


def interpolate_continuous_values(sdf_grid, indices, bbox):
    """Perform trilinear interpolation on SDF values."""
    x, y, z = indices[:, 0], indices[:, 1], indices[:, 2]
    is_tensor = isinstance(sdf_grid, torch.Tensor)
    clamp_fn = torch.clamp if is_tensor else np.clip

    # Get surrounding voxel coordinates
    if is_tensor:
        x0, y0, z0 = torch.floor(x).long(), torch.floor(y).long(), torch.floor(z).long()
        x1, y1, z1 = x0 + 1, y0 + 1, z0 + 1
    else:
        x0, y0, z0 = (
            np.floor(x).astype(int),
            np.floor(y).astype(int),
            np.floor(z).astype(int),
        )
        x1, y1, z1 = x0 + 1, y0 + 1, z0 + 1

    # Clamp to grid boundaries
    if (isinstance(bbox, list) or isinstance(bbox, tuple)) and len(bbox) == 2:
        x0, y0, z0, x1, y1, z1 = map(
            lambda t: clamp_fn(t, bbox[0], bbox[1]), (x0, y0, z0, x1, y1, z1)
        )
    else:
        x0, x1 = map(lambda t: clamp_fn(t, bbox[0][0], bbox[0][1]), (x0, x1))
        y0, y1 = map(lambda t: clamp_fn(t, bbox[1][0], bbox[1][1]), (y0, y1))
        z0, z1 = map(lambda t: clamp_fn(t, bbox[2][0], bbox[2][1]), (z0, z1))

    # Get values at 8 corners
    c000 = sdf_grid[x0, y0, z0]
    c100 = sdf_grid[x1, y0, z0]
    c010 = sdf_grid[x0, y1, z0]
    c110 = sdf_grid[x1, y1, z0]
    c001 = sdf_grid[x0, y0, z1]
    c101 = sdf_grid[x1, y0, z1]
    c011 = sdf_grid[x0, y1, z1]
    c111 = sdf_grid[x1, y1, z1]

    # Calculate interpolation weights
    wx = x - x0
    wy = y - y0
    wz = z - z0
    while wx.ndim < c000.ndim:
        wx = wx[..., None]
        wy = wy[..., None]
        wz = wz[..., None]

    # Interpolate along x
    c00 = c000 * (1 - wx) + c100 * wx
    c01 = c001 * (1 - wx) + c101 * wx
    c10 = c010 * (1 - wx) + c110 * wx
    c11 = c011 * (1 - wx) + c111 * wx

    # Interpolate along y
    c0 = c00 * (1 - wy) + c10 * wy
    c1 = c01 * (1 - wy) + c11 * wy

    # Interpolate along z
    c = c0 * (1 - wz) + c1 * wz

    return c.squeeze()


def centers_dbscan(points, n_clusters=2):
    """
    Robust center estimation based on DBSCAN (supports multiple clusters).
    Keeps only the top-n_clusters clusters with the most points.

    Parameters
    ----------
    points : ndarray, shape (n_samples, n_features)
        Input point set.
    method : str, "mean" or "median"
        How to compute the cluster center.
    n_clusters : int
        Number of clusters to keep (top-n by size).

    Returns
    -------
    centers : ndarray, shape (n_clusters_kept, n_features)
        Centers of the largest clusters.
    clusters : list of ndarray
        Points belonging to the selected clusters.
    """
    # adaptive min_samples (k)
    k = min(len(points) // (n_clusters * 2), 3)
    k = max(k, 2)  # at least 2

    # estimate eps based on mean pairwise distance
    dists = pairwise_distances(points)
    mean_dist = np.mean(dists)
    eps = 0.2 * mean_dist

    db = DBSCAN(eps=eps, min_samples=k).fit(points)
    labels = db.labels_

    # collect clusters (ignore noise)
    clusters_dict = {}
    for label in set(labels):
        if label == -1:
            continue
        cluster_points = points[labels == label]
        clusters_dict[label] = cluster_points

    if not clusters_dict:
        # all noise → fallback to global mean
        return np.array([points.mean(axis=0)]), [points]

    # sort clusters by size and keep top-n_clusters
    sorted_clusters = sorted(clusters_dict.values(), key=len, reverse=True)
    selected_clusters = sorted_clusters[:n_clusters]

    centers, clusters = [], []
    for cluster_points in selected_clusters:
        center = np.median(cluster_points, axis=0)
        centers.append(center)
        clusters.append(cluster_points)

    return np.array(centers), clusters


def centers_kmeans(points, n_clusters=2, method="median", random_state=42):
    """
    Robust center estimation based on KMeans (supports multiple clusters).
    Keeps only the top-n_clusters clusters with the most points.

    Parameters
    ----------
    points : ndarray, shape (n_samples, n_features)
        Input point set.
    method : str, "mean" or "median"
        How to compute the cluster center.
    n_clusters : int
        Number of clusters to keep (top-n by size).
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    centers : ndarray, shape (n_clusters_kept, n_features)
        Centers of the largest clusters.
    clusters : list of ndarray
        Points belonging to the selected clusters.
    """
    if len(points) < n_clusters:
        # Not enough points to form requested clusters → fallback
        return np.array([points.mean(axis=0)]), [points]

    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init="auto").fit(points)
    labels = kmeans.labels_

    # collect clusters
    clusters_dict = {}
    for label in set(labels):
        cluster_points = points[labels == label]
        clusters_dict[label] = cluster_points

    # sort clusters by size
    sorted_clusters = sorted(clusters_dict.values(), key=len, reverse=True)
    selected_clusters = sorted_clusters[:n_clusters]

    centers, clusters = [], []
    for cluster_points in selected_clusters:
        if method == "mean":
            center = cluster_points.mean(axis=0)
        else:  # "median" (default)
            center = np.median(cluster_points, axis=0)
        centers.append(center)
        clusters.append(cluster_points)

    return np.array(centers), clusters