import numpy as np
import torch


def points2uv(points, extrinsic, intrinsic):
    """
    Project 3D points onto a 2D image using the provided extrinsic and intrinsic matrices.

    Args:
        points (np.ndarray): Array of shape (N, 3) containing 3D points.
        extrinsic (np.ndarray): Extrinsic matrix of shape (4, 4).
        intrinsic (np.ndarray): Intrinsic matrix of shape (3, 3).

    Returns:
        np.ndarray: 2D coordinates of the projected points.
    """
    extrinsic, intrinsic, points = (
        np.array(extrinsic),
        np.array(intrinsic),
        np.array(points),
    )
    # convert extrinsic to 4x4 if it's 3x4
    if extrinsic.shape == (3, 4):
        extrinsic = np.vstack((extrinsic, [0, 0, 0, 1]))

    # Convert points to homogeneous coordinates
    ones = np.ones((points.shape[0], 1))
    points_homogeneous = np.hstack((points, ones))  # Shape (N, 4)

    # Apply extrinsic transformation
    transformed_points = extrinsic @ points_homogeneous.T  # Shape (4, N)

    # Apply intrinsic transformation
    projected_points = intrinsic @ transformed_points[:3, :]  # Shape (3, N)

    # Convert to pixel coordinates
    pixel_coords = projected_points[:2, :] / projected_points[2, :]  # Shape (2, N)

    pixel_coords = pixel_coords.T  # Shape (N, 2)

    return pixel_coords


def pose_encoding_to_extri_intri(pose_enc, image_size):
    """
    Convert pose encoding to extrinsic and intrinsic matrices
    Args:
        pose_enc: [B, 6] tensor containing [rx, ry, rz, tx, ty, tz]
        image_size: (H, W) tuple of image dimensions
    Returns:
        extrinsic: [B, 4, 4] tensor of extrinsic matrices
        intrinsic: [B, 3, 3] tensor of intrinsic matrices
    """
    batch_size = pose_enc.shape[0]
    device = pose_enc.device

    # Convert rotation angles to rotation matrices
    rx, ry, rz = pose_enc[:, 0], pose_enc[:, 1], pose_enc[:, 2]

    # Rotation around X axis
    cos_rx, sin_rx = torch.cos(rx), torch.sin(rx)
    Rx = torch.eye(3, device=device).repeat(batch_size, 1, 1)
    Rx[:, 1, 1] = cos_rx
    Rx[:, 1, 2] = -sin_rx
    Rx[:, 2, 1] = sin_rx
    Rx[:, 2, 2] = cos_rx

    # Rotation around Y axis
    cos_ry, sin_ry = torch.cos(ry), torch.sin(ry)
    Ry = torch.eye(3, device=device).repeat(batch_size, 1, 1)
    Ry[:, 0, 0] = cos_ry
    Ry[:, 0, 2] = sin_ry
    Ry[:, 2, 0] = -sin_ry
    Ry[:, 2, 2] = cos_ry

    # Rotation around Z axis
    cos_rz, sin_rz = torch.cos(rz), torch.sin(rz)
    Rz = torch.eye(3, device=device).repeat(batch_size, 1, 1)
    Rz[:, 0, 0] = cos_rz
    Rz[:, 0, 1] = -sin_rz
    Rz[:, 1, 0] = sin_rz
    Rz[:, 1, 1] = cos_rz

    # Combined rotation
    R = torch.bmm(torch.bmm(Rz, Ry), Rx)

    # Translation
    t = pose_enc[:, 3:].unsqueeze(-1)

    # Build extrinsic matrix [R|t]
    extrinsic = torch.eye(4, device=device).repeat(batch_size, 1, 1)
    extrinsic[:, :3, :3] = R
    extrinsic[:, :3, 3] = t.squeeze(-1)

    # Build intrinsic matrix (assuming simple pinhole camera)
    H, W = image_size
    f = max(H, W) * 1.2  # Focal length heuristic
    intrinsic = torch.eye(3, device=device).repeat(batch_size, 1, 1)
    intrinsic[:, 0, 0] = f
    intrinsic[:, 1, 1] = f
    intrinsic[:, 0, 2] = W / 2
    intrinsic[:, 1, 2] = H / 2

    return extrinsic, intrinsic


def transform_points(points, transform):
    """
    Transform 3D points using a 4x4 transformation matrix
    Args:
        points: [N, 3] tensor of 3D points
        transform: [4, 4] transformation matrix
    Returns:
        [N, 3] transformed points
    """
    ones = torch.ones(points.shape[0], 1, device=points.device)
    points_hom = torch.cat([points, ones], dim=1)
    points_trans = torch.mm(transform, points_hom.T).T
    return points_trans[:, :3]


def look_at(eye, target, up):
    """
    Create a view matrix (extrinsic) that looks from eye to target
    Args:
        eye: [3,] camera position
        target: [3,] point to look at
        up: [3,] up vector
    Returns:
        [4, 4] view matrix
    """
    eye = np.array(eye)
    target = np.array(target)
    up = np.array(up)

    forward = target - eye
    forward = forward / np.linalg.norm(forward)

    right = np.cross(forward, up)
    right = right / np.linalg.norm(right)

    new_up = np.cross(right, forward)

    view = np.eye(4)
    view[:3, 0] = right
    view[:3, 1] = new_up
    view[:3, 2] = -forward
    view[:3, 3] = eye

    return np.linalg.inv(view)


def intrinsic_from_fov(fov_degrees, image_size):
    """
    Create intrinsic matrix from field of view
    Args:
        fov_degrees: horizontal field of view in degrees
        image_size: (H, W) tuple of image dimensions
    Returns:
        [3, 3] intrinsic matrix
    """
    H, W = image_size
    f = W / (2 * np.tan(np.radians(fov_degrees) / 2))

    intrinsic = np.eye(3)
    intrinsic[0, 0] = f
    intrinsic[1, 1] = f
    intrinsic[0, 2] = W / 2
    intrinsic[1, 2] = H / 2

    return intrinsic


def decompose_extrinsic(extrinsic):
    """
    Decompose extrinsic matrix into rotation and translation
    Args:
        extrinsic: [4, 4] extrinsic matrix
    Returns:
        R: [3, 3] rotation matrix
        t: [3,] translation vector
    """
    R = extrinsic[:3, :3]
    t = extrinsic[:3, 3]
    return R, t


def quaternion_to_rotation_matrix(q):
    """
    Convert quaternion [w, x, y, z] to rotation matrix
    """
    w, x, y, z = q
    R = np.array(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
            [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
            [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
        ]
    )
    return R


def rotation_matrix_to_quaternion(R):
    """
    Convert rotation matrix to quaternion [w, x, y, z]
    """
    q = np.empty(4)
    trace = np.trace(R)

    if trace > 0:
        S = np.sqrt(trace + 1.0) * 2
        q[0] = 0.25 * S
        q[1] = (R[2, 1] - R[1, 2]) / S
        q[2] = (R[0, 2] - R[2, 0]) / S
        q[3] = (R[1, 0] - R[0, 1]) / S
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q[0] = (R[2, 1] - R[1, 2]) / S
        q[1] = 0.25 * S
        q[2] = (R[0, 1] + R[1, 0]) / S
        q[3] = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q[0] = (R[0, 2] - R[2, 0]) / S
        q[1] = (R[0, 1] + R[1, 0]) / S
        q[2] = 0.25 * S
        q[3] = (R[1, 2] + R[2, 1]) / S
    else:
        S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q[0] = (R[1, 0] - R[0, 1]) / S
        q[1] = (R[0, 2] + R[2, 0]) / S
        q[2] = (R[1, 2] + R[2, 1]) / S
        q[3] = 0.25 * S

    return q / np.linalg.norm(q)


def perspective_projection(points, intrinsic, extrinsic):
    """
    Project 3D points to 2D using perspective projection
    Args:
        points: [N, 3] 3D points
        intrinsic: [3, 3] intrinsic matrix
        extrinsic: [4, 4] extrinsic matrix
    Returns:
        [N, 2] 2D projected points
    """
    # Transform to camera coordinates
    points_hom = np.hstack([points, np.ones((len(points), 1))])
    points_cam = np.dot(extrinsic, points_hom.T).T[:, :3]

    # Project to image plane
    points_img = np.dot(intrinsic, points_cam.T).T
    points_img = points_img[:, :2] / points_img[:, 2:]

    return points_img
