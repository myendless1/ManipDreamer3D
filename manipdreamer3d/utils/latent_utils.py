import cv2
import torch
import numpy as np

import torch.nn.functional as F


def resize_mask(mask, target_size):
    while len(mask.shape) < 4:
        mask = mask.unsqueeze(0)
    mask = F.interpolate(
        mask.float(), size=target_size, mode="bilinear", align_corners=False
    )
    mask = mask.squeeze()
    return mask


def totensor(nparray, device="cuda", dtype=torch.float32):
    return torch.from_numpy(nparray).to(device).to(dtype)


def to_device(item, device):
    if torch.is_tensor(item):
        return item.to(device)
    elif isinstance(item, list):
        return [to_device(i, device) for i in item]
    elif isinstance(item, dict):
        return {k: to_device(v, device) for k, v in item.items()}
    else:
        return item


def construct_latent_video(
    first_frame_latent,
    frame0_obj_mask,
    frame0_gripper_mask,
    object_masks,
    gripper_masks,
    gripper_opens,
    config=None,
):
    _mean, _std = first_frame_latent.mean(dim=(1, 2)), first_frame_latent.std(
        dim=(1, 2)
    )

    # Load paths from config
    if config:
        latent_config = config["latent_processing"]
        gripper_latent_path = latent_config["gripper_latent_path"]
    else:
        gripper_latent_path = "manipdreamer3d/robot/gripper_latent.npy"

    gripper_open_latent = totensor(
        np.load(gripper_latent_path), dtype=first_frame_latent.dtype
    )

    num_frames = gripper_opens.shape[0]
    latent_size = first_frame_latent.shape[-2:]

    frame0_object_latent_mask = resize_mask(frame0_obj_mask, latent_size)
    object_latent = first_frame_latent[:, frame0_object_latent_mask > 0.5].mean(dim=1)

    # mask out robot in latent
    frame0_gripper_latent_mask = resize_mask(frame0_gripper_mask, latent_size)
    first_frame_latent = (
        (torch.randn_like(first_frame_latent).to(first_frame_latent.device)
        * _std.unsqueeze(-1).unsqueeze(-1)
        + _mean.unsqueeze(-1).unsqueeze(-1))
        * frame0_gripper_latent_mask.unsqueeze(0).float()
        + first_frame_latent * (1 - frame0_gripper_latent_mask.unsqueeze(0).float())
    )

    latents = []
    for i in range(num_frames):
        if i == 0:
            latents.append(first_frame_latent.clone())
            continue
        gripper_open = gripper_opens[i]
        object_mask = resize_mask(object_masks[i], latent_size)
        gripper_mask = resize_mask(gripper_masks[i], latent_size)

        gripper_latent = (
            gripper_open_latent + 0.5 if gripper_open else gripper_open_latent - 0.5
        )
        frame_latent = first_frame_latent.clone()

        # mask out object in latent
        random_object_feature = torch.randn_like(frame_latent).to(
            frame_latent.device
        ) * _std.unsqueeze(-1).unsqueeze(-1) + _mean.unsqueeze(-1).unsqueeze(-1)
        frame_latent = (
            frame_latent * (1 - frame0_object_latent_mask.unsqueeze(0).float())
            + random_object_feature * frame0_object_latent_mask.unsqueeze(0).float()
        )
        # add new object latent
        frame_latent = (
              (frame_latent * (1 - object_mask.unsqueeze(0).float()))
            + (object_latent.unsqueeze(-1).unsqueeze(-1) * object_mask.unsqueeze(0).float())
        )
        # add new robot latent
        frame_latent = (
              (frame_latent * (1 - gripper_mask.unsqueeze(0).float()))
            + (gripper_latent.unsqueeze(-1).unsqueeze(-1) * gripper_mask.unsqueeze(0).float())
        )

        latents.append(frame_latent)

    latents = torch.stack(latents)
    return latents


def construct_pixel_level_latent_feature_video2d(
    first_frame_latent,  # 第一帧的潜在表示 [C, H, W]
    object_masks,  # 物体mask序列 [T, H, W]
    gripper_masks,  # 机械臂mask序列 [T, H, W]
    pixel_H,
    pixel_W,  # 像素空间的高度和宽度
):
    """
    基于第一帧的mask提取物体和机械臂的潜在表征，并填充到后续帧，输出与像素图像大小一致的潜在表示

    参数:
        first_frame_latent: 第一帧的潜在表示 [C, H, W]
        object_masks: 物体mask序列 [T, H, W] (bool或0/1)
        gripper_masks: 机械臂mask序列 [T, H, W] (bool或0/1)
        pixel_H, pixel_W: 像素空间的高度和宽度

    返回:
        latents: 处理后的潜在序列 [T, pixel_H, pixel_W, C]
    """
    # 确保mask是bool类型
    object_masks = (
        object_masks.bool()
        if torch.is_tensor(object_masks)
        else object_masks.astype(bool)
    )
    gripper_masks = (
        gripper_masks.bool()
        if torch.is_tensor(gripper_masks)
        else gripper_masks.astype(bool)
    )

    # 获取潜在空间的大小和通道数
    C, H_latent, W_latent = first_frame_latent.shape
    T = object_masks.shape[0]

    # 调整mask大小的函数
    def resize_mask(mask, target_size):
        if isinstance(mask, torch.Tensor):
            return (
                F.interpolate(
                    mask.float().unsqueeze(0).unsqueeze(0),
                    size=target_size,
                    mode="nearest",
                )
                .squeeze()
                .bool()
            )
        else:
            return cv2.resize(
                mask.astype(float), target_size, interpolation=cv2.INTER_NEAREST
            ).astype(bool)

    # 获取第一帧的物体和机械臂潜在表征（在潜在空间计算）
    frame0_obj_mask_latent = resize_mask(object_masks[0], (H_latent, W_latent))
    frame0_grip_mask_latent = resize_mask(gripper_masks[0], (H_latent, W_latent))

    # 计算物体和机械臂的平均潜在表征
    object_latent = (
        first_frame_latent[:, frame0_obj_mask_latent].mean(dim=1)
        if frame0_obj_mask_latent.any()
        else torch.zeros(C, device=first_frame_latent.device)
    )
    gripper_latent = (
        first_frame_latent[:, frame0_grip_mask_latent].mean(dim=1)
        if frame0_grip_mask_latent.any()
        else torch.zeros(C, device=first_frame_latent.device)
    )

    # 初始化潜在序列（现在输出与像素大小一致）
    latents = torch.zeros(
        T,
        pixel_H,
        pixel_W,
        C,
        dtype=first_frame_latent.dtype,
        device=first_frame_latent.device,
    )

    # 处理每一帧
    for t in range(T):
        # 获取当前帧的mask（调整到像素空间大小）
        curr_obj_mask = resize_mask(object_masks[t], (pixel_H, pixel_W))
        curr_grip_mask = resize_mask(gripper_masks[t], (pixel_H, pixel_W))

        # 初始化当前帧潜在表示（全零）
        frame_latent = torch.zeros(
            pixel_H,
            pixel_W,
            C,
            dtype=first_frame_latent.dtype,
            device=first_frame_latent.device,
        )

        # 填充物体潜在表征
        if curr_obj_mask.any():
            frame_latent[curr_obj_mask] = object_latent

        # 填充机械臂潜在表征
        if curr_grip_mask.any():
            frame_latent[curr_grip_mask] = gripper_latent

        latents[t] = frame_latent

    return latents
