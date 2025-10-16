import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

def farneback_optical_flow_vector(tensor1, tensor2):
    """
    使用Farneback方法计算两张图片之间的稠密光流（矢量场）

    Args:
        tensor1 (torch.Tensor): 第一张图片，形状为 (B, C, H, W)
        tensor2 (torch.Tensor): 第二张图片，形状为 (B, C, H, W)

    Returns:
        torch.Tensor: 光流矢量场，形状为 (B, 2, H, W)，其中：
            - flow[:, 0, :, :] 是x方向（水平）分量
            - flow[:, 1, :, :] 是y方向（垂直）分量
    """
    # 确保输入在CPU上（OpenCV需要numpy数组）
    if tensor1.is_cuda:
        tensor1 = tensor1.cpu()
    if tensor2.is_cuda:
        tensor2 = tensor2.cpu()

    batch_size, C, H, W = tensor1.shape
    flows = []

    for i in range(batch_size):
        # 转换为numpy数组并调整通道顺序 (C, H, W) -> (H, W, C)
        img1_np = tensor1[i].permute(1, 2, 0).numpy()
        img2_np = tensor2[i].permute(1, 2, 0).numpy()

        # 确保图像为uint8类型（Farneback算法要求）
        if img1_np.dtype != np.uint8:
            img1_np = (img1_np * 255).astype(np.uint8)
        if img2_np.dtype != np.uint8:
            img2_np = (img2_np * 255).astype(np.uint8)

        # 转换为灰度图（单通道）
        gray1 = cv2.cvtColor(img1_np, cv2.COLOR_RGB2GRAY)
        gray2 = cv2.cvtColor(img2_np, cv2.COLOR_RGB2GRAY)

        # 计算光流矢量场（返回形状为 (H, W, 2) 的numpy数组）
        flow = cv2.calcOpticalFlowFarneback(
            gray1, gray2, None, 
            pyr_scale=0.5, levels=3, winsize=15, 
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )

        # 将numpy数组转换为PyTorch张量，并调整维度顺序 (H, W, 2) -> (2, H, W)
        flow_tensor = torch.from_numpy(flow).permute(2, 0, 1).float()
        flows.append(flow_tensor)

    # 堆叠批次结果 (B, 2, H, W)
    flows = torch.stack(flows, dim=0)
    # 归一化光流矢量场
    # height, width = flows.shape[2], flows.shape[3]
    # flows[:, 0, :, :] = flows[:, 0, :, :] / width  # x方向归一化
    # flows[:, 1, :, :] = flows[:, 1, :, :] / height  # y方向归一化
    def norm(x):
        return (x - x.min()) / (x.max() - x.min())
    flows[:, 0, :, :] = norm(flows[:, 0, :, :])
    flows[:, 1, :, :] = norm(flows[:, 1, :, :])
    return flows


class FarnebackIDM(nn.Module):
    def __init__(self, output_dim=7):
        super().__init__()
        # ResNet18 backbone (去掉最后两层)
        resnet = models.resnet18(pretrained=True)
        self.resnet = nn.Sequential(*list(resnet.children())[:7])  # 到layer4
        self.down = nn.Conv2d(256, 256, 3, 2, 1)
        # 光流特征提取（2帧xy方向）
        self.flow_conv = nn.Sequential(
            nn.Conv2d(2, 16, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, 2, 1),
            nn.ReLU(),
        )
        # 全连接层
        self.image_fc = nn.Linear(4096 * 6, 512)
        self.fc = nn.Sequential(
            nn.Linear(512, 1024),
            nn.LeakyReLU(),
            nn.Dropout(0.1),
            nn.Linear(1024, 512),
            nn.LeakyReLU(),
            nn.Linear(512, 256),
            nn.LeakyReLU(),
            nn.Linear(256, output_dim),
        )

    def forward(self, rgb):
        # rgb: (B, 2, C, H, W)
        B = rgb.shape[0]
        # 提取两帧图片特征
        img1 = rgb[:, 0]  # (B, C, H, W)
        img2 = rgb[:, 1]
        feat1 = self.down(self.resnet(img1))  # (B, 256, H/32, W/32)
        feat2 = self.down(self.resnet(img2))
        feat1 = torch.flatten(feat1, 1)  # (B, 8192)
        feat2 = torch.flatten(feat2, 1)

        # 计算光流场 (B, 2, H, W)
        flow = farneback_optical_flow_vector(img1, img2)  # (B, 2, H, W)
        # flow1: img1->img2, flow2: img2->img1
        flow_rev = farneback_optical_flow_vector(img2, img1)
        flow, flow_rev = flow.to(rgb.device), flow_rev.to(rgb.device)
        # 提取光流特征
        flow_feat1 = self.flow_conv(flow)  # (B, 128, H', W')
        flow_feat2 = self.flow_conv(flow_rev)
        flow_feat1 = torch.flatten(flow_feat1, 1)  # (B, 128 * H' * W')
        flow_feat2 = torch.flatten(flow_feat2, 1)
        # 拼接所有特征
        x = torch.cat([feat1, feat2, flow_feat1, flow_feat2], dim=1)
        x = self.image_fc(x)
        out = self.fc(x)
        return out
    
if __name__ == "__main__":
    model = FarnebackIDM()
    dummy_input = torch.randn(4, 2, 3, 128, 128)  # (B, 2, C, H, W)
    output = model(dummy_input)
    print(output.shape)  # 应该是 (4, output_dim)
    print(sum(p.numel() for p in model.parameters()))  # 打印参数量