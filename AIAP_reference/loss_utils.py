#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import torch.nn.functional as F
from torch.autograd import Variable
from math import exp


def l1_loss(network_output, gt):
    return torch.abs((network_output - gt)).mean()


def kl_divergence(rho, rho_hat):
    rho_hat = torch.mean(torch.sigmoid(rho_hat), 0)
    rho = torch.tensor([rho] * len(rho_hat)).cuda()
    return torch.mean(
        rho * torch.log(rho / (rho_hat + 1e-5)) + (1 - rho) * torch.log((1 - rho) / (1 - rho_hat + 1e-5)))


def l2_loss(network_output, gt):
    return ((network_output - gt) ** 2).mean()


def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()


def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window


def ssim(img1, img2, window_size=11, size_average=True):
    channel = img1.size(-3)
    window = create_window(window_size, channel)

    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    return _ssim(img1, img2, window, window_size, channel, size_average)


def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)

def compute_aiap_loss(deformed_xyz, knn_indices, canonical_distances, mode='l1', delta=0.01):
    """
    计算局部几何一致性损失 (支持多种变体)
    """
    # 获取邻居形变后的坐标 [N, K, 3]
    knn_neighbors_xyz = deformed_xyz[knn_indices] 
    
    # 当前点的坐标扩张 [N, 1, 3]
    current_xyz_expanded = deformed_xyz.unsqueeze(1)
    
    # 计算形变后的邻域距离 [N, K]
    deformed_distances = torch.norm(knn_neighbors_xyz - current_xyz_expanded, dim=-1)
    
    # 根据 mode 选择损失计算逻辑
    if mode == 'l1':
        # 简易版：绝对误差平均
        return torch.abs(deformed_distances - canonical_distances).mean()
        
    elif mode == 'mse':
        # 变体 A：平方误差，对剧烈拉扯惩罚极大
        return torch.nn.functional.mse_loss(deformed_distances, canonical_distances)
        
    elif mode == 'relative':
        # 变体 B：相对距离误差 (加 1e-6 防止除零)
        diff = torch.abs(deformed_distances - canonical_distances)
        return (diff / (canonical_distances + 1e-6)).mean()
        
    elif mode == 'huber':
        # 变体 C：平滑 L1 (结合 L1 和 MSE)
        return torch.nn.functional.huber_loss(deformed_distances, canonical_distances, delta=delta)
        
    else:
        raise ValueError(f"未知的 AIAP Loss 模式: {mode}")
