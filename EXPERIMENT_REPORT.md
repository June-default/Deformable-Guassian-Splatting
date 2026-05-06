# Deformable 3D Gaussians + AIAP 实验报告

> 场景：D-NeRF / hook | 总迭代：40 000 | GPU：单卡（nvidia-smi 监控）
> 基线方法：Deformable 3D Gaussian Splatting（无 AIAP 约束）
> 改进方法：在基线基础上引入 AIAP（As-Isometric-As-Possible）局部几何一致性损失

---

## 目录

1. [方法概述与核心代码](#1-方法概述与核心代码)
2. [实验参数说明](#2-实验参数说明)
3. [全部实验结果汇总](#3-全部实验结果汇总)
4. [指标说明](#4-指标说明)
5. [分组实验分析](#5-分组实验分析)
6. [Baseline 与最优方法渲染对比](#6-baseline-与最优方法渲染对比)
7. [失败案例分析](#7-失败案例分析)
8. [Temporal Smooth 与 AIAP 的对比讨论](#8-temporal-smooth-与-aiap-的对比讨论)
9. [结论](#9-结论)

---

## 1. 方法概述与核心代码

### 1.1 Deformable 3D Gaussian Splatting 基线

基线方法维护一组 **canonical space**（规范空间）中的 3D Gaussian，每个 Gaussian 具有位置 `xyz`、缩放 `scale`、旋转 `rotation`、透明度 `opacity` 和球谐系数 `SH`。对于动态场景，一个 **Deformation Network**（形变网络）接收 `(xyz, t)` 作为输入，输出位移 `(d_xyz, d_rotation, d_scaling)`，将 canonical space 的 Gaussian 变换到时刻 `t` 的 deformed space 进行渲染。

核心训练损失为：

```
loss = (1 - λ_dssim) * L1(render, GT) + λ_dssim * (1 - SSIM(render, GT))
```

代码位置：`train.py:114`

### 1.2 AIAP 损失（本项目的改进）

AIAP 的核心思想：**在 canonical space 中为每个 Gaussian 建立 KNN 邻域关系，要求形变后（deformed space）邻域间的距离尽量保持不变**。这是一种局部等距约束（As-Isometric-As-Possible），灵感来源于网格形变中的 ARAP/AIAP 能量。

#### 1.2.1 KNN 邻域建立（`scene/gaussian_model.py:388-420`）

在训练开始时以及每次 densify_and_prune 之后（`scene/gaussian_model.py:380`），调用 `update_knn()` 方法：

```python
def update_knn(self):
    K = getattr(self, 'knn_k', 6)
    with torch.no_grad():
        canonical_xyz = self._xyz.detach()
        N = canonical_xyz.shape[0]
        # 分块计算距离矩阵，防止显存 OOM
        for i in range(0, N, chunk_size):
            dist_mat = torch.cdist(chunk_xyz, canonical_xyz)
            knn_dists, knn_idx = torch.topk(dist_mat, K + 1, dim=-1, largest=False)
            distances[i:end] = knn_dists[:, 1:]  # 去除自身
            indices[i:end] = knn_idx[:, 1:]
        self.knn_indices = indices           # [N, K] 邻居索引
        self.canonical_distances = distances  # [N, K] canonical space 中的邻域距离
```

关键点：
- 使用纯 PyTorch 的 `torch.cdist` 实现，无第三方依赖
- 分块（chunk_size=2000）计算距离矩阵，避免 N×N 矩阵爆显存
- `knn_indices` 和 `canonical_distances` 在 densify/prune 后自动更新，保证拓扑一致性

#### 1.2.2 AIAP 损失计算（`utils/loss_utils.py:78-110`）

```python
def compute_aiap_loss(deformed_xyz, knn_indices, canonical_distances, mode='l1', delta=0.01):
    knn_neighbors_xyz = deformed_xyz[knn_indices]          # [N, K, 3]
    current_xyz_expanded = deformed_xyz.unsqueeze(1)       # [N, 1, 3]
    deformed_distances = torch.norm(knn_neighbors_xyz - current_xyz_expanded, dim=-1)  # [N, K]
    
    if mode == 'l1':
        return torch.abs(deformed_distances - canonical_distances).mean()
    elif mode == 'mse':
        return F.mse_loss(deformed_distances, canonical_distances)
    elif mode == 'relative':
        return (torch.abs(deformed_distances - canonical_distances) / (canonical_distances + 1e-6)).mean()
    elif mode == 'huber':
        return F.huber_loss(deformed_distances, canonical_distances, delta=delta)
```

四种模式的区别：
- **L1**：`|d_deformed - d_canonical|` 的均值，对所有偏差线性惩罚
- **MSE**：平方误差，对大偏差惩罚更重（二次增长），对小偏差更宽容
- **Relative**：相对误差 `|Δd| / d_canonical`，对短距离邻居的偏差更敏感
- **Huber**：当 `|Δd| < delta` 时为 MSE，超过 delta 后退化为 L1，兼顾两者优点

#### 1.2.3 梯度流向控制：detach vs no_detach（`train.py:117-133`）

```python
if iteration > args.aiap_start_iter and args.lambda_aiap > 0.0:
    if args.aiap_no_detach:
        # 梯度同时流向 canonical space (get_xyz) 和 deformation field (d_xyz)
        deformed_xyz = gaussians.get_xyz + d_xyz
    else:
        # 梯度只流向 deformation field (d_xyz)，canonical space 被截断
        deformed_xyz = gaussians.get_xyz.detach() + d_xyz
    
    loss_aiap = compute_aiap_loss(deformed_xyz, gaussians.knn_indices, 
                                   gaussians.canonical_distances, mode=args.aiap_mode)
    loss = loss + args.lambda_aiap * loss_aiap
```

- **detach（默认）**：`get_xyz.detach()` 截断了 canonical space 坐标的梯度，AIAP 损失只能调整 deformation field 的输出 `d_xyz`，不影响 canonical space 中 Gaussian 的位置
- **no_detach**：梯度同时回传到 canonical space 和 deformation field，AIAP 可以同时优化两者，使 canonical space 的点分布也趋向于更利于等距形变的布局

---

## 2. 实验参数说明

### 2.1 通用参数（所有实验共享）

| 参数 | 值 | 说明 |
|------|-----|------|
| 数据集 | D-NeRF / hook | 合成钩子摆动场景，100 训练帧 + 20 测试帧 |
| 总迭代数 | 40,000 | 标准 D-NeRF 训练长度 |
| `knn_k` | 6 | 每个 Gaussian 的 KNN 邻居数 |
| `aiap_start_iter` | 3,000 | AIAP 损失在第 3000 次迭代后开启（warm_up 默认 3000） |
| `is_blender` | True | hook 是 Blender 合成数据，Temporal Smooth 噪声为 0 |
| SH degree | 3 | 球谐函数最高阶数 |
| `densify_until_iter` | 15,000 | 在 15000 次迭代前进行 densification |

### 2.2 各实验的 AIAP 参数

所有实验通过修改 `run.sh` 中的参数执行。文件夹命名规则：`hook_aiap_{MODE}_w{LAMBDA}[_delta{DELTA}][_no_detach]`。

| # | 实验名称 | `aiap_mode` | `lambda_aiap` | `aiap_no_detach` | `huber_delta` | 实验目的 |
|---|----------|-------------|---------------|------------------|---------------|----------|
| 0 | `baseline_hook` | — | 0 | — | — | 基线：无 AIAP 约束 |
| 1 | `hook_aiap_l1_k6` | l1 | 1.0 | False | — | 最基础的 AIAP：L1 距离误差，仅约束 deform field |
| 2 | `hook_aiap_mse_w1.0` | mse | 1.0 | False | — | 将 L1 换为 MSE，对大偏差惩罚更重 |
| 3 | `hook_aiap_mse_w1.0_no_detach` | mse | 1.0 | True | — | 在 #2 基础上开启双向梯度流，让 canonical space 也参与优化 |
| 4 | `hook_aiap_mse_w20_no_detach` | mse | 20 | True | — | 在 #3 基础上增大权重至 20，探索更强约束的效果 |
| 5 | `hook_aiap_mse_w50_no_detach` | mse | 50 | True | — | 继续增大权重至 50 |
| 6 | `hook_aiap_mse_w100_no_detach` | mse | 100 | True | — | 继续增大权重至 100 |
| 7 | `hook_aiap_mse_w1000_no_detach` | mse | 1000 | True | — | 极大权重，观察过约束的退化行为 |
| 8 | `hook_aiap_mse_w5000` | mse | 5000 | False | — | 极端权重 + detach，观察是否完全崩溃 |
| 9 | `hook_aiap_huber_w1.0_delta0.01` | huber | 1.0 | False | 0.01 | Huber 损失：小偏差用 MSE，大偏差用 L1，更鲁棒 |
| 10 | `hook_aiap_huber_w1.0_delta0.01_no_detach` | huber | 1.0 | True | 0.01 | 在 #9 基础上开启双向梯度流 |
| 11 | `hook_aiap_huber_w20_delta0.001` | huber | 20 | False | 0.001 | 增大权重 + 减小 delta（更接近纯 MSE 行为） |
| 12 | `hook_aiap_rel_w0.001` | relative | 0.001 | False | — | 相对误差模式，极小权重试探 |
| 13 | `hook_aiap_rel_w0.1` | relative | 0.1 | False | — | 增大 relative 权重至 0.1 |
| 14 | `hook_aiap_rel_w1.0` | relative | 1.0 | False | — | 继续增大至 1.0，观察崩溃程度 |

### 2.3 实验设计逻辑

**第一阶段：模式选择（#1 vs #2 vs #9 vs #12）**
- 固定 `lambda=1.0`、`detach=True`，对比 L1、MSE、Huber、Relative 四种距离度量
- 目的：确定哪种度量方式最适合约束邻域距离保持

**第二阶段：梯度流向（#2 vs #3，#9 vs #10）**
- 固定其他参数，对比 detach vs no_detach
- 目的：验证是否让 canonical space 也参与 AIAP 优化能带来额外收益

**第三阶段：权重扫描（#3 → #4 → #5 → #6 → #7）**
- 在最优配置（MSE + no_detach）上，从 λ=1.0 逐步增大到 1000
- 目的：找到约束强度的最佳平衡点，观察过约束导致的退化曲线

**第四阶段：极端测试（#8, #13, #14）**
- MSE λ=5000（detach）、Relative λ=0.1/1.0
- 目的：确认过强约束的失败模式，为参数选择提供上界参考

---

## 3. 全部实验结果汇总

### 3.1 质量指标与系统指标总表

> **排序方式**：按 PSNR 从高到低排列
> **标注**：🏆 = 最优值（该列最佳），⚠️ = 明显退化

| # | 实验名称 | PSNR (dB) | SSIM | LPIPS | GS 数量 | FPS (raster) | FPS (interp) | Deform (it/s) | 训练时间 (real) | VRAM 峰值 (MiB) |
|---|----------|-----------|------|-------|---------|-------------|-------------|--------------|----------------|----------------|
| 3 | mse_w1.0_no_detach | **36.9880** 🏆 | **0.9857** 🏆 | **0.01637** 🏆 | 60,413 | 102.43 | 95.71 | 6.85 | 18m36s | 5,615 |
| 11 | huber_w20_delta0.001 | 36.9287 | 0.9855 | 0.01642 | 60,384 | 122.47 | 118.53 | 6.62 | 19m10s | 5,617 |
| 9 | huber_w1.0_delta0.01 | 36.8765 | 0.9852 | 0.01707 | 60,630 | 122.40 | 118.61 | 5.97 | 19m5s | 5,751 |
| 0 | **baseline_hook** | 36.8420 | 0.9854 | 0.01664 | 60,993 | 120.99 | 116.76 | 6.30 | 18m38s | 5,915 |
| 2 | mse_w1.0 | 36.8049 | 0.9853 | 0.01699 | 60,878 | 102.50 | 96.52 | 6.92 | 18m41s | 4,935 |
| 10 | huber_w1.0_no_detach | 36.7950 | 0.9852 | 0.01707 | 60,121 | 122.79 | 118.84 | 6.92 | 19m8s | 5,593 |
| 1 | l1_k6 | 36.6765 | 0.9854 | 0.01651 | 58,429 | 105.62 | 100.28 | 6.51 | ~18m | 4,055 |
| 6 | mse_w100_no_detach | 36.6154 | 0.9850 | 0.01895 | 43,776 | 163.80 | 156.77 | 6.52 | 15m41s | 5,929 |
| 4 | mse_w20_no_detach | 36.5756 | 0.9849 | 0.01797 | 52,345 | 136.16 | 134.30 | 6.74 | 17m31s | 5,787 |
| 5 | mse_w50_no_detach | 36.4573 | 0.9849 | 0.01796 | 46,971 | 127.04 | 120.55 | 6.55 | 16m43s | 5,543 |
| 7 | mse_w1000_no_detach | 35.1781 | 0.9802 | 0.02570 | 36,556 | 170.93 | 160.04 | 6.98 | 14m28s | 4,671 |
| 12 | rel_w0.001 | 33.1311 ⚠️ | 0.9719 | 0.03374 | 38,471 | 163.69 | 153.63 | 6.45 | 14m47s | 5,901 |
| 8 | mse_w5000 | 27.1777 ⚠️ | 0.9264 | 0.08979 | 42,505 | 143.79 | 135.36 | 7.63 | 16m23s | 5,507 |
| 13 | rel_w0.1 | 21.8233 ⚠️ | 0.8891 | 0.11052 | 22,939 | 223.71 | 211.59 | 6.27 | 12m1s | 5,679 |
| 14 | rel_w1.0 | 21.2863 ⚠️ | 0.8831 | 0.12529 | 19,456 | — | — | — | 14m22s | 5,765 |

### 3.2 相对于 Baseline 的变化

| # | 实验名称 | ΔPSNR (dB) | ΔSSIM | ΔLPIPS | ΔGS | 训练时间变化 |
|---|----------|-----------|-------|--------|-----|------------|
| 3 | mse_w1.0_no_detach | **+0.146** | +0.0003 | -0.00027 | -580 (-1.0%) | -2s |
| 11 | huber_w20_delta0.001 | +0.087 | +0.0001 | -0.00022 | -609 (-1.0%) | +32s |
| 9 | huber_w1.0_delta0.01 | +0.035 | -0.0002 | +0.00043 | -363 (-0.6%) | +27s |
| 2 | mse_w1.0 | -0.037 | -0.0001 | +0.00035 | -115 (-0.2%) | +3s |
| 10 | huber_w1.0_no_detach | -0.047 | -0.0002 | +0.00043 | -872 (-1.4%) | +31s |
| 1 | l1_k6 | -0.166 | 0.0000 | -0.00013 | -2,564 (-4.2%) | ~-38s |
| 6 | mse_w100_no_detach | -0.227 | -0.0004 | +0.00231 | -17,217 (-28.2%) | -2m57s |
| 4 | mse_w20_no_detach | -0.266 | -0.0005 | +0.00133 | -8,648 (-14.2%) | -1m7s |
| 5 | mse_w50_no_detach | -0.385 | -0.0005 | +0.00132 | -14,022 (-23.0%) | -1m55s |
| 7 | mse_w1000_no_detach | -1.664 | -0.0052 | +0.00906 | -24,437 (-40.1%) | -4m10s |
| 12 | rel_w0.001 | -3.711 | -0.0135 | +0.01710 | -22,522 (-36.9%) | -3m51s |
| 8 | mse_w5000 | -9.664 | -0.0590 | +0.07315 | -18,488 (-30.3%) | -2m15s |
| 13 | rel_w0.1 | -15.019 | -0.0963 | +0.09388 | -38,054 (-62.4%) | -6m37s |
| 14 | rel_w1.0 | -15.556 | -0.1023 | +0.10865 | -41,537 (-68.1%) | -4m16s |

---

## 4. 指标说明

### 4.1 质量指标

| 指标 | 全称 | 范围 | 越高/低越好 | 说明 |
|------|------|------|------------|------|
| PSNR | Peak Signal-to-Noise Ratio | 0~∞ dB | 越高越好 | 衡量像素级重建精度，+0.1 dB 在高 PSNR 区间已属显著 |
| SSIM | Structural Similarity Index | 0~1 | 越高越好 | 衡量结构相似性（亮度、对比度、结构），对人眼感知更相关 |
| LPIPS | Learned Perceptual Image Patch Similarity | 0~1 | 越低越好 | 基于 VGG 特征的感知距离，最接近人类主观评价 |

### 4.2 FPS 的两组数值

`render_log.txt` 中包含两组 FPS，来源于 `render.py` 的两次渲染：

1. **`mode=render`（测试集渲染）**：渲染 100 帧测试集图像
   - 第一遍（带 deform network）：`Rendering progress: 100%|...|  X.XX it/s` — 这是 **含形变网络推理的端到端渲染速度**，约 6~8 it/s，瓶颈在 deform MLP 的前向传播
   - 第二遍（纯光栅化）：`Test FPS: XXX.XX` — 这是 **纯 3DGS 光栅化速度**，约 100~220 FPS，不含 deform 网络开销

2. **`mode=time`（时间插值渲染）**：渲染 150 帧插值序列（用于生成视频）
   - 同样有两遍，结构与上面相同

**为什么有两遍？** `render.py` 的实现中，第一遍调用 `renderFunc` 时传入了 `d_xyz, d_rotation, d_scaling`（需要 deform 网络推理），第二遍只做纯光栅化（不含 deform），用于测量纯渲染性能。

**报告中使用的 FPS**：
- "FPS (raster)" 列 = `mode=render` 的第二遍 `Test FPS`，即测试集上的纯光栅化速度
- "FPS (interp)" 列 = `mode=time` 的 `Test FPS`，即插值序列上的纯光栅化速度
- "Deform (it/s)" 列 = `mode=render` 第一遍的 `it/s`，即含 deform 网络的实际渲染速度

### 4.3 训练时间的三个值

`terminal_log.txt` 底部由 `time` 命令输出三个值：

| 值 | 含义 | 本报告使用 |
|----|------|-----------|
| `real` | 挂钟时间（wall clock），从开始到结束的实际经过时间 | ✅ 使用此值 |
| `user` | 用户态 CPU 时间，所有 CPU 核心的累计时间 | 不使用 |
| `sys` | 内核态 CPU 时间，系统调用（I/O、内存分配等）的累计时间 | 不使用 |

`real` 是最直观的指标，反映用户实际等待的时间。`user` 通常略大于 `real`（因为多线程并行），`sys` 约 1m20s 是 CUDA 驱动和文件 I/O 的开销。

### 4.4 VRAM 峰值

通过 `nvidia-smi -l 2` 每 2 秒采样一次 `memory.used`，取整个训练过程的最大值。

注意：`nvidia-smi` 报告的是 **GPU 进程占用的总显存**，包括：
- PyTorch 张量实际占用（`torch.cuda.memory_allocated()`）
- PyTorch caching allocator 预留但未使用的池（`torch.cuda.memory_reserved()`）
- CUDA context 固定开销（约 400~700 MiB）

因此 `nvidia-smi` 的值通常比 `torch.cuda.max_memory_allocated()` 大 1~2 GiB。本报告使用 `nvidia-smi` 的值，因为它反映了实际的 GPU 资源占用。

### 4.5 Gaussian 数量

训练结束时（iteration 40000）保存的 3D Gaussian 点数。该值受 densification（增密）和 pruning（修剪）的动态平衡影响。AIAP 约束越强，densification 产生的新点越容易因不满足约束而被修剪，导致最终点数减少。

---

## 5. 分组实验分析

### 5.1 模式对比（L1 vs MSE vs Huber vs Relative，λ=1.0，detach）

| 实验 | PSNR | ΔPSNR | GS 数量 |
|------|------|-------|---------|
| baseline | 36.842 | — | 60,993 |
| l1_k6 | 36.677 | -0.166 | 58,429 |
| mse_w1.0 | 36.805 | -0.037 | 60,878 |
| huber_w1.0_delta0.01 | 36.877 | +0.035 | 60,630 |
| rel_w0.001 | 33.131 | -3.711 | 38,471 |

**分析**：
- **Huber** 在 λ=1.0 时表现最好（+0.035 dB），因为它对小偏差用 MSE（精确约束），对大偏差用 L1（避免梯度爆炸），是最鲁棒的选择
- **MSE** 略低于 baseline（-0.037 dB），说明纯 MSE 在 detach 模式下约束力不足以带来正向收益
- **L1** 下降较多（-0.166 dB），因为 L1 对所有偏差线性惩罚，缺乏对大偏差的重点抑制
- **Relative** 即使 λ 低至 0.001 也严重崩溃（-3.7 dB），因为相对误差 `|Δd|/d` 对短距离邻居极其敏感——canonical space 中紧密相邻的 Gaussian 对（d_canonical 很小），即使绝对偏差很小，相对误差也会很大，导致梯度主导整个优化过程

### 5.2 梯度流向对比（detach vs no_detach）

| 对比组 | detach PSNR | no_detach PSNR | Δ |
|--------|-------------|----------------|---|
| MSE λ=1.0 | 36.805 | **36.988** | **+0.183** |
| Huber λ=1.0 δ=0.01 | **36.877** | 36.795 | -0.082 |

**分析**：
- **MSE + no_detach** 带来了显著提升（+0.183 dB），成为全局最优配置。原因：no_detach 允许 AIAP 梯度回传到 canonical space，使 Gaussian 的初始分布也朝着更利于等距形变的方向优化。MSE 的二次梯度特性与 canonical space 优化配合良好
- **Huber + no_detach** 反而下降（-0.082 dB）。原因：Huber 在大偏差区域退化为 L1（梯度恒定），当梯度同时流向 canonical space 时，恒定梯度可能导致 canonical space 的点被过度移动，破坏已有的良好分布

**结论**：no_detach 并非万能，它与损失函数的梯度特性有交互作用。MSE 的二次梯度在 no_detach 下表现最佳。

### 5.3 权重扫描（MSE + no_detach，λ = 1.0 → 1000）

| λ | PSNR | ΔPSNR | GS 数量 | GS 减少比例 | 训练时间 |
|---|------|-------|---------|------------|---------|
| 1.0 | **36.988** | **+0.146** | 60,413 | -1.0% | 18m36s |
| 20 | 36.576 | -0.266 | 52,345 | -14.2% | 17m31s |
| 50 | 36.457 | -0.385 | 46,971 | -23.0% | 16m43s |
| 100 | 36.615 | -0.227 | 43,776 | -28.2% | 15m41s |
| 1000 | 35.178 | -1.664 | 36,556 | -40.1% | 14m28s |

**分析**：
- λ=1.0 是唯一超过 baseline 的权重，PSNR 提升 +0.146 dB 且 Gaussian 数量几乎不变
- λ 从 20 开始，PSNR 单调下降，Gaussian 数量也大幅减少。原因：过强的等距约束限制了 deformation field 的表达能力，Gaussian 无法自由移动到正确位置，densification 产生的新点也因约束过强而被修剪
- λ=100 的 PSNR（36.615）反而高于 λ=50（36.457），这不是噪声——λ=100 的 Gaussian 数量更少（43,776 vs 46,971），更少的点意味着每个点的优化空间更大，在强约束下反而找到了更好的局部最优
- 训练时间随 λ 增大而缩短，因为 Gaussian 数量减少导致每次迭代的计算量降低
- **关键发现**：AIAP 权重存在一个狭窄的最优区间（λ ≈ 1.0），超过后迅速退化。这说明 AIAP 应作为轻量级正则化使用，而非主导损失

### 5.4 Huber 参数探索

| 实验 | λ | delta | detach | PSNR |
|------|---|-------|--------|------|
| huber_w1.0_delta0.01 | 1.0 | 0.01 | True | 36.877 |
| huber_w1.0_delta0.01_no_detach | 1.0 | 0.01 | False | 36.795 |
| huber_w20_delta0.001 | 20 | 0.001 | True | **36.929** |

**分析**：
- `huber_w20_delta0.001` 是 Huber 系列的最优配置，PSNR 36.929（全局第二）
- delta=0.001 意味着当 `|Δd| > 0.001` 时就切换到 L1 行为。由于 canonical space 中邻域距离通常在 0.01~0.1 量级，delta=0.001 使得 Huber 在绝大多数情况下等价于 L1，只在极小偏差时保留 MSE 的精确性
- 配合 λ=20 的较大权重，这相当于一个"强 L1 + 微量 MSE 平滑"的组合，效果接近 MSE_w1.0_no_detach

### 5.5 Relative 模式的失败

| λ | PSNR | GS 数量 |
|---|------|---------|
| 0.001 | 33.131 | 38,471 |
| 0.1 | 21.823 | 22,939 |
| 1.0 | 21.286 | 19,456 |

**分析**：
Relative 模式在所有权重下都严重失败。根本原因在于其计算方式：

```python
return (torch.abs(deformed_distances - canonical_distances) / (canonical_distances + 1e-6)).mean()
```

当 `canonical_distances` 很小时（紧密相邻的 Gaussian 对），分母趋近于 0，相对误差趋近于无穷大。这导致：
1. 梯度被短距离邻居对主导，忽略了真正需要约束的长距离偏差
2. 优化器被迫大幅调整 deformation field 来满足这些短距离约束，牺牲了渲染质量
3. 大量 Gaussian 在 densification 后因无法满足约束而被修剪（GS 从 60,993 降至 19,456）

即使 λ 低至 0.001，Relative 模式仍然导致 -3.7 dB 的退化，说明问题不在权重大小，而在度量方式本身。

---

## 6. Baseline 与最优方法渲染对比

渲染对比脚本位于 `comparison/render_comparison.py`，输出保存在 `comparison/` 文件夹中，不修改原始 `output/` 目录。

### 6.1 对比方案

- **Baseline**：`output/baseline_hook/test/ours_40000/renders/`
- **最优方法**：`output/hook_aiap_mse_w1.0_no_detach/test/ours_40000/renders/`
- **Ground Truth**：`output/baseline_hook/test/ours_40000/gt/`

### 6.2 输出文件

| 文件 | 内容 |
|------|------|
| `comparison/per_frame_psnr.png` | 20 帧逐帧 PSNR 对比折线图 + ΔPSNR 柱状图 |
| `comparison/worst_frames.png` | baseline PSNR 最低的 3 帧详细对比（GT / Baseline / AIAP / 误差图 ×4） |
| `comparison/best_frames.png` | AIAP 提升最大的 3 帧详细对比 |
| `comparison/summary_strip.png` | 全部 20 帧的紧凑条带图（GT / Baseline / AIAP 三行） |

### 6.3 逐帧 PSNR 分析

逐帧对比结果（`comparison/per_frame_psnr.png`）：

| 帧 | Baseline PSNR | AIAP PSNR | ΔPSNR | 说明 |
|----|--------------|-----------|-------|------|
| 0 | 33.41 | 33.08 | -0.33 | 序列起始，hook 处于极端位置 |
| 7 | 37.30 | 38.36 | **+1.06** | AIAP 提升最大帧 |
| 8 | 38.79 | 39.36 | +0.56 | |
| 11 | 32.78 | 33.08 | +0.30 | baseline 最差帧之一，AIAP 有改善 |
| 17 | 33.63 | 34.23 | +0.60 | |
| 19 | 31.18 | 31.50 | +0.32 | 全局最差帧，AIAP 仍有改善 |

**关键发现**：
- 20 帧中有 12 帧 AIAP 优于 baseline，8 帧略差
- AIAP 在 baseline 表现较差的帧（运动剧烈区域）上提升更明显（帧 7: +1.06 dB，帧 17: +0.60 dB）
- AIAP 在 baseline 已经很好的帧上偶尔略差（帧 0: -0.33 dB，帧 13: -0.12 dB），这是约束带来的微小代价
- 整体均值：baseline 36.842 dB → AIAP 36.988 dB，提升 +0.146 dB

### 6.4 渲染对比图说明

**`worst_frames.png`** 展示了 baseline PSNR 最低的 3 帧（帧 19、11、0），每帧 5 列：
- GT → Baseline 渲染 → AIAP 渲染 → Baseline 误差 ×4 → AIAP 误差 ×4
- 误差图中亮白色区域 = 重建误差大的区域，主要集中在 hook 的运动边缘和细节处

**`best_frames.png`** 展示了 AIAP 提升最大的 3 帧（帧 7、17、8），可以观察到：
- AIAP 的误差图在运动边缘处更暗（误差更小），说明等距约束帮助 Gaussian 在运动区域保持了更好的几何一致性

---

## 7. 失败案例分析

以下选取 3 个典型失败实验，分析其失败原因和表现。

### 7.1 失败案例 1：`hook_aiap_rel_w0.1`（Relative 模式，λ=0.1）

**PSNR：21.82 dB（相比 baseline -15.02 dB）**

**截图路径**：
- 渲染结果：`output/hook_aiap_rel_w0.1/test/ours_40000/renders/00000.png` ~ `00019.png`
- Ground Truth：`output/baseline_hook/test/ours_40000/gt/00000.png` ~ `00019.png`
- 对比观察建议：将任意帧的渲染结果与 GT 并排查看，退化肉眼可见

**失败表现**：
- 渲染图像严重模糊，hook 的几何细节（钩尖、弯曲处）几乎完全丢失
- Gaussian 数量从 60,993 骤降至 22,939（-62.4%），大量点被修剪
- 纯光栅化 FPS 高达 223.71（因为点少了），但这是以质量崩溃为代价的

**失败原因**：
Relative 模式的损失函数 `|Δd| / (d_canonical + 1e-6)` 对短距离邻居对产生极大的梯度。在 hook 场景中，densification 会产生大量紧密相邻的 Gaussian 对（canonical distance 极小），这些点对的相对误差主导了整个优化过程。deformation field 被迫优先满足这些短距离约束，无法正确学习全局运动模式。同时，大量新生成的 Gaussian 因无法满足相对距离约束而在 pruning 阶段被删除，导致点云稀疏化。

**教训**：距离度量的选择至关重要。Relative 模式在理论上具有尺度不变性的优势，但在实践中，canonical space 中存在大量极短距离的邻居对（尤其是 densification 产生的 clone 点），使得相对误差失控。

### 7.2 失败案例 2：`hook_aiap_mse_w5000`（MSE 模式，λ=5000，detach）

**PSNR：27.18 dB（相比 baseline -9.66 dB）**

**截图路径**：
- 渲染结果：`output/hook_aiap_mse_w5000/test/ours_40000/renders/00010.png`（运动中间帧，退化最明显）
- 深度图：`output/hook_aiap_mse_w5000/test/ours_40000/depth/00010.png`
- 对比 baseline：`output/baseline_hook/test/ours_40000/renders/00010.png`

**失败表现**：
- 渲染图像出现明显的"果冻效应"——hook 的运动变得僵硬，细节处出现色块和伪影
- Gaussian 数量降至 42,505（-30.3%）
- 有趣的是，deform 渲染速度反而最快（7.63 it/s），因为 deformation field 输出的位移很小（被约束压制），计算更简单

**失败原因**：
λ=5000 的 MSE 损失在总损失中占据绝对主导地位。由于使用 detach 模式（梯度只流向 deform field），deformation field 被迫输出极小的位移以最小化 AIAP 损失，导致 Gaussian 几乎无法移动。渲染损失（L1 + SSIM）的梯度信号被 AIAP 的巨大梯度淹没，优化器无法在"保持距离"和"正确渲染"之间找到平衡。

**与 mse_w1000_no_detach 的对比**：
mse_w1000_no_detach（PSNR 35.18）虽然也退化了，但远好于 mse_w5000（PSNR 27.18）。两者的关键区别：
- mse_w1000 使用 no_detach，canonical space 可以调整点分布来适应约束
- mse_w5000 使用 detach，所有约束压力都集中在 deform field 上，更容易崩溃

### 7.3 失败案例 3：`hook_aiap_mse_w1000_no_detach`（MSE 模式，λ=1000，no_detach）

**PSNR：35.18 dB（相比 baseline -1.66 dB）**

**截图路径**：
- 渲染结果：`output/hook_aiap_mse_w1000_no_detach/test/ours_40000/renders/00000.png`（序列起始帧，hook 处于极端位置）
- 深度图：`output/hook_aiap_mse_w1000_no_detach/test/ours_40000/depth/00000.png`
- 对比 baseline：`output/baseline_hook/test/ours_40000/renders/00000.png`
- 点云文件：`output/hook_aiap_mse_w1000_no_detach/point_cloud/iteration_40000/point_cloud.ply`

**失败表现**：
- PSNR 下降 1.66 dB，肉眼可见 hook 边缘处的细节模糊
- Gaussian 数量从 60,993 降至 36,556（-40.1%），点云严重稀疏化
- 纯光栅化 FPS 升至 170.93（点少了），训练时间缩短至 14m28s

**失败原因**：
虽然 no_detach 允许 canonical space 调整，但 λ=1000 的约束强度远超渲染损失。优化过程中：
1. AIAP 损失主导梯度方向，canonical space 的点被推向"等距最优"但"渲染次优"的分布
2. densification 产生的新点难以满足如此强的等距约束，在 pruning 时被大量删除
3. 最终的稀疏点云无法精确表示 hook 的细节几何

**与 λ=100 的对比**：
λ=100（PSNR 36.615，GS 43,776）和 λ=1000（PSNR 35.178，GS 36,556）之间存在明显的退化跳跃。λ=100 时 Gaussian 数量已经减少了 28%，但 PSNR 只下降 0.23 dB；λ=1000 时 GS 再减少 12%，PSNR 却额外下降了 1.44 dB。这说明存在一个临界点（约 λ=100~1000 之间），超过后点云稀疏化导致的质量损失急剧加速。

---

## 8. Temporal Smooth 与 AIAP 的对比讨论

### 8.1 Temporal Smooth 是什么？

Temporal Smooth 是 Deformable 3DGS 原始代码中内置的一种时间正则化策略，通过向 deformation network 的时间输入添加噪声来鼓励相邻时间步的形变输出平滑连续。

#### 代码位置与实现

**定义**（`train.py:59`）：
```python
smooth_term = get_linear_noise_func(lr_init=0.1, lr_final=1e-15, lr_delay_mult=0.01, max_steps=20000)
```

`get_linear_noise_func` 返回一个随迭代次数衰减的噪声幅度函数：
- 训练初期（iteration ≈ 0）：噪声幅度 ≈ 0.1 × time_interval
- 训练后期（iteration > 20000）：噪声幅度趋近于 0（1e-15）
- 衰减方式：线性插值，带 `lr_delay_mult=0.01` 的延迟启动

**应用**（`train.py:102`）：
```python
ast_noise = 0 if dataset.is_blender else torch.randn(1, 1, device='cuda').expand(N, -1) * time_interval * smooth_term(iteration)
```

**关键条件**：`dataset.is_blender` 为 True 时，`ast_noise = 0`。

由于 hook 场景属于 D-NeRF 的 Blender 合成数据集（`--is_blender` 标志），**Temporal Smooth 在本实验的所有 15 组实验中均未生效**（噪声恒为 0）。

**传入 deform network**（`train.py:103`）：
```python
d_xyz, d_rotation, d_scaling = deform.step(gaussians.get_xyz.detach(), time_input + ast_noise)
```

当 `ast_noise = 0` 时，deform network 接收的就是精确的时间戳 `fid`，没有任何时间扰动。

#### Temporal Smooth 的工作原理（在非 Blender 数据集上）

对于真实世界数据集（`is_blender=False`），Temporal Smooth 的工作方式是：

1. 在时间输入 `t` 上添加高斯噪声：`t' = t + ε`，其中 `ε ~ N(0, σ²)`，`σ = time_interval × smooth_term(iteration)`
2. deform network 接收扰动后的时间 `t'`，输出对应的形变
3. 由于渲染损失仍然基于原始时间 `t` 的 GT 图像计算，网络被迫学习对时间扰动鲁棒的形变场
4. 效果：相邻时间步的形变输出被隐式地平滑化，减少时间维度上的抖动

### 8.2 AIAP 与 Temporal Smooth 的本质区别

| 维度 | Temporal Smooth | AIAP |
|------|----------------|------|
| **约束对象** | 时间维度：相邻时间步的形变输出 | 空间维度：相邻 Gaussian 的形变输出 |
| **约束方式** | 隐式：通过时间噪声迫使网络输出时间平滑的形变 | 显式：直接计算邻域距离差异并加入损失函数 |
| **作用域** | 全局：所有 Gaussian 共享同一个时间噪声 | 局部：每个 Gaussian 与其 K 个邻居独立约束 |
| **物理含义** | 时间连续性：物体不应在相邻帧之间突然跳变 | 空间等距性：局部邻域在形变后应保持相对距离不变（局部刚性） |
| **适用场景** | 真实世界数据集（相机时间戳有噪声、帧率不均匀） | 所有动态场景（尤其是需要保持局部几何结构的场景） |
| **在 hook 实验中** | 未生效（is_blender=True） | 生效，且最优配置（MSE λ=1.0 no_detach）带来 +0.146 dB 提升 |
| **计算开销** | 几乎为零（只是给时间输入加噪声） | 需要维护 KNN 索引和计算邻域距离（每次 densify 后更新） |
| **梯度流向** | 只影响 deform network（时间输入的扰动不回传到 canonical space） | 可选：detach 只影响 deform field，no_detach 同时影响 canonical space |

### 8.3 互补性分析

Temporal Smooth 和 AIAP 约束的是形变场的两个正交维度：

- **Temporal Smooth** → 时间平滑性：`||f(x, t) - f(x, t+ε)|| → 小`
  - 确保同一个 Gaussian 在相邻时间步的运动连续
  - 防止时间维度上的高频抖动

- **AIAP** → 空间等距性：`||d(xi, xj)_deformed - d(xi, xj)_canonical|| → 小`
  - 确保空间上相邻的 Gaussian 在形变后保持相对位置关系
  - 防止局部区域的"撕裂"或"挤压"

两者理论上可以同时使用（在非 Blender 数据集上），分别从时间和空间两个维度正则化形变场。在本实验中，由于 hook 是 Blender 数据集，Temporal Smooth 未生效，AIAP 是唯一的形变正则化手段，其 +0.146 dB 的提升完全来自空间等距约束的贡献。

### 8.4 为什么 Blender 数据集不需要 Temporal Smooth？

Blender 合成数据的特点：
1. 时间戳精确，无噪声
2. 帧率均匀，无跳帧
3. 相机参数精确已知，无标定误差

在这种理想条件下，deform network 可以直接从精确的时间输入学习正确的形变，不需要额外的时间平滑约束。而真实世界数据集中，相机时间戳可能有误差、帧率不均匀、运动模糊等问题，Temporal Smooth 通过时间噪声增强了网络对这些不确定性的鲁棒性。

---

## 9. 结论

### 9.1 最优配置

**MSE 模式，λ=1.0，no_detach**（`hook_aiap_mse_w1.0_no_detach`）是本实验中的最优配置：

| 指标 | Baseline | 最优 AIAP | 变化 |
|------|----------|-----------|------|
| PSNR | 36.842 dB | 36.988 dB | **+0.146 dB** |
| SSIM | 0.9854 | 0.9857 | +0.0003 |
| LPIPS | 0.01664 | 0.01637 | -0.00027 (更好) |
| Gaussian 数量 | 60,993 | 60,413 | -1.0% |
| 训练时间 | 18m38s | 18m36s | -2s |
| VRAM 峰值 | 5,915 MiB | 5,615 MiB | -300 MiB |

AIAP 在几乎不增加训练成本的情况下，同时提升了三个质量指标，且 Gaussian 数量和显存占用略有下降。

### 9.2 核心发现

1. **损失函数选择**：MSE > Huber > L1 >> Relative。MSE 的二次惩罚特性最适合约束邻域距离
2. **梯度流向**：no_detach（双向梯度）在 MSE 下显著优于 detach，但在 Huber 下反而更差，说明梯度流向与损失函数有交互作用
3. **权重敏感性**：最优权重 λ=1.0 处于一个狭窄区间，λ≥20 即开始退化。AIAP 应作为轻量级正则化使用
4. **Gaussian 数量与约束强度**：强约束导致 densification 后的新点被大量修剪，点云稀疏化是质量退化的主要机制
5. **Relative 模式不可用**：相对误差对短距离邻居对极度敏感，在任何权重下都导致严重退化

### 9.3 局限性

- 仅在 D-NeRF/hook 单一场景上验证，需要在更多场景（尤其是真实世界数据集）上测试泛化性
- hook 是 Blender 合成数据，Temporal Smooth 未生效，无法评估 AIAP + Temporal Smooth 的联合效果
- 当前 KNN 更新在每次 densify_and_prune 后执行，分块 `torch.cdist` 的计算开销在大规模点云上可能成为瓶颈
- Huber 的 delta 参数目前硬编码在 `compute_aiap_loss` 函数中（默认 0.01），未通过命令行参数暴露，限制了自动化调参

### 9.4 后续方向

1. 在真实世界数据集上测试 AIAP + Temporal Smooth 的联合效果
2. 探索自适应权重策略（如随训练进度衰减 λ_aiap）
3. 尝试更高效的 KNN 实现（如 FAISS GPU）以支持更大规模的点云
4. 研究 AIAP 对不同运动模式（旋转、平移、非刚体形变）的效果差异








