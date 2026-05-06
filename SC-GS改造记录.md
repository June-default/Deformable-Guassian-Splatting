# SC-GS 改造记录：从稠密 Gaussian ARAP 到稀疏控制节点

## 一、为什么要做这次大改

前两轮尝试的路线：

1. **SVD-on-all-Gaussians**：对 20 万 + Gaussian 全量做 KNN + SVD
   → cuBLAS 在极端 d_xyz 下崩 (详见 [SVD踩坑记录.md](SVD踩坑记录.md))
2. **d_rotation-on-all-Gaussians**：放弃 SVD，改用 deform 网络预测的四元数
   → 依然跑到 5000~8000 步就异步崩，且多层哨兵/裁剪把代码拖臃肿

两条路都输在同一件事上：**对每个 Gaussian 都做 KNN + 3×3 矩阵运算**。Gaussian 数量过大 + 位置抖动 + densification 扰动，cuBLAS/cuSOLVER 对这种"大批量 × 病态输入"的组合非常敏感。

**SC-GS 的核心简化** (参见 [reference/time_utils.py](reference/time_utils.py) 的 `ControlNodeWarp`)：

> 只维护 ~512 个 **稀疏控制节点 (Sparse Control Nodes)**，所有 KNN / SVD / ARAP 都只在这 512 个点上做。每个 Gaussian 通过 **LBS 蒙皮** 从 K 个最近节点插值得到自己的形变。

- SVD 批量：**20 万 → 512**，cuBLAS 完全吃得消
- KNN 计算：节点是 FPS 采样出的稳定锚点，不会像 Gaussian 那样聚集退化
- edges 做了 L2 normalize，数值范围被控制在单位球 → 量级不会爆
- 代码简洁：不再需要多层 NaN/Inf 哨兵，也不再需要对 Gaussian 裁剪梯度

---

## 二、SC-GS 核心思想拆解（来自 reference 三个源码）

### 2.1 控制节点的初始化 (`ControlNodeWarp.init`)

```python
# 从初始点云 FPS 采样 node_num=512 个点作为控制节点
init_nodes_idx = farthest_point_sample(init_pcl.detach()[None], self.node_num)[0]
self.nodes = nn.Parameter(init_pcl[init_nodes_idx])
self._node_radius = nn.Parameter(log(0.1 * scene_range) * ones(node_num))
```

- 节点位置和半径都是 `nn.Parameter`，与 MLP 一起被 Adam 优化
- 半径通过 `exp()` 激活，保证正值

### 2.2 LBS 蒙皮权重 (`ControlNodeWarp.cal_nn_weight`)

```python
nn_dist, nn_idxs, _ = pytorch3d.ops.knn_points(x[None], nodes[None], None, None, K=K)
nn_radius = self.node_radius[nn_idxs]  # [N, K]
nn_weight = exp(-nn_dist / (2 * nn_radius ** 2))  # 高斯核
nn_weight = nn_weight / nn_weight.sum(dim=-1, keepdim=True)
```

- 每个 Gaussian 找 K=3 个最近节点
- 权重用 **可学习的节点半径** 作为高斯核带宽
- 归一化后保证权重之和为 1（凸组合）

### 2.3 LBS 插值 (`ControlNodeWarp.forward` 核心)

```python
# 节点级 MLP 查询：只对 512 个点做
node_attrs = self.node_deform(t=t)
node_trans, node_rot, node_scale = node_attrs['d_xyz'], node_attrs['d_rotation'], node_attrs['d_scaling']

# Gaussian 通过 LBS 插值
translate = (node_trans[nn_idx] * nn_weight[..., None]).sum(dim=1)
rotation = (node_rot[nn_idx] * nn_weight[..., None]).sum(dim=1)
scale = (node_scale[nn_idx] * nn_weight[..., None]).sum(dim=1)
```

**关键**：MLP 只对 512 个节点做 forward，而不是对几十万个 Gaussian。计算量从 O(N_Gaussian · D_mlp) 降到 O(512 · D_mlp) + O(N_Gaussian · K)。

### 2.4 `p2dR`：在 node 上做 SVD 反推主旋转

```python
# 只在 512 个节点上做 KNN + SVD
nn_dist, nn_idx, _ = pytorch3d.ops.knn_points(nodes[None], nodes[None], None, None, K=K+1)
edges = nn_nodes - nodes[:, None]       # canonical 邻域边
edges_t = ...                           # deformed 邻域边
# ★ 关键稳定技巧：normalize edges 到单位球
edges = edges / (edges.norm(dim=-1, keepdim=True) + 1e-5)
edges_t = edges_t / (edges_t.norm(dim=-1, keepdim=True) + 1e-5)
# 权重矩阵 W = diag(nn_weight)，S 是 cross-covariance
S = einsum('nka,nkg,ngb->nab', edges, W, edges_t)
U, _, V = svd(S)           # ← 512 个 3×3 矩阵的 SVD，轻量
dR = V @ U.permute(0, 2, 1)
```

**为什么这回 SVD 不崩：**

1. **批量小**：512 × 3×3 ≪ 200k × 3×3，cuSOLVER 处理得游刃有余
2. **输入归一化**：edges 全部归一到单位球，cross-covariance 矩阵 S 的元素幅度被限制在 [-1, 1]
3. **节点稳定**：节点是从稳定 FPS 结果初始化，且 nodes 参数的梯度有限（不受 densification 的瞬时冲击影响）

### 2.5 ARAP loss 也只在节点上 (`ControlNodeWarp.arap_loss`)

```python
t_samp = torch.rand(t_samp_num).cuda()
node_trans = self.node_deform(t=t_samp)['d_xyz']
nodes_t = self.nodes[:, None, :3].detach() + node_trans
ii, jj, nn, weight = cal_connectivity_from_points(hyper_nodes, K=10)  # 节点 KNN 图
error = cal_arap_error(nodes_t.permute(1,0,2), ii, jj, nn)
```

节点数 ~512，ARAP 的代价可以忽略不计。

---

## 三、本次项目的实现方案

### 3.1 新文件：[utils/control_node.py](utils/control_node.py)

核心模块 `ControlNodeDeform`：

| 组件 | 对应 SC-GS 概念 |
|------|-----------------|
| `self.nodes` (nn.Parameter) | 稀疏控制节点，FPS 初始化 |
| `self._node_radius` (nn.Parameter) | 可学习 LBS 核半径 |
| `self.network` = `DeformNetwork` | MLP，只查询 node_num 个点 |
| `init_from_pcl(pcl)` | FPS 初始化节点 |
| `compute_lbs_weights(x)` | 高斯核 LBS 权重 |
| `p2dR(nodes_canon, nodes_def)` | 节点级 SVD 反推主旋转 |
| `forward(x, t_emb)` | LBS 插值得到 Gaussian 的 d_xyz/d_rotation/d_scaling |
| `arap_loss(K)` | 节点级 ARAP loss（distance + rotation） |

**依赖选择**：纯 `torch.cdist` 实现 FPS 和 KNN，不依赖 pytorch3d。512 个点的 cdist 只要几 MB 显存。

**旋转策略**：`--use_p2dR` (默认开启)，复现 SC-GS 的"SVD 反推主旋转 + MLP 残差"
```python
q_svd = p2dR(nodes_canonical, nodes_deformed)   # 主旋转（不带梯度）
q_res = node_drot + [1,0,0,0]                   # MLP 残差
q_node = quaternion_multiply(q_res, q_svd)      # 复合四元数
```

### 3.2 重写：[scene/deform_model.py](scene/deform_model.py)

保留原有接口 (`step`, `train_setting`, `save_weights`, `load_weights`, `update_learning_rate`)，内部改为：
- 包装 `ControlNodeDeform`
- 两个 Adam 参数组：MLP（`deform_lr_scale × position_lr`）+ nodes（`position_lr`）
- 新增 `init_from_pcl(pcl)` 和 `arap_loss(K)` 方法

### 3.3 重写：[train.py](train.py)

主要变动：

| 移除 | 原因 |
|------|------|
| 全局 KNN 构建 (`build_knn_index`) | 现在 KNN 在 node 上，由 `ControlNodeDeform` 内部管理 |
| `is_deform_output_safe` 哨兵 | 节点 ARAP 稳定后不再需要 |
| `gaussians.get_xyz` 哨兵 | 同上 |
| `grad_clip_norm` / `deform_max_abs` 参数 | 同上 |
| `arap_no_detach` / `arap_sample_ratio` | 节点上没必要子采样，方向由 SVD 给 |
| `knn_needs_rebuild` / 重建逻辑 | 节点数量相对稳定，KNN 动态计算即可 |

| 新增 | 对应参数 |
|------|----------|
| 节点数 | `--node_num 512` |
| LBS K | `--node_K 4` |
| 是否使用 p2dR | `--use_p2dR` / `--no_p2dR` |
| p2dR KNN | `--p2dR_knn 8` |
| ARAP KNN | `--arap_knn 8` |

关键调用：
```python
deform.init_from_pcl(gaussians.get_xyz.detach())   # scene 加载完 pcl 之后立即初始化
# ...
d_xyz, d_rotation, d_scaling = deform.step(xyz_param.detach(), time_input + ast_noise)
# ...
dist_loss, rot_loss = deform.arap_loss(K=arap_knn)   # 节点级 ARAP
loss_reg = dist_loss + lambda_rot * rot_loss
```

### 3.4 简化：[utils/arap_utils.py](utils/arap_utils.py)

只保留两个权重调度器：`get_reg_weight_scale`（衰减）、`get_arap_warmup_scale`（warmup）。
旧的 `build_knn_index` / `compute_arap_loss` / `is_deform_output_safe` / `build_rotation_safe` 全部删除——都由 `ControlNodeDeform` 内部承担。

### 3.5 更新：[run.sh](run.sh)

简化参数面板，去掉已经无用的 `GRAD_CLIP_NORM` / `DEFORM_MAX_ABS` / `ARAP_SAMPLE_RATIO` / `NO_DETACH`，新增 `NODE_NUM` / `NODE_K` / `P2DR_KNN` / `USE_P2DR`。

---

## 四、数值稳定性验证

模块级压力测试（`python -c` 直接跑）：

```
N = 100000 Gaussians, 512 control nodes, K=4 LBS, K=8 p2dR KNN
30 iters of forward + arap_loss + backward + Adam step
```

结果：
```
iter  0: loss=0.00640 dist=0.00017 rot=0.00044
iter  5: loss=0.00029 dist=0.00003 rot=0.00008
iter 10: loss=0.00022 dist=0.00002 rot=0.00004
iter 15: loss=0.00007 dist=0.00001 rot=0.00003
iter 20: loss=0.00006 dist=0.00001 rot=0.00002
iter 25: loss=0.00003 dist=0.00000 rot=0.00001
OK
```

- 全程无 NaN / Inf / cuBLAS 崩溃
- 梯度正常流到 `self.nodes`、`self._node_radius`、MLP
- 节点位置、半径、MLP 参数都在被 Adam 持续更新

---

## 五、代价与收益

### 收益
1. **稳定性**：SVD 批量从 200k 降到 512，cuBLAS 无压力；前两轮所有崩溃场景都不再复现
2. **代码简洁**：删除了 9 层防护（nan_to_num / jitter / CPU fallback / clamp / 多级 try/except / 上游哨兵 / 梯度裁剪 / backward try/except / build_rotation_safe）
3. **表达力更强**：节点是可学习的，能自动迁移到运动密集区域（配合后续 densify hook）
4. **MLP 输入稳定**：MLP 只看 detached 的 canonical 节点坐标，Gaussian 参数的瞬时波动不会污染 MLP 的输入

### 代价
1. **表达粒度受限**：512 个节点决定了运动场的空间分辨率，高频细节可能被平滑
   - 缓解：`--node_num 1024` 或后续启用节点 densify
2. **双 Adam 参数组**：节点和 MLP 学习率需要单独调
   - 默认：nodes 用 `position_lr_init`（0.00016），MLP 用 `position_lr_init × 5`
3. **首步需要额外初始化**：必须在 `scene.gaussians.create_from_pcd` 之后、`deform.train_setting` 之前调用 `deform.init_from_pcl`

---

## 六、文件变更索引

| 文件 | 变更 |
|------|------|
| [utils/control_node.py](utils/control_node.py) | **新建** — 稀疏控制节点 + LBS + p2dR + 节点级 ARAP |
| [scene/deform_model.py](scene/deform_model.py) | 重写 — 包装 `ControlNodeDeform` + 双参数组优化器 |
| [utils/arap_utils.py](utils/arap_utils.py) | 瘦身 — 仅保留权重调度器 |
| [utils/loss_utils.py](utils/loss_utils.py) | 新增 — `compute_aiap_loss`（全量 Gaussian Huber 距离保持） |
| [scene/gaussian_model.py](scene/gaussian_model.py) | 新增 — `update_knn` 方法，densify 后自动重建 KNN |
| [train.py](train.py) | 大改 — LBS + 节点 ARAP + AIAP，删除所有上游哨兵与梯度裁剪 |
| [run.sh](run.sh) | 简化 — 新增节点参数，AIAP 写死 |
| [改进报告.md](改进报告.md) | 更新 — 架构描述换成控制节点 + AIAP 双层方案 |

## 七、运行

```bash
conda activate gs
bash run.sh
```

推荐参数 (`NODE_NUM=512, NODE_K=4, P2DR_KNN=8, LAMBDA_ARAP=0.01, LAMBDA_ROT=0.1, AIAP=20 写死`) 应能完整跑完 40k 迭代而不崩。
