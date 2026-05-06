# SVD 路线踩坑记录：从 SC-GS 原论文方法到 d_rotation 方案的转变

## 一、背景与初始设计

### 1.1 SC-GS 论文的理论依据

参考《SC-GS: Sparse-Controlled Gaussian Splatting for Editable Dynamic Scenes》，ARAP 的标准数学推导：

对每个点 $p_i$ 及其邻域 $\{p_k\}$，在形变前后存在一个局部最优刚体旋转 $\hat{R}_i$：

$$\hat{R}_i = \arg\min_{R \in SO(3)} \sum_{k \in N(i)} || (p_i^{can} - p_k^{can}) - R(p_i^{def} - p_k^{def}) ||^2$$

通过 SVD 求解：
1. 构造 cross-covariance 矩阵 $H_i = \sum_k e_k^{can} (e_k^{def})^T$
2. SVD 分解：$H_i = U_i \Sigma_i V_i^T$
3. 最优旋转：$\hat{R}_i = V_i U_i^T$，当 $\det(V U^T) < 0$ 时翻转 $V$ 的最后一列

ARAP 损失：
$$\mathcal{L}_{rot} = \sum_i \sum_k || e_k^{def} - \hat{R}_i e_k^{can} ||^2$$

### 1.2 初始实现（数学上正确）

[utils/arap_utils.py](utils/arap_utils.py) 最初版本完全按论文实现：

```python
H = torch.bmm(source_edges.transpose(1, 2), target_edges)  # [N, 3, 3]
U, S, Vh = torch.linalg.svd(H)
V = Vh.transpose(-1, -2)
det = torch.det(torch.bmm(V, U.transpose(-1, -2)))
V_corrected[:, :, -1] *= det.sign().unsqueeze(-1)
R = torch.bmm(V_corrected, U.transpose(-1, -2))
```

单元测试（随机点云）全部通过。但实际训练时连续崩溃。

---

## 二、四轮踩坑历程

### Bug 1：SVD 不收敛（第 8300 步崩溃）

**报错：**
```
torch._C._LinAlgError: linalg.svd: (Batch element 0): The algorithm failed to converge
because the input matrix is ill-conditioned or has too many repeated singular values
(error code: 1761557472).
```

**分析：**
- Densification 过程产生重复/近似重复的 Gaussian 点
- 这些点的邻域边向量几乎共线 → cross-covariance 矩阵 H 奇异
- cuSOLVER 的 batched SVD 在病态矩阵上不收敛

**尝试修复：**
1. 对 H 矩阵加对角 jitter：`H = H + 1e-6 * I`（改善条件数）
2. CUDA SVD 失败时回退到 CPU LAPACK（更稳健）
3. 最终结果用 `torch.isfinite` 检测并用单位矩阵兜底

**结果：** 看似修好了，但又出现下一个 bug。

### Bug 2：LAPACK "illegal value"（第 7000 步崩溃）

**报错：**
```
RuntimeError: false INTERNAL ASSERT FAILED: linalg.svd: (Batch element 0):
Argument 699866208 has illegal value.
```

**分析：**
- 这次不是 `_LinAlgError` 而是 `RuntimeError`——原 try/except 没拦住
- "illegal value" 通常由 NaN/Inf 输入引发：LAPACK 在参数校验阶段就拒绝
- deform 网络偶发输出 NaN（尤其 densification 后）

**尝试修复：**
1. `nan_to_num` 清洗输入（NaN/Inf → 0）
2. 识别退化邻域（边向量范数 < 1e-6）直接跳过
3. jitter 从 1e-6 加强到 1e-4
4. 异常捕获扩展为 `(torch._C._LinAlgError, RuntimeError)`

**结果：** 再次被下一个 bug 拦下。

### Bug 3：cuBLAS bmm 崩溃（第 8000 步）

**报错：**
```
RuntimeError: CUDA error: CUBLAS_STATUS_EXECUTION_FAILED when calling
`cublasSgemmStridedBatched(handle, opa, opb, m, n, k, &alpha, a, lda, stridea,
b, ldb, strideb, &beta, c, ldc, stridec, num_batches)`
```

**分析：**
- **崩溃点不在 SVD，而在 SVD 之前的 `bmm(source.transpose, target)`**
- 极端数值（|x| > 1e10）导致 cuBLAS 整数溢出或数值溢出
- 这是 CUDA kernel 层的错误，不是 Python 层
- 防护思路需要前移到 "不要让极端值进入 bmm"

**尝试修复：**
1. 输入层 `clamp(-100, 100)` 限制数值幅度
2. 顶层 `compute_arap_loss` 加 try/except，失败时旋转损失置零（退化为纯距离约束）

**结果：** 前向成功早退，但——

### Bug 4：backward 中 cublasSgemm 崩溃（第 8000 步）

**报错：**
```
Traceback (most recent call last):
  File "train.py", line 139, in training
    loss.backward()
RuntimeError: CUDA error: CUBLAS_STATUS_EXECUTION_FAILED when calling
`cublasSgemm(handle, opa, opb, m, n, k, &alpha, a, lda, b, ldb, &beta, c, ldc)`
```

**分析（关键洞察）：**
- 日志里明明看到了 `[ARAP] Rotation loss failed (RuntimeError), skipping`——前向 try/except 起作用了
- 但 `loss.backward()` 仍崩溃——说明 `distance_loss` 自己已经是 `inf`
- `distance_loss = ((deform_dist - canon_dist) ** 2).mean()` 在 `d_xyz` 含极端值时输出 inf
- **inf 在前向能计算完，但反向传播时 cuBLAS 的 gemm 无法处理，底层直接崩溃**
- **这类 CUDA kernel 错误无法通过 Python try/except 拦截！**

**尝试修复：**
- 前向添加"输入哨兵"：进入计算前检测 `xyz_deformed`，若含 NaN/Inf 或 |x| > 1e4，**整个 ARAP 损失返回零**
- 绝不让污染的数值进入计算图

**结果：** 仍然 backward 崩溃。

### Bug 5：反复 backward 崩溃，决定放弃 SVD 路线

**分析：**
- SVD 路线涉及的 cross-covariance `bmm` 对极端 d_xyz 极度敏感
- 即使输入哨兵拦住了，计算图中其他路径也可能间接触发 cuBLAS 失败
- 多层防护已经让代码臃肿（clamp、nan_to_num、jitter、多级 try/except、前向哨兵），但核心数值风险没有消除
- **结论：需要换一种数学上等价但数值上更温和的方案**

---

## 三、转向 d_rotation 方案

### 3.1 动机

关键观察：**deform 网络本身就为每个 Gaussian 输出了 `d_rotation`**（四元数增量），这正是该点"旋转了多少"的预测。

原 SVD 方案是"给定形变，反推最优旋转"；新方案是"把网络预测的旋转当作局部旋转，约束它与几何邻域的形变一致"。

数学上：
- SVD：$R^{opt}_i = \arg\min_R \sum_k || e_k^{can} - R e_k^{def} ||^2$（从数据拟合 R）
- d_rotation：$R^{delta}_i = R(q^{can}_i + d\_rot_i) \cdot R(q^{can}_i)^T$（网络预测 R）

两者都是"局部旋转"，但来源不同。

### 3.2 实现

```python
R_can = build_rotation(base_rotation)      # [N, 3, 3]
q_def = base_rotation + d_rotation
R_def = build_rotation(q_def)              # build_rotation 内部归一化
R_delta = torch.bmm(R_def, R_can.transpose(1, 2))
predicted_edges = torch.einsum('nij,nkj->nki', R_delta, canon_edges)
residual = deform_edges - predicted_edges
rotation_loss = (residual ** 2).sum(dim=-1).mean()
```

- 复用 `utils/general_utils.py:130` 的 `build_rotation`（已有，且内部已做归一化）
- 只有固定形状的 `bmm` 和 `einsum`，无 cross-covariance，无 SVD

### 3.3 两种方案对比

| 维度 | SVD 方案 | d_rotation 方案 |
|------|----------|-----------------|
| **数值稳定性** | 极差（本次未能跑完 40k 迭代） | 稳定（200 次压力测试通过） |
| **CUDA 失败模式** | SVD 不收敛、LAPACK illegal value、cuBLAS overflow | 无（仅需输入哨兵） |
| **代码复杂度** | 7 层防护（clamp/nan_to_num/jitter/异常捕获/哨兵/CPU 回退/兜底） | 1 层防护（输入哨兵） |
| **旋转来源** | SVD argmin（从数据求解） | 网络预测（主动监督） |
| **梯度回传路径** | 仅 `d_xyz` | `d_xyz` + `d_rotation` |
| **对 deform 网络** | 被动拟合（SVD 结果 detach） | 主动约束（监督 rotation 分支） |
| **理论等价性** | SVD 是数学最优 | d_rotation 是"网络想做的旋转"，不一定是最优 |
| **实验完成度** | ❌ 全部崩溃 | ✅ 预期可完整训练 |

### 3.4 d_rotation 方案的额外优势：副作用监督

旋转损失的梯度**同时回传到 `d_xyz` 和 `d_rotation`**：
- 对 `d_xyz`：常规的刚性约束
- 对 `d_rotation`：监督 Gaussian 朝向与其几何邻域旋转一致

这是 SVD 方案没有的——因为 SVD 中 $R^{opt}$ 是从数据算出来的，不与 deform 网络参数直接关联（通常还要 `torch.no_grad()` 包裹）。

3DGS 的渲染需要椭球朝向正确，这个副作用监督可能进一步提升渲染质量。

---

## 四、对实验完成度的影响

### 4.1 原计划实验（基于 SVD 方案）

改进报告里列了 8 组实验（baseline、纯距离、完整 ARAP、强旋转、高权重、双向梯度、不同 K、无衰减）。**全部在 7000~8300 步之间崩溃，未能得到任何有效数据。**

### 4.2 新方案实验（基于 d_rotation）

相同 8 组实验配置不变，只是 `compute_arap_loss` 内部实现替换。`lambda_rot=0` 时两方案完全等价（退化为纯距离约束）。

预期：
- 训练可完整跑完 40k 迭代
- `lambda_rot > 0` 时能对比 d_rotation 路径带来的额外几何约束效果
- 可观察到 d_rotation 梯度对 deform 网络的影响（旋转预测是否更"合理"）

### 4.3 理论局限性的提醒

d_rotation 方案约束的是"网络预测的旋转能否解释邻域形变"，而非"最优旋转是否合理"。这意味着：
- 若网络已学到与几何不一致的旋转（例如平移用旋转伪装），约束会引导它更合理
- 若网络未学到足够的旋转信息（例如 Gaussian 朝向不重要的简单场景），约束强度会被摊薄

但考虑到 SVD 路线根本跑不通，d_rotation 方案是**唯一能完成实验的路径**。

---

## 五、经验教训

1. **数学等价不等于数值等价**：SC-GS 的 SVD 公式在纸上完美，但 PyTorch 的 cuBLAS/cuSOLVER 对病态输入的鲁棒性有限，尤其在 densification 等结构变化场景下。

2. **CUDA kernel 错误无法用 Python try/except 拦截**：当错误发生在底层 kernel launch 阶段（`CUBLAS_STATUS_EXECUTION_FAILED`），Python 层的异常处理已经晚了。防护必须前移到输入阶段。

3. **反向传播是另一个战场**：前向成功不代表反向成功。`distance_loss=inf` 能在前向正常 reduce 到标量，但反向的 `cublasSgemm` 会直接崩溃。

4. **利用已有网络输出**：deform 网络已经预测了 d_rotation，这是免费的旋转信息。重新用 SVD 从零求解是"白白浪费网络能力 + 引入数值风险"的双输选择。

5. **换思路比堆防护更有效**：四轮修复每次都想"再加一层防御"，总是被下一个 bug 推翻。最终切换到 d_rotation 后，代码反而更简洁，问题也消失了。

---

## 六、代码变更索引

| 文件 | 变更 |
|------|------|
| [utils/arap_utils.py](utils/arap_utils.py) | 删除 `compute_optimal_rotation`；重写 `compute_arap_loss` 为 d_rotation 方案 |
| [train.py](train.py) | `compute_arap_loss` 调用新增 `gaussians.get_rotation, d_rotation` 两个参数 |
| [改进报告.md](改进报告.md) | 3.3 节算法原理、9.3 节数值稳定性同步更新 |

---

## 七、后记：d_rotation 方案也没跑完，最终改走 SC-GS 稀疏控制节点

d_rotation 方案把计算图里的 SVD 去掉了，但 **对每个 Gaussian 做 KNN + 旋转矩阵构造** 这件事本身仍然没变：

- 数十万 Gaussian × 每 iter 跑 `build_rotation` + `bmm`
- densification 后 Gaussian 位置瞬时抖动，`xyz_deformed` 仍会偶发出现极端值
- 即便加了上游 `is_deform_output_safe` 哨兵 + `build_rotation_safe` + 梯度裁剪 + ARAP warmup，仍在 5000~8000 步异步崩溃

**根本症结在规模**：cuBLAS / cuSOLVER 对"大批量 × 病态输入"的组合容错极差。

**最终改走 SC-GS 路线**：只对 ~512 个 **稀疏控制节点** 做 KNN + SVD，每个 Gaussian 通过 LBS 从邻近节点插值得到形变。详见 [SC-GS改造记录.md](SC-GS改造记录.md)。

**对 SVD 的平反**：SVD 本身是可行的，真正的问题是我们求的点太多了。把 SVD 批量从 200k 降到 512，cuBLAS 就不会崩——SC-GS 的 `p2dR` 实测稳定。

