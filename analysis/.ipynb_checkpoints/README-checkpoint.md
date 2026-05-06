# Analysis 文件夹说明文档

本文件夹包含三组分析脚本及其输出结果，用于对比 **baseline_hook**（无 AIAP 约束）与
**hook_aiap_mse_w1.0_no_detach**（最优 AIAP 配置）两个实验在以下三个维度的差异：

1. 深度图质量（漂浮点检测）
2. 点云几何属性（拉伸、体积、离群点）
3. Deformation 场行为（位移幅度、局部一致性）

---

## 目录结构

```
analysis/
├── README.md                        ← 本文档
├── depth_comparison.py              ← 深度图分析脚本
├── pointcloud_comparison.py         ← 点云分析脚本
├── deform_analysis.py               ← Deformation 分析脚本
├── depth_results/                   ← 深度图分析输出
│   ├── depth_stats.png
│   ├── frame_00010_comparison.png
│   ├── frame_00012_comparison.png
│   ├── frame_00014_comparison.png
│   └── frame_00018_comparison.png
├── pointcloud_results/              ← 点云分析输出
│   └── pointcloud_analysis.png
└── deform_results/                  ← Deformation 分析输出
    ├── displacement_stats.png
    ├── displacement_histograms.png
    ├── local_consistency.png
    ├── summary_grid.png
    └── analysis_report.txt
```

---

## 基础概念说明

### p95 / p99 是什么？

p95 和 p99 是**百分位数（percentile）**，是统计学中描述数据分布尾部的标准工具。

- **p95（第95百分位数）**：将所有数值从小到大排列后，第 95% 位置的值。
  即：有 95% 的数据小于这个值，只有 5% 的数据超过它。
- **p99（第99百分位数）**：类似，只有 1% 的数据超过它。

**为什么不用最大值（max）？**
最大值极易受单个异常点影响，一个孤立的"飞出去"的 Gaussian 就能让 max 变得很大，
掩盖整体规律。p95/p99 更稳健，能反映"极端但有代表性"的情况。

**在本分析中的含义：**
- `mag_p95 = 0.48` 表示：95% 的 Gaussian 位移幅度小于 0.48，只有 5% 超过它。
- p99 比 p95 更大，代表更极端的少数 Gaussian 的行为。
- 如果 AIAP 的 p99 低于 baseline，说明 AIAP 抑制了那些"跑偏最严重"的 Gaussian。

---

## 一、depth_comparison.py — 深度图分析脚本

### 脚本功能

从两个实验的测试集渲染结果中读取深度图（`test/ours_40000/depth/`），
计算每帧的**局部深度方差**作为漂浮点指标，并对最差的 4 帧生成逐帧对比图。

### 命名原因

`depth_comparison.py`：depth = 深度图，comparison = 对比，直接描述脚本的核心操作。

### 核心指标

**floating_point_score（漂浮点得分）**

计算方式：对深度图做 15×15 像素的局部窗口，计算每个像素与其邻域均值的方差。
公式：`local_var = E[depth²] - E[depth]²`（在 15×15 窗口内）

物理含义：如果一个像素的深度值与周围像素差异很大（比如背景中突然出现一个近处的
孤立点），局部方差就会很高。这正是漂浮点的特征——它们在深度图上表现为孤立的
异常深度斑点。

**depth_range（深度范围）**

计算方式：`max(depth) - min(depth)`，即每帧深度图的动态范围。

物理含义：如果场景中存在极远处的漂浮点，深度范围会异常大。
本实验中两者均为 1.0（uint8 归一化后的最大值），说明深度图被归一化到了 [0,1]，
这个指标在此场景下失去了区分能力。

---

### depth_results/ 输出文件详解

#### `depth_stats.png`

**内容：** 两张折线图，横轴为帧编号（0-19），纵轴分别为：
- 上图：每帧的 floating_point_score（局部深度方差均值）
- 下图：每帧的 depth_range（深度动态范围）

**如何读图：**
- 蓝色圆点线 = baseline，红色方块线 = AIAP
- 上图中曲线越低说明漂浮点越少
- 帧 10、12、14、18 的得分明显高于其他帧，说明这些帧的深度不连续性更强

**原因分析：**
帧 10、12、14、18 对应 hook 场景中运动幅度较大的时刻（hook 做大幅度摆动），
运动边缘处的 Gaussian 深度不连续性天然更高，与 AIAP 是否开启关系不大。
两条曲线几乎重合，说明深度图层面的漂浮点问题在此场景中不显著，
或者深度图的 uint8 精度（256级）不足以区分细微差异。

---

#### `frame_XXXXX_comparison.png`（共 4 张）

文件名中的 `XXXXX` 是帧编号（00010、00012、00014、00018），
即 floating_point_score 最高的 4 帧（最难渲染的帧）。

**内容：** 每张图为 2 行 × 4 列的对比面板：

| 位置 | 内容 | 说明 |
|------|------|------|
| 第1行第1列 | GT（Ground Truth） | 真实图像，评判标准 |
| 第1行第2列 | Baseline 渲染结果 | 无 AIAP 的渲染 |
| 第1行第3列 | AIAP 渲染结果 | 有 AIAP 的渲染 |
| 第1行第4列 | Baseline 渲染误差 ×4 | `|render - GT|` 放大4倍，亮处=误差大 |
| 第2行第1列 | Baseline 深度图 | plasma 色图，亮黄=近，深紫=远 |
| 第2行第2列 | AIAP 深度图 | 同上 |
| 第2行第3列 | 深度差异图 | `|depth_base - depth_aiap|`，hot 色图，亮=差异大 |
| 第2行第4列 | 漂浮点得分差异图 | `fp_score_base - fp_score_aiap`，蓝色区域=AIAP 更好 |

**如何读图：**
- 渲染误差图（第1行第4列）中亮白色区域是两个方法都难以重建的区域
- 深度差异图（第2行第3列）中亮色区域说明两个方法对该区域的深度估计不同
- 漂浮点差异图（第2行第4列）中蓝色=AIAP 局部深度更平滑，红色=baseline 更好

**命名原因：**
`frame_00010_comparison.png` = 第 10 帧的对比图，按帧编号命名便于与渲染结果目录中的
`00010.png` 直接对应。

---

## 二、pointcloud_comparison.py — 点云分析脚本

### 脚本功能

读取两个实验在 iteration 40000 保存的 canonical space 点云（`point_cloud/iteration_40000/point_cloud.ply`），
分析 Gaussian 的几何属性：形状拉伸程度、体积分布、透明度分布、空间离群点。

### 命名原因

`pointcloud_comparison.py`：pointcloud = 点云（3D Gaussian 的空间分布），
comparison = 对比。

### 核心指标

**Stretch Ratio（拉伸比）**

计算方式：每个 Gaussian 有三个轴长（scale_0, scale_1, scale_2，存储为对数值，
需要 `exp()` 还原）。拉伸比 = `max(scale) / min(scale)`。

物理含义：
- 拉伸比 = 1：完美球形 Gaussian，各向同性
- 拉伸比 = 5：最长轴是最短轴的 5 倍，像一个椭球
- 拉伸比 = 1000：极度拉伸，像一根针或一张薄片，通常是异常的

**为什么高拉伸比是问题？**
在动态场景中，如果一个 Gaussian 被极度拉伸，说明它在试图用一个"薄片"覆盖一大片
区域，这往往是 deformation 不合理的结果——它被拉向了不该去的地方，
或者在 canonical space 中就已经是异常形状。

**Gaussian Volume（体积）**

计算方式：`scale_0 × scale_1 × scale_2`（三轴长之积，正比于椭球体积）。

物理含义：体积极大的 Gaussian 可能是漂浮点——它们用一个巨大的半透明椭球覆盖
大片空间来"凑"出正确的颜色，而不是精确地表示一个表面点。

**KNN Distance（K近邻距离）**

计算方式：对每个 Gaussian，找到其在 canonical space 中最近的 20 个邻居，
计算到这 20 个邻居的平均距离。

物理含义：
- 距离小：该 Gaussian 周围有很多邻居，处于密集区域（物体表面）
- 距离大：该 Gaussian 孤立存在，远离其他点，是漂浮点的典型特征

**Outlier（离群点）**

判定标准：如果一个 Gaussian 的 KNN 平均距离超过全局均值 + 2×标准差，则判定为离群点。
这是统计离群点检测（Statistical Outlier Removal）的标准方法，也是 Open3D 的默认算法。

**Opacity（透明度）**

存储方式：PLY 文件中存储的是 logit 值，需要 `sigmoid()` 还原到 [0,1]。

物理含义：
- 透明度接近 1：不透明，是真实表面的一部分
- 透明度 < 0.1：几乎透明，这类 Gaussian 通常是训练过程中产生的"幽灵点"，
  它们对渲染贡献极小，但占用内存，有时会在运动时产生轻微的漂浮感

---

### pointcloud_results/ 输出文件详解

#### `pointcloud_analysis.png`

**内容：** 2 行 × 3 列的分析面板：

| 位置 | 内容 | 如何读 |
|------|------|--------|
| 第1行第1列 | Stretch Ratio 分布直方图（截断到20） | 峰值越靠左越好；右侧长尾=极端拉伸的 Gaussian |
| 第1行第2列 | Gaussian 体积分布（log10 坐标） | 分布越集中越好；右侧尾部=异常大体积 |
| 第1行第3列 | 透明度分布直方图 | 左侧峰（低透明度）越小越好 |
| 第2行第1列 | KNN 平均距离分布 | 右侧尾部=孤立漂浮点 |
| 第2行第2列 | Baseline 点云俯视图（XY平面），红点=离群点 | 红点越少越好，越集中在物体边缘越正常 |
| 第2行第3列 | AIAP 点云俯视图（XY平面），深红点=离群点 | 同上 |

**关键发现解读：**

Stretch Ratio 直方图中，AIAP（红色）的分布峰值与 baseline（蓝色）几乎重合，
但右侧尾部（高拉伸区域）AIAP 略低。结合数值结果（p99: 9581 vs 12133），
说明 AIAP 减少了最极端的拉伸案例，但对中等拉伸影响不大。

**为什么 stretch ratio 的均值高达 2662？**
这是因为少数极度拉伸的 Gaussian（针状、片状）将均值拉得很高。
中位数（4.0）才是更有代表性的值，说明大多数 Gaussian 的拉伸比只有 4 倍，
是合理的椭球形状。均值被极端值主导，这正是为什么要看 p95/p99 而不是均值。

**命名原因：**
`pointcloud_analysis.png`：pointcloud = 点云，analysis = 分析，
单一文件包含所有点云相关指标，故不加具体指标名。

---

## 三、deform_analysis.py — Deformation 分析脚本

### 脚本功能

加载两个实验训练完成的 DeformModel（`deform/iteration_40000/deform.pth`），
在 20 个均匀采样的时间步 t ∈ [0,1] 上，将 canonical space 点云输入 deform 网络，
得到每个 Gaussian 的位移向量 d_xyz，然后分析位移的幅度分布和局部一致性。

### 命名原因

`deform_analysis.py`：deform = deformation（形变场），analysis = 分析。
与前两个脚本的 `_comparison` 后缀不同，这里用 `_analysis` 是因为分析维度更多，
不只是简单的 A vs B 对比，还包括时序分析和空间分布分析。

### 核心概念

**时间步 t**

D-NeRF / Deformable 3DGS 的 deform 网络以 (xyz, t) 为输入，输出位移 (d_xyz, d_rot, d_scale)。
t=0 和 t=1 是序列的两端，t=0.5 是中间时刻。
本脚本在 [0,1] 上均匀采样 20 个时间步，覆盖整个运动过程。

**位移幅度 ||d_xyz||**

计算方式：`np.linalg.norm(d_xyz, axis=1)`，即每个 Gaussian 的三维位移向量的 L2 范数。

物理含义：该 Gaussian 在时刻 t 相对于 canonical space 的移动距离。
- 幅度大：该 Gaussian 运动剧烈
- 幅度异常大（远超邻居）：该 Gaussian 可能发生了不合理的 deformation，
  被"甩"到了不该去的地方

**Local Consistency（局部一致性）**

计算方式：
1. 在 canonical space 中用 KNN（k=6）找到每个 Gaussian 的 6 个最近邻
2. 计算该 Gaussian 与其 6 个邻居的位移幅度的标准差

公式：`lc_i = std(||d_xyz_j|| for j in neighbors(i))`

物理含义：
- lc 小：该 Gaussian 与邻居的运动幅度相近，局部运动一致（刚体运动的特征）
- lc 大：该 Gaussian 与邻居运动差异大，局部发生了"撕裂"或"拉伸"

**为什么用 canonical space 的 KNN？**
AIAP 约束本身就是在 canonical space 中定义邻域关系的（训练时固定 KNN 索引），
所以用 canonical space 的邻域来评估局部一致性，与 AIAP 的约束目标完全对应。

---

### deform_results/ 输出文件详解

#### `displacement_stats.png`

**内容：** 2 行 × 2 列，4 个子图，横轴均为时间步 t：

| 位置 | 指标 | 含义 |
|------|------|------|
| 左上 | Mean Displacement Magnitude | 所有 Gaussian 位移幅度的均值，反映整体运动强度 |
| 右上 | Extreme Displacement (p95/p99) | 位移最大的 5%/1% Gaussian 的幅度，反映异常运动 |
| 左下 | Displacement Std | 位移幅度的标准差，反映运动的均匀程度 |
| 右下 | Local Consistency | 邻域位移标准差的均值，反映局部刚性 |

**如何读图：**
- 所有子图中，蓝色=baseline，红色=AIAP
- 左上图：两条曲线都呈 U 形（t=0 和 t=1 位移大，t≈0.5 位移小），
  说明 hook 在序列两端偏离 canonical space 最远，中间时刻最接近 canonical space
- 右上图：p99 曲线在 t<0.47 时 AIAP（红）低于 baseline（蓝），
  说明 AIAP 在运动剧烈阶段抑制了极端位移
- 右下图：AIAP 的 local consistency 曲线在大多数时间步低于 baseline，
  说明 AIAP 让邻域 Gaussian 运动更协调

**原因分析（U 形曲线）：**
D-NeRF 数据集的 hook 序列是一个钩子做周期性摆动。canonical space 通常对应
某个"中间"姿态（训练时随机采样，但统计上接近均值姿态）。
t=0 和 t=1 是摆动的两个极端位置，距离 canonical space 最远，所以位移最大。
t≈0.5 是摆动的中间位置，最接近 canonical space，位移最小。

---

#### `displacement_histograms.png`

**内容：** 1 行 × 5 列，分别对应 t=0, 0.26, 0.53, 0.79, 1.0 五个关键时间步的
位移幅度分布直方图。

每个子图中：
- 蓝色直方图 = baseline 的位移分布
- 红色直方图 = AIAP 的位移分布
- 虚线 = 各自的均值
- 横轴截断到 p99，避免极端值压缩主体分布

**如何读图：**
- t=0 和 t=1.0（两端）：分布宽，右侧有长尾，说明部分 Gaussian 位移很大
- t=0.53（中间）：分布窄，集中在小值附近，说明大多数 Gaussian 几乎不动
- AIAP 在 t=0 时分布峰值略靠左（位移更小），在 t=0.53 时略靠右（位移略大），
  与 displacement_stats.png 的时序分析一致

**命名原因：**
`displacement_histograms.png`：displacement = 位移，histograms = 直方图（复数，
因为包含多个时间步），直接描述图表类型。

---

#### `local_consistency.png`

**内容：** 1 行 × 3 列，在 t=0.53（运动中间时刻）的局部一致性分析：

| 位置 | 内容 | 说明 |
|------|------|------|
| 左 | Baseline 点云俯视图，颜色=lc 值 | hot_r 色图：深色=lc 小（好），亮色=lc 大（差） |
| 中 | AIAP 点云俯视图，颜色=lc 值 | 同上，与左图用相同色彩范围（vmax=p95） |
| 右 | lc 分布直方图（两者叠加） | 峰值越靠左越好 |

**如何读图：**
- 左右两图中，亮色（高 lc）区域对应局部运动不一致的 Gaussian，
  通常集中在物体边缘或运动剧烈的区域
- 右图中 AIAP（红）的峰值应略靠左，说明整体局部一致性更好
- 两图的色彩范围相同（均截断到两者 p95 的最大值），可以直接比较亮度

**命名原因：**
`local_consistency.png`：local = 局部，consistency = 一致性，
直接对应脚本中 `local_consistency()` 函数计算的指标。

---

#### `summary_grid.png`

**内容：** 将 `displacement_stats.png`、`displacement_histograms.png`、
`local_consistency.png` 三张图垂直拼接成一张大图。

**用途：** 一张图包含所有 deformation 分析结果，方便截图放入论文或报告，
无需分别打开三个文件。

**命名原因：**
`summary_grid.png`：summary = 汇总，grid = 网格排列，
表示这是多张子图拼接成的汇总图。

---

#### `analysis_report.txt`

**内容：** 纯文本格式的数值汇总表，包含所有 20 个时间步的完整数据：

```
t | base_mean base_std base_p95 base_p99 | aiap_mean aiap_std aiap_p95 aiap_p99 | base_lc aiap_lc
```

每列含义：
- `t`：时间步，从 0.00 到 1.00
- `base_mean` / `aiap_mean`：该时间步所有 Gaussian 位移幅度的均值
- `base_std` / `aiap_std`：位移幅度的标准差（越小=运动越均匀）
- `base_p95` / `aiap_p95`：位移幅度的第 95 百分位数（越小=极端运动越少）
- `base_p99` / `aiap_p99`：位移幅度的第 99 百分位数（越小=最极端运动越少）
- `base_lc` / `aiap_lc`：局部一致性均值（越小=邻域运动越协调）

文件末尾有跨所有时间步的平均值汇总，方便一眼看出整体差异。

**命名原因：**
`analysis_report.txt`：analysis = 分析，report = 报告，
txt 格式便于直接在终端 `cat` 查看，无需图形界面。

---

## 总结：各指标与 AIAP 效果的对应关系

| 指标 | 来源文件 | AIAP 改善了吗？ | 原因 |
|------|----------|----------------|------|
| floating_point_score | depth_stats.png | 基本没有（±1-2%） | 深度图精度不足，且此场景漂浮点本就不严重 |
| stretch ratio p99 | pointcloud_analysis.png | 是（-21%） | AIAP 直接约束邻域距离保持，抑制了极端拉伸 |
| KNN 离群点比例 | pointcloud_analysis.png | 否（4.33% vs 4.41%） | AIAP 约束形变，不约束 densification，漂浮点在 canonical space 就已存在 |
| 位移 p99（t<0.47） | displacement_stats.png | 是（前半段降低） | AIAP 惩罚大位移导致的邻域距离变化，间接压制极端位移 |
| local consistency | displacement_stats.png | 是（-6.7%） | 这是 AIAP 的直接优化目标，邻域 Gaussian 运动更协调 |
| 位移 std | displacement_stats.png | 否（略增） | AIAP 约束局部，不约束全局，全局位移方差略增是正常的 |
