# Deformable 3D Gaussians - Baseline实验报告

**实验日期**: 2026年5月4日  
**实验目的**: 评估Deformable 3D Gaussians方法在三个动态场景数据集上的性能表现

---

## 目录

1. [实验概述](#实验概述)
2. [数据集介绍](#数据集介绍)
3. [实验配置](#实验配置)
4. [训练日志与数据](#训练日志与数据)
5. [渲染结果与评估](#渲染结果与评估)
6. [分析脚本说明](#分析脚本说明)
7. [结果分析与讨论](#结果分析与讨论)
8. [结论](#结论)

---

## 实验概述

本实验在三个动态人体场景数据集上训练了Deformable 3D Gaussians模型，评估了模型在不同场景下的重建质量、训练效率和渲染性能。实验采用统一的训练配置（40000次迭代），并记录了完整的训练过程、显存占用和渲染性能指标。

---

## 数据集介绍

本实验使用了三个动态人体场景数据集：

### 1. **standup** 
- 场景描述：人物从坐姿站起的动作序列
- 训练视角：150帧
- 测试视角：20帧
- 场景复杂度：中等

### 2. **jumpingjacks**
- 场景描述：人物做开合跳动作的序列
- 训练视角：200帧
- 测试视角：20帧
- 场景复杂度：中等（动作幅度较大）

### 3. **hook**
- 场景描述：人物做勾拳动作的序列
- 训练视角：100帧
- 测试视角：20帧
- 场景复杂度：较高（快速运动）

---

## 实验配置

### 硬件环境
- GPU: NVIDIA GPU（显存 > 8GB）
- 操作系统: Linux 5.15.0-135-generic

### 训练参数
- 迭代次数: 40,000
- 优化器: Adam
- 数据格式: Blender格式（transforms_train.json / transforms_test.json）

---

## 训练日志与数据

### 完整实验数据汇总

#### **数据集1: standup**

**质量指标** (results.json):
- **PSNR**: 43.5603 dB
- **SSIM**: 0.9941
- **LPIPS**: 0.008470

**训练时间** (terminal_log.txt):
- Real time: 12m12.520s
- User time: 12m26.377s
- Sys time: 1m26.616s

**资源占用**:
- 峰值显存: 6471 MiB (6.32 GiB)

**渲染性能** (render_log.txt):
- 测试集渲染 FPS: 228.14
- 插值序列渲染 FPS: 218.21
- Gaussian 数量: 27,425

**训练收敛情况**:
- 最佳训练PSNR: 43.58 dB (第38000次迭代)
- 最终训练PSNR: 45.87 dB (第40000次迭代)

---

#### **数据集2: jumpingjacks**

**质量指标** (results.json):
- **PSNR**: 37.6172 dB
- **SSIM**: 0.9894
- **LPIPS**: 0.013896

**训练时间** (terminal_log.txt):
- Real time: 12m52.589s
- User time: 13m9.267s
- Sys time: 1m33.691s

**资源占用**:
- 峰值显存: 6973 MiB (6.81 GiB)

**渲染性能** (render_log.txt):
- 测试集渲染 FPS: 219.79
- 插值序列渲染 FPS: 206.27
- Gaussian 数量: 31,468

**训练收敛情况**:
- 最佳训练PSNR: 37.65 dB (第38000次迭代)
- 最终训练PSNR: 39.59 dB (第40000次迭代)

---

#### **数据集3: hook**

**质量指标** (results.json):
- **PSNR**: 36.8420 dB
- **SSIM**: 0.9854
- **LPIPS**: 0.016644

**训练时间** (terminal_log.txt):
- Real time: 18m37.969s
- User time: 18m48.335s
- Sys time: 1m24.538s

**资源占用**:
- 峰值显存: 5915 MiB (5.78 GiB)

**渲染性能** (render_log.txt):
- 测试集渲染 FPS: 120.99
- 插值序列渲染 FPS: 116.76
- Gaussian 数量: 60,993

**训练收敛情况**:
- 最佳训练PSNR: 36.89 dB (第39000次迭代)
- 最终训练PSNR: 41.67 dB (第40000次迭代)

---

### 数据对比表

#### 质量指标对比

| Dataset | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|---------|-------------|--------|---------|
| **standup** | **43.5603** | **0.9941** | **0.008470** |
| jumpingjacks | 37.6172 | 0.9894 | 0.013896 |
| hook | 36.8420 | 0.9854 | 0.016644 |

> ↑ 表示越高越好，↓ 表示越低越好

#### 性能指标对比

| Dataset | Training Time | Peak VRAM | Test FPS ↑ | Gaussians |
|---------|---------------|-----------|------------|-----------|
| standup | 12m12.520s | 6471 MiB | **228.14** | **27,425** |
| jumpingjacks | 12m52.589s | **6973 MiB** | 219.79 | 31,468 |
| hook | **18m37.969s** | 5915 MiB | 120.99 | **60,993** |

---

## 渲染结果与评估

### 可视化分析

为了更直观地展示实验结果，我们生成了以下可视化图表：

#### 1. 质量指标对比图
![质量指标对比](analysis_scripts/quality_metrics_comparison.png)

**图表说明**：
- 左图展示PSNR对比，standup数据集表现最优（43.56 dB）
- 中图展示SSIM对比，所有数据集均达到0.98以上，表明结构相似性良好
- 右图展示LPIPS对比，standup的感知质量最佳（0.0085）

#### 2. 性能指标对比图
![性能指标对比](analysis_scripts/performance_metrics_comparison.png)

**图表说明**：
- **训练时间**：standup和jumpingjacks训练时间相近（约12-13分钟），hook由于场景复杂度较高需要18.6分钟
- **显存占用**：jumpingjacks峰值显存最高（6.81 GiB），可能因为训练帧数最多（200帧）
- **渲染FPS**：standup和jumpingjacks的FPS均超过200，hook由于Gaussian数量多（60K+）导致FPS较低（121）
- **Gaussian数量**：hook的Gaussian数量是standup的2.2倍，反映了场景复杂度差异

#### 3. 综合性能雷达图
![综合对比雷达图](analysis_scripts/comprehensive_radar_chart.png)

**图表说明**：
- 雷达图展示了归一化后的五个维度：PSNR、SSIM、LPIPS（反转）、FPS、VRAM（反转）
- standup在质量指标和渲染效率上表现最均衡
- hook在显存效率上表现最好，但渲染速度受限于Gaussian数量

---

## 分析脚本说明

为了系统化地处理实验数据，我们开发了两个Python脚本，存放在 `analysis_scripts/` 文件夹中。

### 1. 数据提取脚本 (`extract_metrics.py`)

#### 功能描述
该脚本自动从output文件夹中提取所有baseline实验的关键指标，包括：
- 从 `results.json` 提取PSNR、SSIM、LPIPS质量指标
- 从 `terminal_log.txt` 提取训练时间（real/user/sys time）
- 从 `vram_log.csv` 提取显存占用峰值
- 从 `render_log.txt` 提取FPS和Gaussian数量

#### 设计考量
1. **模块化设计**：每个指标提取功能独立封装为函数，便于维护和扩展
2. **鲁棒性**：使用正则表达式解析日志文件，能够处理不同格式的输出
3. **数据验证**：在提取过程中检查文件是否存在，避免程序崩溃
4. **结构化输出**：将所有指标保存为JSON格式，便于后续处理

#### 核心实现

**PSNR/SSIM/LPIPS提取**：
```python
def extract_results_json(dataset_path: Path) -> Dict[str, float]:
    results_file = dataset_path / "results.json"
    with open(results_file, 'r') as f:
        data = json.load(f)
    metrics = data['ours_40000']
    return {
        'PSNR': metrics['PSNR'],
        'SSIM': metrics['SSIM'],
        'LPIPS': metrics['LPIPS']
    }
```
直接从JSON文件读取，提取第40000次迭代的评估结果。

**训练时间提取**：
```python
def extract_training_time(dataset_path: Path) -> Dict[str, str]:
    terminal_log = dataset_path / "terminal_log.txt"
    with open(terminal_log, 'r') as f:
        content = f.read()
    
    real_match = re.search(r'real\s+(\d+m[\d.]+s)', content)
    user_match = re.search(r'user\s+(\d+m[\d.]+s)', content)
    sys_match = re.search(r'sys\s+(\d+m[\d.]+s)', content)
    
    return {
        'real_time': real_match.group(1) if real_match else 'N/A',
        'user_time': user_match.group(1) if user_match else 'N/A',
        'sys_time': sys_match.group(1) if sys_match else 'N/A'
    }
```
使用正则表达式从terminal_log.txt末尾提取time命令的输出。

**显存峰值提取**：
```python
def extract_vram_peak(dataset_path: Path) -> int:
    vram_log = dataset_path / "vram_log.csv"
    max_vram = 0
    
    with open(vram_log, 'r') as f:
        reader = csv.reader(f)
        next(reader)  # 跳过表头
        for row in reader:
            if len(row) >= 2:
                vram_str = row[1].strip()
                vram_match = re.search(r'(\d+)\s*MiB', vram_str)
                if vram_match:
                    vram = int(vram_match.group(1))
                    max_vram = max(max_vram, vram)
    
    return max_vram
```
遍历CSV文件的所有行，提取并记录最大显存值。这种方法能够准确捕捉训练过程中的显存峰值。

**FPS和Gaussian数量提取**：
```python
def extract_render_stats(dataset_path: Path) -> Dict[str, Any]:
    render_log = dataset_path / "render_log.txt"
    with open(render_log, 'r') as f:
        content = f.read()
    
    fps_pattern = r'Test FPS: ([\d.]+), Num\. of GS: (\d+)'
    matches = re.findall(fps_pattern, content)
    
    if len(matches) >= 2:
        return {
            'test_fps': float(matches[0][0]),
            'test_gaussians': int(matches[0][1]),
            'interp_fps': float(matches[1][0]),
            'interp_gaussians': int(matches[1][1])
        }
```
render_log.txt中包含两组FPS数据：测试集渲染和插值序列渲染。使用`findall`提取所有匹配项，第一组对应测试集，第二组对应插值序列。

#### 输出结果
脚本生成 `extracted_metrics.json`，包含所有数据集的结构化指标数据，格式如下：
```json
{
  "baseline_standup": {
    "quality": {"PSNR": 43.56, "SSIM": 0.9941, "LPIPS": 0.00847},
    "training": {"real_time": "12m12.520s", ...},
    "vram_peak_mib": 6471,
    "rendering": {"test_fps": 228.14, "test_gaussians": 27425, ...}
  },
  ...
}
```

---

### 2. 可视化脚本 (`visualize_results.py`)

#### 功能描述
该脚本读取提取的指标数据，生成多种可视化图表和统计表格：
- 质量指标对比柱状图（PSNR、SSIM、LPIPS）
- 性能指标对比柱状图（训练时间、显存、FPS、Gaussian数量）
- 综合性能雷达图（归一化多维度对比）
- Markdown格式的统计表格

#### 设计考量
1. **多维度可视化**：使用不同类型的图表展示不同类型的数据
2. **归一化处理**：雷达图中将所有指标归一化到0-1范围，便于直观对比
3. **指标反转**：对于"越小越好"的指标（LPIPS、VRAM），在雷达图中进行反转处理
4. **高质量输出**：所有图表以300 DPI保存，适合论文和报告使用
5. **中文支持**：配置matplotlib支持中文字体，避免乱码

#### 核心实现

**质量指标可视化**：
```python
def plot_quality_metrics(metrics: dict, output_dir: Path):
    datasets = list(metrics.keys())
    dataset_names = [d.replace('baseline_', '') for d in datasets]
    
    psnr_values = [metrics[d]['quality']['PSNR'] for d in datasets]
    ssim_values = [metrics[d]['quality']['SSIM'] for d in datasets]
    lpips_values = [metrics[d]['quality']['LPIPS'] for d in datasets]
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # PSNR柱状图
    axes[0].bar(dataset_names, psnr_values, color='skyblue', edgecolor='black')
    axes[0].set_ylabel('PSNR (dB)', fontsize=12)
    axes[0].set_title('PSNR Comparison', fontsize=14, fontweight='bold')
    axes[0].grid(axis='y', alpha=0.3)
    for i, v in enumerate(psnr_values):
        axes[0].text(i, v + 0.5, f'{v:.2f}', ha='center', fontsize=10)
    
    # ... SSIM和LPIPS类似
```
使用子图布局将三个质量指标并排展示，每个柱子上方标注具体数值，便于精确比较。

**综合雷达图**：
```python
def plot_综合对比(metrics: dict, output_dir: Path):
    categories = ['PSNR', 'SSIM', 'LPIPS\n(inverted)', 'FPS', 'VRAM\n(inverted)']
    
    # 归一化处理
    norm_psnr = (psnr - min(all_psnr)) / (max(all_psnr) - min(all_psnr))
    norm_ssim = (ssim - min(all_ssim)) / (max(all_ssim) - min(all_ssim))
    norm_lpips = 1 - (lpips - min(all_lpips)) / (max(all_lpips) - min(all_lpips))  # 反转
    norm_fps = (fps - min(all_fps)) / (max(all_fps) - min(all_fps))
    norm_vram = 1 - (vram - min(all_vram)) / (max(all_vram) - min(all_vram))  # 反转
    
    values = [norm_psnr, norm_ssim, norm_lpips, norm_fps, norm_vram]
    
    ax.plot(angles, values, 'o-', linewidth=2, label=dataset_names[idx])
    ax.fill(angles, values, alpha=0.15)
```
雷达图的关键在于归一化处理。对于LPIPS和VRAM这类"越小越好"的指标，使用 `1 - normalized_value` 进行反转，使得所有维度都是"越大越好"，便于直观理解。

#### 输出结果
- `quality_metrics_comparison.png`：质量指标对比图
- `performance_metrics_comparison.png`：性能指标对比图
- `comprehensive_radar_chart.png`：综合雷达图
- `statistics_table.md`：Markdown格式的统计表格

---

### 脚本使用方法

```bash
# 1. 提取数据
python3 analysis_scripts/extract_metrics.py

# 2. 生成可视化
python3 analysis_scripts/visualize_results.py
```

脚本会自动读取 `output/` 文件夹中的实验数据，生成所有图表和表格。

---

## 结果分析与讨论

### 1. 质量指标分析

#### PSNR分析
- **standup** 达到了最高的PSNR（43.56 dB），表明重建质量最好
- **jumpingjacks** 和 **hook** 的PSNR相对较低（37.62 dB和36.84 dB）
- 可能原因：
  - standup的动作幅度较小，场景变化相对平缓，更容易建模
  - jumpingjacks和hook包含更快速和复杂的运动，增加了重建难度

#### SSIM分析
- 所有数据集的SSIM均超过0.985，表明结构相似性良好
- standup的SSIM最高（0.9941），接近完美重建
- SSIM的差异相对较小，说明模型在保持结构一致性方面表现稳定

#### LPIPS分析
- LPIPS衡量感知质量，standup表现最优（0.0085）
- hook的LPIPS最高（0.0166），但仍在可接受范围内
- LPIPS与PSNR的趋势一致，验证了质量评估的可靠性

### 2. 训练效率分析

#### 训练时间
- standup和jumpingjacks的训练时间相近（12-13分钟）
- hook的训练时间显著更长（18.6分钟），增加了约50%
- 分析：
  - hook的训练帧数较少（100帧），但训练时间最长
  - 可能原因是场景复杂度高，需要更多的Gaussian来表示快速运动
  - 更多的Gaussian导致每次迭代的计算量增加

#### 显存占用
- jumpingjacks的峰值显存最高（6.81 GiB）
- standup次之（6.32 GiB），hook最低（5.78 GiB）
- 分析：
  - 显存占用与训练帧数相关：jumpingjacks有200帧训练数据
  - hook虽然Gaussian数量最多，但训练帧数少（100帧），因此显存占用反而最低
  - 这表明显存瓶颈主要在于训练数据的加载，而非Gaussian数量

### 3. 渲染性能分析

#### FPS分析
- standup和jumpingjacks的FPS均超过200（228.14和219.79）
- hook的FPS显著较低（120.99），约为其他数据集的一半
- 分析：
  - FPS与Gaussian数量呈反比关系
  - hook的Gaussian数量（60,993）是standup（27,425）的2.2倍
  - 这验证了3D Gaussian Splatting的渲染复杂度与Gaussian数量线性相关

#### Gaussian数量分析
- standup: 27,425（最少）
- jumpingjacks: 31,468（中等）
- hook: 60,993（最多）
- 分析：
  - Gaussian数量反映了场景的几何复杂度和运动复杂度
  - hook需要更多Gaussian来表示快速的勾拳动作和细节
  - 这是质量与效率的权衡：更多Gaussian提高质量，但降低渲染速度

### 4. 综合性能评估

#### 最佳场景：standup
- 质量最高（PSNR 43.56 dB）
- 训练时间短（12.2分钟）
- 渲染速度快（228 FPS）
- Gaussian数量少（27K）
- **结论**：standup是最均衡的场景，适合作为baseline参考

#### 挑战场景：hook
- 质量相对较低（PSNR 36.84 dB）
- 训练时间最长（18.6分钟）
- 渲染速度慢（121 FPS）
- Gaussian数量多（61K）
- **结论**：hook是最具挑战性的场景，暴露了模型在处理快速运动时的局限性

#### 中等场景：jumpingjacks
- 质量中等（PSNR 37.62 dB）
- 训练时间适中（12.9分钟）
- 渲染速度快（220 FPS）
- 显存占用最高（6.81 GiB）
- **结论**：jumpingjacks在质量和效率之间取得了较好的平衡

### 5. 方法优势与局限

#### 优势
1. **实时渲染**：所有场景的FPS均超过100，满足实时应用需求
2. **训练高效**：训练时间在12-19分钟之间，远快于传统NeRF方法
3. **质量优秀**：PSNR普遍超过36 dB，SSIM超过0.985
4. **显存友好**：峰值显存在6-7 GiB之间，适合消费级GPU

#### 局限
1. **快速运动处理**：hook场景表明模型在处理快速运动时需要更多Gaussian，影响效率
2. **质量-效率权衡**：提高质量需要增加Gaussian数量，但会降低渲染速度
3. **场景依赖性**：不同场景的性能差异较大，需要针对性优化

---

## 结论

本实验系统评估了Deformable 3D Gaussians方法在三个动态场景数据集上的性能。主要结论如下：

1. **质量表现**：模型在所有场景上均达到了较高的重建质量，PSNR在36.84-43.56 dB之间，SSIM超过0.985。

2. **训练效率**：训练时间在12-19分钟之间，显存占用在5.78-6.81 GiB之间，适合快速迭代和消费级硬件。

3. **渲染性能**：所有场景的FPS均超过100，其中standup和jumpingjacks超过200 FPS，满足实时应用需求。

4. **场景适应性**：模型在平缓运动场景（standup）上表现最优，在快速运动场景（hook）上面临挑战，需要更多Gaussian和更长训练时间。

5. **工程实践**：开发的数据提取和可视化脚本为实验分析提供了系统化工具，便于后续实验的对比和评估。

### 未来工作方向

1. **优化快速运动处理**：研究更高效的Gaussian分配策略，减少快速运动场景的Gaussian数量
2. **自适应训练**：根据场景复杂度动态调整训练参数和迭代次数
3. **压缩与加速**：探索Gaussian剪枝和量化技术，进一步提高渲染效率
4. **扩展数据集**：在更多样化的场景上测试，评估模型的泛化能力

---

## 附录

### 数据文件说明

- `extracted_data.txt`：原始数据提取结果（文本格式）
- `analysis_scripts/extracted_metrics.json`：结构化指标数据（JSON格式）
- `analysis_scripts/statistics_table.md`：统计表格（Markdown格式）
- `analysis_scripts/*.png`：可视化图表

### 原始日志文件位置

- 训练日志：`output/baseline_*/terminal_log.txt`
- 渲染日志：`output/baseline_*/render_log.txt`
- 显存日志：`output/baseline_*/vram_log.csv`
- 评估结果：`output/baseline_*/results.json`

---

**报告生成时间**: 2026年5月4日  
**实验环境**: Deformable 3D Gaussians (commit: ac42372)
