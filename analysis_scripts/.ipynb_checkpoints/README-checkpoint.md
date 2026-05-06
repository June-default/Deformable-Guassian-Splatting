# 实验数据分析说明

本文件夹包含了Deformable 3D Gaussians baseline实验的数据提取和可视化脚本。

## 文件结构

```
analysis_scripts/
├── extract_metrics.py              # 数据提取脚本
├── visualize_results.py            # 可视化生成脚本
├── extracted_metrics.json          # 提取的结构化数据
├── statistics_table.md             # 统计表格
├── quality_metrics_comparison.png  # 质量指标对比图
├── performance_metrics_comparison.png  # 性能指标对比图
└── comprehensive_radar_chart.png   # 综合雷达图
```

## 使用方法

### 1. 数据提取

```bash
python3 analysis_scripts/extract_metrics.py
```

该脚本会：
- 从 `output/baseline_*/` 文件夹读取实验数据
- 提取PSNR、SSIM、LPIPS、训练时间、显存占用、FPS、Gaussian数量
- 生成 `extracted_metrics.json` 文件

### 2. 可视化生成

```bash
python3 analysis_scripts/visualize_results.py
```

该脚本会：
- 读取 `extracted_metrics.json`
- 生成三张对比图表（PNG格式，300 DPI）
- 生成统计表格（Markdown格式）

## 脚本功能详解

### extract_metrics.py

**核心功能**：
- `extract_results_json()`: 从results.json提取质量指标
- `extract_training_time()`: 从terminal_log.txt提取训练时间
- `extract_vram_peak()`: 从vram_log.csv提取显存峰值
- `extract_render_stats()`: 从render_log.txt提取FPS和Gaussian数量

**输出格式**：
```json
{
  "baseline_standup": {
    "quality": {"PSNR": 43.56, "SSIM": 0.9941, "LPIPS": 0.00847},
    "training": {"real_time": "12m12.520s", "user_time": "12m26.377s", "sys_time": "1m26.616s"},
    "vram_peak_mib": 6471,
    "rendering": {
      "test_fps": 228.14,
      "test_gaussians": 27425,
      "interp_fps": 218.21,
      "interp_gaussians": 27425
    }
  }
}
```

### visualize_results.py

**核心功能**：
- `plot_quality_metrics()`: 生成PSNR/SSIM/LPIPS对比柱状图
- `plot_performance_metrics()`: 生成训练时间/显存/FPS/Gaussian数量对比图
- `plot_综合对比()`: 生成归一化的综合性能雷达图
- `generate_statistics_table()`: 生成Markdown格式的统计表格

**设计亮点**：
- 所有图表使用300 DPI，适合论文使用
- 雷达图对LPIPS和VRAM进行反转处理（越小越好 → 越大越好）
- 柱状图上标注具体数值，便于精确比较

## 依赖库

```bash
pip install matplotlib numpy
```

## 数据说明

### 质量指标
- **PSNR** (Peak Signal-to-Noise Ratio): 峰值信噪比，单位dB，越高越好
- **SSIM** (Structural Similarity Index): 结构相似性，范围0-1，越高越好
- **LPIPS** (Learned Perceptual Image Patch Similarity): 感知相似度，越低越好

### 性能指标
- **Training Time**: 训练时间，包括real/user/sys三个维度
- **Peak VRAM**: 训练过程中GPU显存占用峰值
- **FPS**: 渲染帧率，越高越好
- **Gaussians**: 场景中3D高斯的数量

## 扩展使用

如果需要添加新的数据集，只需：
1. 将实验结果放在 `output/baseline_<dataset_name>/` 文件夹
2. 确保包含 `results.json`, `terminal_log.txt`, `vram_log.csv`, `render_log.txt`
3. 重新运行两个脚本即可

## 注意事项

1. 脚本假设所有数据集都在 `output/baseline_*/` 路径下
2. 日志文件格式需要与现有格式一致
3. 如果某个数据集缺失文件，脚本会跳过该数据集并输出警告
