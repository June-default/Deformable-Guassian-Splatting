#!/usr/bin/env python3
"""
实验结果可视化脚本
生成对比图表和统计分析
"""

import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False


def load_metrics(metrics_file: Path) -> dict:
    """加载提取的指标数据"""
    with open(metrics_file, 'r', encoding='utf-8') as f:
        return json.load(f)


def plot_quality_metrics(metrics: dict, output_dir: Path):
    """绘制质量指标对比图"""
    datasets = list(metrics.keys())
    dataset_names = [d.replace('baseline_', '') for d in datasets]

    psnr_values = [metrics[d]['quality']['PSNR'] for d in datasets]
    ssim_values = [metrics[d]['quality']['SSIM'] for d in datasets]
    lpips_values = [metrics[d]['quality']['LPIPS'] for d in datasets]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # PSNR
    axes[0].bar(dataset_names, psnr_values, color='skyblue', edgecolor='black')
    axes[0].set_ylabel('PSNR (dB)', fontsize=12)
    axes[0].set_title('PSNR Comparison', fontsize=14, fontweight='bold')
    axes[0].grid(axis='y', alpha=0.3)
    for i, v in enumerate(psnr_values):
        axes[0].text(i, v + 0.5, f'{v:.2f}', ha='center', fontsize=10)

    # SSIM
    axes[1].bar(dataset_names, ssim_values, color='lightgreen', edgecolor='black')
    axes[1].set_ylabel('SSIM', fontsize=12)
    axes[1].set_title('SSIM Comparison', fontsize=14, fontweight='bold')
    axes[1].set_ylim([0.98, 1.0])
    axes[1].grid(axis='y', alpha=0.3)
    for i, v in enumerate(ssim_values):
        axes[1].text(i, v + 0.0005, f'{v:.4f}', ha='center', fontsize=10)

    # LPIPS
    axes[2].bar(dataset_names, lpips_values, color='lightcoral', edgecolor='black')
    axes[2].set_ylabel('LPIPS', fontsize=12)
    axes[2].set_title('LPIPS Comparison (Lower is Better)', fontsize=14, fontweight='bold')
    axes[2].grid(axis='y', alpha=0.3)
    for i, v in enumerate(lpips_values):
        axes[2].text(i, v + 0.0005, f'{v:.4f}', ha='center', fontsize=10)

    plt.tight_layout()
    plt.savefig(output_dir / 'quality_metrics_comparison.png', dpi=300, bbox_inches='tight')
    print(f"质量指标对比图已保存: {output_dir / 'quality_metrics_comparison.png'}")
    plt.close()


def plot_performance_metrics(metrics: dict, output_dir: Path):
    """绘制性能指标对比图"""
    datasets = list(metrics.keys())
    dataset_names = [d.replace('baseline_', '') for d in datasets]

    # 提取训练时间（转换为分钟）
    training_times = []
    for d in datasets:
        time_str = metrics[d]['training']['real_time']
        # 解析 "12m12.520s" 格式
        minutes = int(time_str.split('m')[0])
        seconds = float(time_str.split('m')[1].replace('s', ''))
        total_minutes = minutes + seconds / 60
        training_times.append(total_minutes)

    vram_values = [metrics[d]['vram_peak_mib'] / 1024 for d in datasets]  # 转换为GiB
    fps_values = [metrics[d]['rendering']['test_fps'] for d in datasets]
    gaussian_counts = [metrics[d]['rendering']['test_gaussians'] / 1000 for d in datasets]  # 转换为K

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 训练时间
    axes[0, 0].bar(dataset_names, training_times, color='mediumpurple', edgecolor='black')
    axes[0, 0].set_ylabel('Training Time (minutes)', fontsize=12)
    axes[0, 0].set_title('Training Time Comparison', fontsize=14, fontweight='bold')
    axes[0, 0].grid(axis='y', alpha=0.3)
    for i, v in enumerate(training_times):
        axes[0, 0].text(i, v + 0.3, f'{v:.1f}', ha='center', fontsize=10)

    # 显存占用
    axes[0, 1].bar(dataset_names, vram_values, color='orange', edgecolor='black')
    axes[0, 1].set_ylabel('Peak VRAM (GiB)', fontsize=12)
    axes[0, 1].set_title('Peak VRAM Usage', fontsize=14, fontweight='bold')
    axes[0, 1].grid(axis='y', alpha=0.3)
    for i, v in enumerate(vram_values):
        axes[0, 1].text(i, v + 0.1, f'{v:.2f}', ha='center', fontsize=10)

    # FPS
    axes[1, 0].bar(dataset_names, fps_values, color='gold', edgecolor='black')
    axes[1, 0].set_ylabel('FPS', fontsize=12)
    axes[1, 0].set_title('Rendering FPS', fontsize=14, fontweight='bold')
    axes[1, 0].grid(axis='y', alpha=0.3)
    for i, v in enumerate(fps_values):
        axes[1, 0].text(i, v + 3, f'{v:.1f}', ha='center', fontsize=10)

    # Gaussian数量
    axes[1, 1].bar(dataset_names, gaussian_counts, color='teal', edgecolor='black')
    axes[1, 1].set_ylabel('Number of Gaussians (K)', fontsize=12)
    axes[1, 1].set_title('Gaussian Count', fontsize=14, fontweight='bold')
    axes[1, 1].grid(axis='y', alpha=0.3)
    for i, v in enumerate(gaussian_counts):
        axes[1, 1].text(i, v + 1, f'{v:.1f}K', ha='center', fontsize=10)

    plt.tight_layout()
    plt.savefig(output_dir / 'performance_metrics_comparison.png', dpi=300, bbox_inches='tight')
    print(f"性能指标对比图已保存: {output_dir / 'performance_metrics_comparison.png'}")
    plt.close()


def plot_综合对比(metrics: dict, output_dir: Path):
    """绘制综合对比雷达图"""
    datasets = list(metrics.keys())
    dataset_names = [d.replace('baseline_', '') for d in datasets]

    # 归一化指标（0-1范围）
    categories = ['PSNR', 'SSIM', 'LPIPS\n(inverted)', 'FPS', 'VRAM\n(inverted)']

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))

    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1]

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

    for idx, dataset in enumerate(datasets):
        # 提取并归一化指标
        psnr = metrics[dataset]['quality']['PSNR']
        ssim = metrics[dataset]['quality']['SSIM']
        lpips = metrics[dataset]['quality']['LPIPS']
        fps = metrics[dataset]['rendering']['test_fps']
        vram = metrics[dataset]['vram_peak_mib']

        # 归一化到0-1（使用所有数据集的最大最小值）
        all_psnr = [metrics[d]['quality']['PSNR'] for d in datasets]
        all_ssim = [metrics[d]['quality']['SSIM'] for d in datasets]
        all_lpips = [metrics[d]['quality']['LPIPS'] for d in datasets]
        all_fps = [metrics[d]['rendering']['test_fps'] for d in datasets]
        all_vram = [metrics[d]['vram_peak_mib'] for d in datasets]

        norm_psnr = (psnr - min(all_psnr)) / (max(all_psnr) - min(all_psnr))
        norm_ssim = (ssim - min(all_ssim)) / (max(all_ssim) - min(all_ssim))
        norm_lpips = 1 - (lpips - min(all_lpips)) / (max(all_lpips) - min(all_lpips))  # 反转
        norm_fps = (fps - min(all_fps)) / (max(all_fps) - min(all_fps))
        norm_vram = 1 - (vram - min(all_vram)) / (max(all_vram) - min(all_vram))  # 反转

        values = [norm_psnr, norm_ssim, norm_lpips, norm_fps, norm_vram]
        values += values[:1]

        ax.plot(angles, values, 'o-', linewidth=2, label=dataset_names[idx], color=colors[idx])
        ax.fill(angles, values, alpha=0.15, color=colors[idx])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=11)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11)
    ax.set_title('Comprehensive Performance Comparison\n(Normalized Metrics)',
                 fontsize=14, fontweight='bold', pad=20)

    plt.tight_layout()
    plt.savefig(output_dir / 'comprehensive_radar_chart.png', dpi=300, bbox_inches='tight')
    print(f"综合对比雷达图已保存: {output_dir / 'comprehensive_radar_chart.png'}")
    plt.close()


def generate_statistics_table(metrics: dict, output_dir: Path):
    """生成统计表格"""
    datasets = list(metrics.keys())

    # 创建Markdown表格
    table_lines = [
        "# 实验结果统计表",
        "",
        "## 质量指标",
        "",
        "| Dataset | PSNR (dB) | SSIM | LPIPS |",
        "|---------|-----------|------|-------|"
    ]

    for dataset in datasets:
        name = dataset.replace('baseline_', '')
        psnr = metrics[dataset]['quality']['PSNR']
        ssim = metrics[dataset]['quality']['SSIM']
        lpips = metrics[dataset]['quality']['LPIPS']
        table_lines.append(f"| {name} | {psnr:.4f} | {ssim:.6f} | {lpips:.6f} |")

    table_lines.extend([
        "",
        "## 性能指标",
        "",
        "| Dataset | Training Time | Peak VRAM (MiB) | Test FPS | Gaussians |",
        "|---------|---------------|-----------------|----------|-----------|"
    ])

    for dataset in datasets:
        name = dataset.replace('baseline_', '')
        time = metrics[dataset]['training']['real_time']
        vram = metrics[dataset]['vram_peak_mib']
        fps = metrics[dataset]['rendering']['test_fps']
        gaussians = metrics[dataset]['rendering']['test_gaussians']
        table_lines.append(f"| {name} | {time} | {vram} | {fps:.2f} | {gaussians} |")

    # 保存表格
    table_file = output_dir / 'statistics_table.md'
    with open(table_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(table_lines))

    print(f"统计表格已保存: {table_file}")


def main():
    """主函数"""
    # 设置路径
    project_root = Path(__file__).parent.parent
    analysis_dir = project_root / "analysis_scripts"
    metrics_file = analysis_dir / "extracted_metrics.json"

    # 加载数据
    print("正在加载指标数据...")
    metrics = load_metrics(metrics_file)

    # 生成可视化
    print("\n正在生成可视化图表...")
    plot_quality_metrics(metrics, analysis_dir)
    plot_performance_metrics(metrics, analysis_dir)
    plot_综合对比(metrics, analysis_dir)

    # 生成统计表格
    print("\n正在生成统计表格...")
    generate_statistics_table(metrics, analysis_dir)

    print("\n所有可视化和统计分析已完成！")


if __name__ == "__main__":
    main()
