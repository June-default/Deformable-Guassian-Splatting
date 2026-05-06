#!/usr/bin/env python3
"""
实验数据提取脚本
从output文件夹中提取所有baseline实验的关键指标
"""

import json
import re
import csv
from pathlib import Path
from typing import Dict, Any


def extract_results_json(dataset_path: Path) -> Dict[str, float]:
    """从results.json提取PSNR、SSIM、LPIPS指标"""
    results_file = dataset_path / "results.json"
    with open(results_file, 'r') as f:
        data = json.load(f)

    metrics = data['ours_40000']
    return {
        'PSNR': metrics['PSNR'],
        'SSIM': metrics['SSIM'],
        'LPIPS': metrics['LPIPS']
    }


def extract_training_time(dataset_path: Path) -> Dict[str, str]:
    """从terminal_log.txt提取训练时间"""
    terminal_log = dataset_path / "terminal_log.txt"
    with open(terminal_log, 'r') as f:
        content = f.read()

    # 查找训练时间信息（在文件末尾）
    real_match = re.search(r'real\s+(\d+m[\d.]+s)', content)
    user_match = re.search(r'user\s+(\d+m[\d.]+s)', content)
    sys_match = re.search(r'sys\s+(\d+m[\d.]+s)', content)

    return {
        'real_time': real_match.group(1) if real_match else 'N/A',
        'user_time': user_match.group(1) if user_match else 'N/A',
        'sys_time': sys_match.group(1) if sys_match else 'N/A'
    }


def extract_vram_peak(dataset_path: Path) -> int:
    """从vram_log.csv提取显存峰值"""
    vram_log = dataset_path / "vram_log.csv"
    max_vram = 0

    with open(vram_log, 'r') as f:
        reader = csv.reader(f)
        next(reader)  # 跳过表头
        for row in reader:
            if len(row) >= 2:
                # 提取显存值（格式: "3641 MiB"）
                vram_str = row[1].strip()
                vram_match = re.search(r'(\d+)\s*MiB', vram_str)
                if vram_match:
                    vram = int(vram_match.group(1))
                    max_vram = max(max_vram, vram)

    return max_vram


def extract_render_stats(dataset_path: Path) -> Dict[str, Any]:
    """从render_log.txt提取FPS和Gaussian数量"""
    render_log = dataset_path / "render_log.txt"
    with open(render_log, 'r') as f:
        content = f.read()

    # 查找测试集和插值序列的FPS和Gaussian数量
    # 格式: "Test FPS: 228.14456, Num. of GS: 27425"
    fps_pattern = r'Test FPS: ([\d.]+), Num\. of GS: (\d+)'
    matches = re.findall(fps_pattern, content)

    if len(matches) >= 2:
        return {
            'test_fps': float(matches[0][0]),
            'test_gaussians': int(matches[0][1]),
            'interp_fps': float(matches[1][0]),
            'interp_gaussians': int(matches[1][1])
        }
    else:
        return {
            'test_fps': 0.0,
            'test_gaussians': 0,
            'interp_fps': 0.0,
            'interp_gaussians': 0
        }


def extract_all_metrics(output_dir: Path) -> Dict[str, Dict[str, Any]]:
    """提取所有数据集的指标"""
    datasets = ['baseline_standup', 'baseline_jumpingjacks', 'baseline_hook']
    all_metrics = {}

    for dataset in datasets:
        dataset_path = output_dir / dataset
        if not dataset_path.exists():
            print(f"警告: {dataset} 不存在")
            continue

        print(f"正在提取 {dataset} 的数据...")

        metrics = {
            'quality': extract_results_json(dataset_path),
            'training': extract_training_time(dataset_path),
            'vram_peak_mib': extract_vram_peak(dataset_path),
            'rendering': extract_render_stats(dataset_path)
        }

        all_metrics[dataset] = metrics

    return all_metrics


def main():
    """主函数"""
    # 设置路径
    project_root = Path(__file__).parent.parent
    output_dir = project_root / "output"

    # 提取所有指标
    all_metrics = extract_all_metrics(output_dir)

    # 保存为JSON
    output_file = project_root / "analysis_scripts" / "extracted_metrics.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(all_metrics, f, indent=2, ensure_ascii=False)

    print(f"\n数据提取完成！结果已保存到: {output_file}")

    # 打印摘要
    print("\n" + "="*60)
    print("数据提取摘要")
    print("="*60)
    for dataset, metrics in all_metrics.items():
        print(f"\n{dataset}:")
        print(f"  PSNR: {metrics['quality']['PSNR']:.4f}")
        print(f"  SSIM: {metrics['quality']['SSIM']:.4f}")
        print(f"  LPIPS: {metrics['quality']['LPIPS']:.6f}")
        print(f"  训练时间: {metrics['training']['real_time']}")
        print(f"  显存峰值: {metrics['vram_peak_mib']} MiB")
        print(f"  测试FPS: {metrics['rendering']['test_fps']:.2f}")
        print(f"  Gaussian数量: {metrics['rendering']['test_gaussians']}")


if __name__ == "__main__":
    main()
