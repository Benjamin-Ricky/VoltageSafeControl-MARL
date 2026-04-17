#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MAPDN 实验结果可视化工具 (visualize.py)

功能：
1. 读取 step_details_iter_*.json 详细步日志
2. 生成电压热力图 (Voltage Heatmap)
3. 生成奖励与越限率变化曲线 (Reward & Violation)
4. 生成 N-1 安全性统计图 (N-1 Security Analysis)
5. 生成 Judge 决策接受度分布图 (Judge Acceptance)
"""

import os
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from typing import List, Dict
from datetime import datetime

# 设置科研图表风格
plt.style.use('seaborn-v0_8-paper')
plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12,
    'figure.titlesize': 18,
    'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica', 'Lucidgrande', 'Verdana', 'Geneva', 'Lucid', 'Avant Garde', 'sans-serif'],
    'axes.unicode_minus': True
})

def find_latest_run(base_dir: str) -> str:
    """在基础目录下寻找最新的 run_YYYYMMDD_HHMMSS 目录"""
    if not os.path.exists(base_dir):
        return None
    
    runs = [d for d in os.listdir(base_dir) if d.startswith("run_") and os.path.isdir(os.path.join(base_dir, d))]
    if not runs:
        return None
    
    # 按文件夹名称排序（时间戳格式天然支持排序）
    latest_run = sorted(runs)[-1]
    return os.path.join(base_dir, latest_run)

def load_data(results_dir: str, iteration: int = 0) -> List[Dict]:
    file_path = os.path.join(results_dir, f"step_details_iter_{iteration}.json")
    if not os.path.exists(file_path):
        print(f"错误: 找不到数据文件 {file_path}")
        return []
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def plot_metrics_summary(data: List[Dict], save_path: str):
    """绘制奖励与越限率的多子图展示（避免双轴混乱）"""
    df = pd.DataFrame(data)
    grouped = df.groupby('step').agg({
        'reward': ['mean', 'std'],
        'violation_pct': ['mean', 'std']
    }).reset_index()
    grouped.columns = ['step', 'reward_mean', 'reward_std', 'violation_mean', 'violation_std']
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    
    # 奖励子图
    ax1.plot(grouped['step'], grouped['reward_mean'], color='#3498db', label='Mean Reward', linewidth=2.5)
    ax1.fill_between(grouped['step'], grouped['reward_mean'] - grouped['reward_std'], 
                     grouped['reward_mean'] + grouped['reward_std'], color='#3498db', alpha=0.2)
    ax1.set_ylabel('Reward', fontsize=12)
    ax1.set_title('Step-wise Reward Performance', fontsize=14)
    ax1.grid(True, linestyle=':', alpha=0.6)
    
    # 越限率子图
    ax2.plot(grouped['step'], grouped['violation_mean'] * 100, color='#e74c3c', label='Violation %', linewidth=2)
    ax2.fill_between(grouped['step'], (grouped['violation_mean'] - grouped['violation_std']) * 100, 
                     (grouped['violation_mean'] + grouped['violation_std']) * 100, color='#e74c3c', alpha=0.2)
    ax2.set_ylabel('Voltage Violation Rate (%)', fontsize=12)
    ax2.set_xlabel('Time Step', fontsize=12)
    ax2.set_title('Voltage Safety Constraint Satisfaction', fontsize=14)
    ax2.grid(True, linestyle=':', alpha=0.6)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"多子图指标趋势图已保存至: {save_path}")
    plt.close()

def plot_voltage_profile(data: List[Dict], save_path: str):
    """绘制全网电压均值随时间的变化（包含节点间的波动阴影）"""
    df = pd.DataFrame(data)
    
    # 提取所有步骤的所有节点电压
    all_voltages = np.array([step['voltages'] for step in data])
    steps = df['step'].values
    
    # 按步计算所有节点、所有 Episode 的平均值、标准差、最大最小值
    # 先计算每个 Step 的统计特性
    unique_steps = np.unique(steps)
    mean_v = []
    std_v = []
    min_v = []
    max_v = []
    
    for s in unique_steps:
        # 找出该 step 的所有数据（跨 Episode）
        step_indices = np.where(steps == s)[0]
        step_voltages = all_voltages[step_indices] # (num_episodes, num_nodes)
        
        # 将该 step 下的所有节点值展开为一个向量进行统计
        v_flat = step_voltages.flatten()
        mean_v.append(np.mean(v_flat))
        std_v.append(np.std(v_flat))
        min_v.append(np.min(v_flat))
        max_v.append(np.max(v_flat))
    
    plt.figure(figsize=(12, 6))
    plt.plot(unique_steps, mean_v, color='darkgreen', label='Mean Voltage (All Nodes)', linewidth=2)
    
    # 绘制标准差阴影
    plt.fill_between(unique_steps, 
                     np.array(mean_v) - np.array(std_v), 
                     np.array(mean_v) + np.array(std_v), 
                     color='green', alpha=0.2, label='Node Voltage Std Dev')
    
    # 绘制极值范围阴影（可选，虚线或更淡的颜色）
    plt.plot(unique_steps, min_v, 'g--', alpha=0.3, linewidth=1, label='Min/Max Range')
    plt.plot(unique_steps, max_v, 'g--', alpha=0.3, linewidth=1)
    
    # 绘制安全阈值线
    plt.axhline(y=1.05, color='r', linestyle='--', alpha=0.6, label='Upper Bound (1.05)')
    plt.axhline(y=0.95, color='r', linestyle='--', alpha=0.6, label='Lower Bound (0.95)')
    plt.axhline(y=1.0, color='gray', linestyle=':', alpha=0.4)
    
    plt.ylim(0.9, 1.1)
    plt.title("Network Voltage Profile over Time (Mean & Fluctuations)")
    plt.xlabel("Time Step")
    plt.ylabel("Voltage (p.u.)")
    plt.legend(loc='lower left', ncol=2)
    plt.grid(True, linestyle=':', alpha=0.6)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"电压剖面图（含阴影）已保存至: {save_path}")
    plt.close()

def plot_voltage_heatmap(data: List[Dict], save_path: str):
    """绘制所有节点电压随时间的变化热力图（取跨 Episode 的平均值）"""
    df = pd.DataFrame(data)
    
    # 按 step 分组，计算每个节点电压的均值
    unique_steps = df['step'].unique()
    num_nodes = len(data[0]['voltages'])
    
    # 初始化平均电压矩阵 (num_nodes, num_steps)
    avg_v_matrix = np.zeros((num_nodes, len(unique_steps)))
    
    for i, s in enumerate(sorted(unique_steps)):
        step_data = df[df['step'] == s]
        # 对该 step 的所有 episode 的电压向量求平均
        voltages_list = np.array([v for v in step_data['voltages']])
        avg_v_matrix[:, i] = np.mean(voltages_list, axis=0)
    
    plt.figure(figsize=(14, 7))
    sns.heatmap(avg_v_matrix, cmap='RdYlGn', center=1.0, 
                cbar_kws={'label': 'Mean Voltage (p.u.)'},
                vmin=0.9, vmax=1.1)
    
    plt.title("Average Voltage Distribution (Mean across Episodes)")
    plt.xlabel("Time Step")
    plt.ylabel("Node Index")
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"平均电压热力图已保存至: {save_path}")
    plt.close()

def plot_security_analysis(data: List[Dict], save_path: str):
    """使用分布图展示 Judge 对安全性的提升效果"""
    df = pd.DataFrame(data)
    
    plt.figure(figsize=(10, 6))
    # 绘制越限率的分布（小提琴图）
    sns.violinplot(y='violation_pct', x='is_accepted', data=df, palette='Set2', inner='quartile')
    
    plt.title('Distribution of Violation Rate: Accepted vs Rejected Actions', fontsize=14)
    plt.xlabel('Judge Verdict (True=Accepted, False=Rejected)', fontsize=12)
    plt.ylabel('Voltage Violation Rate', fontsize=12)
    plt.xticks([0, 1], ['REJECTED', 'ACCEPTED'])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"安全性分布分析图已保存至: {save_path}")
    plt.close()

def main():
    parser = argparse.ArgumentParser(description="MAPDN 实验结果可视化工具")
    parser.add_argument("--results-dir", type=str, default="/home/rag/code/test_cy/MAPDN/results_proposed_method", 
                        help="基础结果目录（包含 run_... 子目录）")
    parser.add_argument("--run-path", type=str, default=None, 
                        help="直接指定某个具体的运行目录（如 run_20260315_102030）")
    parser.add_argument("--iter", type=int, default=0, help="要绘制的迭代次数")
    
    args = parser.parse_args()
    
    # 确定目标目录
    target_dir = args.run_path
    if target_dir is None:
        target_dir = find_latest_run(args.results_dir)
        if target_dir:
            print(f"自动检测到最新运行目录: {target_dir}")
        else:
            # 如果没找到 run_ 子目录，则回退到基础目录本身
            target_dir = args.results_dir
            print(f"未检测到 run_ 子目录，尝试使用基础目录: {target_dir}")
    
    output_dir = os.path.join(target_dir, "plots")
    os.makedirs(output_dir, exist_ok=True)
    
    # 加载数据
    data = load_data(target_dir, iteration=args.iter)
    if not data:
        print("数据加载失败，请检查路径是否正确。")
        return

    # 生成图表
    plot_voltage_heatmap(data, os.path.join(output_dir, "voltage_heatmap.png"))
    plot_voltage_profile(data, os.path.join(output_dir, "voltage_profile.png"))
    plot_metrics_summary(data, os.path.join(output_dir, "metrics_summary.png"))
    plot_security_analysis(data, os.path.join(output_dir, "security_analysis.png"))
    
    print(f"\n所有可视化图表已生成在: {output_dir}")

if __name__ == "__main__":
    main()
