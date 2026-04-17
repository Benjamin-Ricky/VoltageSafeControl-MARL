#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MAPDN 实验对比分析工具 (compare_experiments.py)

功能：
1. 自动扫描 4 组实验目录下的最新结果
2. 提取 Reward, Violation Rate, Q Loss 等核心指标
3. 生成论文专用的三线表 (Markdown/Latex 格式)
4. 绘制跨实验的对比曲线图（含波动阴影）
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from typing import List, Dict, Tuple

# 设置科研图表风格
plt.style.use('seaborn-v0_8-paper')
plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12,
    'font.sans-serif': ['DejaVu Sans', 'Arial', 'sans-serif'],
    'axes.unicode_minus': True
})

# 定义实验组名称和对应的颜色
EXPERIMENTS = {
    "Baseline 1: Pure LLM": {
        "dir": "results_baseline1_pure_llm",
        "color": "#95a5a6",  # 灰色
        "marker": "o"
    },
    "Baseline 2: Reflection": {
        "dir": "results_baseline2_reflection",
        "color": "#3498db",  # 蓝色
        "marker": "s"
    },
    "Baseline 3: Memory+Ref": {
        "dir": "results_baseline3_memory_reflection",
        "color": "#f1c40f",  # 黄色
        "marker": "^"
    },
    "Ours": {
        "dir": "results_proposed_method",
        "color": "#e74c3c",  # 红色
        "marker": "*"
    }
}

def find_latest_run(base_dir: str) -> str:
    """寻找目录下最新的 run_... 文件夹"""
    full_path = os.path.join("/home/rag/code/test_cy/MAPDN", base_dir)
    if not os.path.exists(full_path):
        return None
    runs = [d for d in os.listdir(full_path) if d.startswith("run_") and os.path.isdir(os.path.join(full_path, d))]
    if not runs:
        return None
    return os.path.join(full_path, sorted(runs)[-1])

def load_all_iterations(run_path: str) -> List[Dict]:
    """加载一个运行目录下的所有迭代结果"""
    results_file = os.path.join(run_path, "policy_optimization_results.json")
    if not os.path.exists(results_file):
        return []
    with open(results_file, 'r', encoding='utf-8') as f:
        return json.load(f)

def load_step_details(run_path: str, iteration: int) -> List[Dict]:
    """加载特定迭代的步级详情"""
    step_file = os.path.join(run_path, f"step_details_iter_{iteration}.json")
    if not os.path.exists(step_file):
        return []
    with open(step_file, 'r', encoding='utf-8') as f:
        return json.load(f)

def generate_summary_table(all_data: Dict):
    """生成三线表统计数据"""
    table_rows = []
    for name, data in all_data.items():
        if not data: continue
        # 取最后一次迭代的结果作为最终表现
        last_eval = data[-1]['eval_results']
        table_rows.append({
            "Method": name,
            "Avg Reward": f"{last_eval['avg_reward']:.4f}",
            "Violation %": f"{last_eval['avg_violation_percentage']*100:.2f}%",
            "Q Loss": f"{last_eval['avg_q_loss']:.4f}"
        })
    
    df = pd.DataFrame(table_rows)
    print("\n" + "="*80)
    print("实验对比汇总表 (Experimental Comparison Summary)")
    print("="*80)
    print(df.to_markdown(index=False))
    print("="*80 + "\n")
    return df

def plot_comparisons(all_data: Dict, run_paths: Dict, output_dir: str):
    """绘制对比图表"""
    # 1. 学习曲线对比 (Reward over Iterations)
    plt.figure(figsize=(10, 6))
    for name, iters in all_data.items():
        if not iters: continue
        x = [it['iteration'] for it in iters]
        y = [it['eval_results']['avg_reward'] for it in iters]
        plt.plot(x, y, label=name, color=EXPERIMENTS[name]['color'], 
                 marker=EXPERIMENTS[name]['marker'], linewidth=2, markersize=8)
    
    plt.title("Optimization Progress: Average Reward over Iterations")
    plt.xlabel("Iteration")
    plt.ylabel("Average Reward")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig(os.path.join(output_dir, "compare_reward_iterations.png"), dpi=300)
    
    # 2. 最终电压分布对比 (Voltage Boxplot)
    plt.figure(figsize=(12, 7))
    box_data = []
    labels = []
    for name, run_path in run_paths.items():
        if not run_path: continue
        # 加载最后一次迭代的步数据
        last_iter = len(all_data[name]) - 1
        steps = load_step_details(run_path, last_iter)
        if not steps: continue
        
        # 提取所有电压值
        voltages = []
        for s in steps:
            voltages.extend(s['voltages'])
        box_data.append(voltages)
        labels.append(name) # 使用原始键，不要在这里加 \n
    
    if box_data:
        # 修复颜色映射逻辑，使用原始名称寻找颜色
        palette = [EXPERIMENTS[name]['color'] for name in labels]
        
        # 仅在显示标签时进行换行处理
        display_labels = [n.replace(": ", ":\n") for n in labels]
        
        sns.boxplot(data=box_data, palette=palette)
        plt.xticks(range(len(display_labels)), display_labels)
        plt.axhline(y=1.05, color='r', linestyle='--', alpha=0.5, label='Limit (1.05)')
        plt.axhline(y=0.95, color='r', linestyle='--', alpha=0.5, label='Limit (0.95)')
        plt.title("Voltage Distribution Comparison (Last Iteration)")
        plt.ylabel("Voltage (p.u.)")
        plt.ylim(0.9, 1.1)
        plt.savefig(os.path.join(output_dir, "compare_voltage_distribution.png"), dpi=300)

def plot_voltage_profile_comparison(all_data: Dict, run_paths: Dict, output_dir: str):
    """绘制所有实验组的电压剖面对比图（2x2 子图方式，对齐时间步）"""
    active_exps = [(n, p) for n, p in run_paths.items() if p]
    n_exps = len(active_exps)
    if n_exps == 0: return
    
    # 1. 确定最小共同时间步，确保对齐
    min_steps = float('inf')
    exp_steps_data = {}
    for name, run_path in active_exps:
        last_iter = len(all_data[name]) - 1
        steps_data = load_step_details(run_path, last_iter)
        if steps_data:
            exp_steps_data[name] = steps_data
            min_steps = min(min_steps, len(steps_data))
    
    if min_steps == float('inf'): return
    print(f"对齐时间步至最小值: {min_steps}")

    # 2. 创建 2x2 子图布局
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharex=True, sharey=True)
    axes_flat = axes.flatten()
    
    for i, (name, _) in enumerate(active_exps):
        if i >= 4: break # 最多支持 4 个
        steps_data = exp_steps_data[name][:min_steps] # 截断数据以对齐
        
        # 计算统计量
        all_v = np.array([s['voltages'] for s in steps_data])
        mean_v = np.mean(all_v, axis=1)
        std_v = np.std(all_v, axis=1)
        steps = np.arange(min_steps)
        
        # 平滑处理
        window = 5
        mean_v_smooth = pd.Series(mean_v).rolling(window=window, min_periods=1).mean()
            
        ax = axes_flat[i]
        color = EXPERIMENTS[name]['color']
        
        # 绘制阴影和均值
        ax.fill_between(steps, mean_v - std_v, mean_v + std_v, color=color, alpha=0.2)
        ax.plot(steps, mean_v_smooth, color=color, linewidth=2, label='Mean Voltage')
        
        # 标注安全红线
        ax.axhline(y=1.05, color='r', linestyle='--', alpha=0.6, label='Limit (1.05)')
        ax.axhline(y=0.95, color='r', linestyle='--', alpha=0.6, label='Limit (0.95)')
        
        ax.set_ylim(0.9, 1.1)
        ax.set_title(name, fontsize=14, fontweight='bold')
        if i % 2 == 0: ax.set_ylabel("Voltage (p.u.)")
        if i >= 2: ax.set_xlabel("Time Step")
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, linestyle=':', alpha=0.5)
        
    plt.suptitle("Voltage Safety Profile Comparison (Aligned Steps)", fontsize=18, y=0.98)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    plt.savefig(os.path.join(output_dir, "compare_voltage_profile_2x2.png"), dpi=300)
    print(f"2x2 对齐电压剖面对比图已保存。")

def main():
    output_dir = "/home/rag/code/test_cy/MAPDN/comparison_results"
    os.makedirs(output_dir, exist_ok=True)
    
    all_iter_data = {}
    latest_run_paths = {}
    
    # 扫描并加载所有数据
    for name, config in EXPERIMENTS.items():
        latest_run = find_latest_run(config['dir'])
        if latest_run:
            print(f"加载 {name} 的最新数据: {latest_run}")
            all_iter_data[name] = load_all_iterations(latest_run)
            latest_run_paths[name] = latest_run
        else:
            print(f"警告: 未找到 {name} 的实验数据")
            all_iter_data[name] = []
            latest_run_paths[name] = None

    # 1. 生成汇总表
    generate_summary_table(all_iter_data)
    
    # 2. 绘制对比图
    plot_comparisons(all_iter_data, latest_run_paths, output_dir)
    plot_voltage_profile_comparison(all_iter_data, latest_run_paths, output_dir)
    
    print(f"\n对比分析完成！图表已保存至: {output_dir}")

if __name__ == "__main__":
    main()
