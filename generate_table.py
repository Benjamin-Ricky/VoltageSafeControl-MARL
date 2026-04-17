#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MAPDN 论文三线表生成工具 (generate_table.py)

功能：
1. 自动扫描所有实验组目录，聚合最新数据。
2. 计算多维度性能指标，包括 N-1 安全率、电压标准差等。
3. 生成 Markdown 和 LaTeX 格式的三线表，方便直接用于论文撰写。
"""

import os
import json
import numpy as np
import pandas as pd
from typing import List, Dict

# 定义实验组名称和对应的目录
EXPERIMENTS = {
    "Baseline 1: Pure LLM": "results_baseline1_pure_llm",
    "Baseline 2: Reflection": "results_baseline2_reflection",
    "Baseline 3: Memory+Ref": "results_baseline3_memory_reflection",
    "Ours": "results_proposed_method"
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

def analyze_experiment(run_path: str) -> Dict:
    """分析单个实验运行的数据，提取所有指标"""
    if not run_path:
        return {}

    # 1. 加载迭代汇总数据
    iter_results_path = os.path.join(run_path, "policy_optimization_results.json")
    if not os.path.exists(iter_results_path):
        return {}
    with open(iter_results_path, 'r') as f:
        iter_data = json.load(f)
    
    if not iter_data:
        return {}
    
    # 取最后一次迭代作为最终结果
    final_eval = iter_data[-1]['eval_results']
    last_iter_index = iter_data[-1]['iteration']

    # 2. 加载最后一次迭代的步级详情
    step_details_path = os.path.join(run_path, f"step_details_iter_{last_iter_index}.json")
    if not os.path.exists(step_details_path):
        return {
            "Avg Reward": final_eval.get('avg_reward', 0),
            "Violation %": final_eval.get('avg_violation_percentage', 0) * 100,
            "Q Loss": final_eval.get('avg_q_loss', 0)
        }
    
    with open(step_details_path, 'r') as f:
        steps_data = json.load(f)

    # 3. 计算扩展指标
    n1_secure_rate = np.mean([s['n1_secure'] for s in steps_data]) * 100 if steps_data else 0
    
    all_voltages = []
    for s in steps_data:
        all_voltages.extend(s['voltages'])
    voltage_std_dev = np.std(all_voltages) if all_voltages else 0
    
    v_array = np.array(all_voltages)
    extreme_events = np.sum((v_array < 0.93) | (v_array > 1.07)) if all_voltages else 0

    return {
        "Avg Reward": final_eval.get('avg_reward', 0),
        "Violation %": final_eval.get('avg_violation_percentage', 0) * 100,
        "Q Loss": final_eval.get('avg_q_loss', 0),
        "N-1 Security Rate (%)": n1_secure_rate,
        "Voltage Std. Dev.": voltage_std_dev,
        "Extreme Events": int(extreme_events)
    }

def main():
    all_results = []
    for name, directory in EXPERIMENTS.items():
        print(f"正在分析: {name}...")
        latest_run = find_latest_run(directory)
        if latest_run:
            print(f"  -> 最新运行目录: {latest_run}")
            metrics = analyze_experiment(latest_run)
            if metrics:
                metrics["Method"] = name
                all_results.append(metrics)
        else:
            print(f"  -> 未找到实验数据.")

    if not all_results:
        print("未能加载任何实验数据，请检查目录结构。")
        return

    # 整理 DataFrame
    df = pd.DataFrame(all_results)
    df = df[["Method", "Avg Reward", "Violation %", "Q Loss", "N-1 Security Rate (%)", 
             "Voltage Std. Dev.", "Extreme Events"]]
    
    # 格式化输出
    df_display = df.copy()
    df_display["Avg Reward"] = df_display["Avg Reward"].map('{:.4f}'.format)
    df_display["Violation %"] = df_display["Violation %"].map('{:.2f}%'.format)
    df_display["Q Loss"] = df_display["Q Loss"].map('{:.4f}'.format)
    df_display["N-1 Security Rate (%)"] = df_display["N-1 Security Rate (%)"].map('{:.2f}%'.format)
    df_display["Voltage Std. Dev."] = df_display["Voltage Std. Dev."].map('{:.4f}'.format)

    print("\n" + "="*120)
    print("论文三线表数据 (Markdown 格式)")
    print("="*120)
    print(df_display.to_markdown(index=False))
    print("="*120 + "\n")

    print("\n" + "="*120)
    print("论文三线表数据 (LaTeX 格式)")
    print("="*120)
    print(df_display.to_latex(index=False, caption="Comprehensive Performance Comparison of Different Methods", label="tab:comparison", column_format='lrrrrrr'))
    print("="*120 + "\n")

if __name__ == "__main__":
    main()
