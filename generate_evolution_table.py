#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MAPDN 迭代性能进化分析工具 (generate_evolution_table.py)

功能：
1. 自动扫描 Proposed Method 的最新运行目录。
2. 提取每一轮迭代的性能指标。
3. 生成展示模型进化过程的三线表。
"""

import os
import json
import numpy as np
import pandas as pd
from typing import List, Dict

# 定义目标实验组
TARGET_EXPERIMENT = {
    "name": "Ours",
    "dir": "results_proposed_method"
}

def find_latest_run(base_dir: str) -> str:
    full_path = os.path.join("/home/rag/code/test_cy/MAPDN", base_dir)
    if not os.path.exists(full_path):
        return None
    runs = [d for d in os.listdir(full_path) if d.startswith("run_") and os.path.isdir(os.path.join(full_path, d))]
    if not runs:
        return None
    return os.path.join(full_path, sorted(runs)[-1])

def analyze_evolution(run_path: str) -> List[Dict]:
    """分析单个实验运行的所有迭代数据"""
    if not run_path:
        return []

    iter_results_path = os.path.join(run_path, "policy_optimization_results.json")
    if not os.path.exists(iter_results_path):
        return []
    with open(iter_results_path, 'r') as f:
        iter_data = json.load(f)
    
    evolution_metrics = []
    cumulative_axioms = 0

    for iteration_result in iter_data:
        iteration = iteration_result['iteration']
        eval_results = iteration_result['eval_results']

        step_details_path = os.path.join(run_path, f"step_details_iter_{iteration}.json")
        if not os.path.exists(step_details_path):
            continue
        
        with open(step_details_path, 'r') as f:
            steps_data = json.load(f)

        n1_secure_rate = np.mean([s['n1_secure'] for s in steps_data]) * 100 if steps_data else 0
        
        # 统计到当前迭代为止的公理数量
        local_memory_path = os.path.join(run_path, "memory", "local_memory.json")
        if os.path.exists(local_memory_path):
            with open(local_memory_path, 'r') as f:
                mem_data = json.load(f)
                # 筛选出此迭代及之前生成的公理
                axioms_this_iter = [a for a in mem_data.get("axioms", []) if a['step'] <= (iteration + 1) * 50] # 假设每轮50步
                cumulative_axioms = len(axioms_this_iter)

        evolution_metrics.append({
            "Iteration": iteration + 1,
            "Avg Reward": eval_results.get('avg_reward', 0),
            "Violation %": eval_results.get('avg_violation_percentage', 0) * 100,
            "N-1 Security Rate (%)": n1_secure_rate,
            "Axioms Cumulative": cumulative_axioms
        })
        
    return evolution_metrics

def main():
    print(f"正在分析: {TARGET_EXPERIMENT['name']} 的迭代进化过程...")
    latest_run = find_latest_run(TARGET_EXPERIMENT['dir'])
    
    if not latest_run:
        print(f"  -> 未找到 {TARGET_EXPERIMENT['name']} 的实验数据。")
        return

    print(f"  -> 最新运行目录: {latest_run}")
    results = analyze_evolution(latest_run)

    if not results:
        print("未能加载任何迭代数据。")
        return

    df = pd.DataFrame(results)
    
    # 格式化输出
    df_display = df.copy()
    df_display["Avg Reward"] = df_display["Avg Reward"].map('{:.4f}'.format)
    df_display["Violation %"] = df_display["Violation %"].map('{:.2f}%'.format)
    df_display["N-1 Security Rate (%)"] = df_display["N-1 Security Rate (%)"].map('{:.2f}%'.format)

    print("\n" + "="*100)
    print("迭代性能进化表 (Iterative Performance Evolution)")
    print("="*100)
    print(df_display.to_markdown(index=False))
    print("\n" + df_display.to_latex(index=False, caption="Iterative Performance Evolution of MAPDN-Judge", label="tab:evolution"))
    print("="*100 + "\n")

if __name__ == "__main__":
    main()
