#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
生成用于“奖励模型”微调的数据集。

思路：
    - 在 MAPDN 环境中，通过物理仿真采样 (状态, 动作, 奖励) 三元组。
    - 输出 jsonl，每行一条样本，包含 instruction/input/output。
    - output 直接使用环境返回的 reward 值，供奖励模型学习。
"""

import os
import json
import argparse
from datetime import datetime
from typing import Dict, Any

import numpy as np
import yaml

from environments.var_voltage_control.voltage_control_env import VoltageControl

def build_env(scenario: str) -> Dict[str, Any]:
    """构建 VoltageControl 环境。"""
    with open("./args/env_args/var_voltage_control.yaml", "r") as f:
        env_config_dict = yaml.safe_load(f)["env_args"]

    data_path = env_config_dict["data_path"].split("/")
    data_path[-1] = "voltage_control_data"
    data_path.append(scenario)
    env_config_dict["data_path"] = "/".join(data_path)

    action_scales = {
        "case33_3min_final": 0.8,
        "case141_3min_final": 0.6,
        "case322_3min_final": 0.8,
    }
    env_config_dict["action_scale"] = action_scales.get(scenario, 0.8)
    env_config_dict["action_bias"] = 0.0
    env_config_dict["mode"] = "distributed"

    env = VoltageControl(env_config_dict)
    return {"env": env}

def sample_action(env: VoltageControl) -> np.ndarray:
    """在动作空间内随机采样一个动作向量。"""
    return np.random.uniform(env.action_space.low, env.action_space.high, size=len(env.powergrid.sgen))

def build_prompt(step_info: Dict[str, Any], actions: np.ndarray) -> str:
    """构建给大模型的输入文本（和之前 judge_dataset 脚本一致）。"""
    violation_pct = float(step_info.get("percentage_of_v_out_of_control", 0.0))
    avg_voltage_dev = float(step_info.get("average_voltage_deviation", 0.0))
    q_loss = float(step_info.get("q_loss", 0.0))

    # 注意：这里不再需要 N-1 的信息，因为我们直接用 reward 作为监督信号
    prompt = (
        "你是电力系统电压与无功控制的专家。\n"
        "下面给出某一时刻配电网的关键指标与计划执行的控制动作，请评估该动作的优劣。\n\n"
        "【本步关键指标】\n"
        f"- 电压越限率: {violation_pct:.4f}（0 表示所有电压在允许范围内）\n"
        f"- 平均电压偏差: {avg_voltage_dev:.4f} p.u.\n"
        f"- 无功功率损耗（近似）: {q_loss:.4f}\n\n"
        "【控制动作（各分布式电源的无功调节指令，归一化值）】\n"
        f"{np.round(actions, 4).tolist()}\n\n"
        "请评估该动作的预期奖励分数。\n"
    )
    return prompt

def main():
    parser = argparse.ArgumentParser(description="Generate reward model dataset for MAPDN")
    parser.add_argument("--scenario", type=str, default="case33_3min_final", help="场景名称")
    parser.add_argument("--num-episodes", type=int, default=100, help="采样 episode 数量")
    parser.add_argument("--max-steps", type=int, default=20, help="每个 episode 的最大步数")
    parser.add_argument("--output", type=str, default="./reward_dataset.jsonl", help="输出 jsonl 文件路径")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()

    np.random.seed(args.seed)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    print(f"场景: {args.scenario}, episodes: {args.num_episodes}, max_steps: {args.max_steps}")
    
    env_bundle = build_env(args.scenario)
    env: VoltageControl = env_bundle["env"]

    num_samples = 0
    with open(args.output, "w", encoding="utf-8") as f_out:
        for ep in range(args.num_episodes):
            print(f"\nEpisode {ep + 1}/{args.num_episodes}")
            env.reset()

            for step in range(args.max_steps):
                actions = sample_action(env)
                
                try:
                    reward, terminated, step_info = env.step(actions)
                except Exception as e:
                    print(f"  [警告] env.step 出错，跳过该步: {e}")
                    continue

                prompt = build_prompt(step_info, actions)
                
                # 核心改动：output 直接就是 reward 值
                output = str(float(reward))

                record = {
                    "instruction": "评估下面描述的电网状态和控制动作，给出一个代表其优劣的奖励分数。",
                    "input": prompt,
                    "output": output,
                }

                f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
                num_samples += 1

                if terminated:
                    break
    
    print(f"\n生成完成：总共 {num_samples} 条奖励数据已写入: {args.output}")

if __name__ == "__main__":
    main()
