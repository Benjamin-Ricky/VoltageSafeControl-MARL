#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
生成用于“奖励模型（RM）”偏好微调的数据集。

思路：
    - 遵从 LlamaFactory RM 阶段的偏好对格式要求。
    - 在 MAPDN 环境中，对同一步的状态，采样两个不同的动作进行评估。
    - 将奖励更高的动作作为 chosen response (output)，更低的作为 rejected response (rejected)。
    - 输出 jsonl，每行一条样本，包含 instruction, input, output, rejected 四个字段。
"""

import os
import json
import argparse
import copy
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

def build_input_prompt(step_info: Dict[str, Any]) -> str:
    """构建给大模型的输入文本，只包含状态信息。"""
    violation_pct = float(step_info.get("percentage_of_v_out_of_control", 0.0))
    avg_voltage_dev = float(step_info.get("average_voltage_deviation", 0.0))
    q_loss = float(step_info.get("q_loss", 0.0))

    prompt = (
        "【当前电网状态】\n"
        f"- 电压越限率: {violation_pct:.4f}（0 表示所有电压在允许范围内）\n"
        f"- 平均电压偏差: {avg_voltage_dev:.4f} p.u.\n"
        f"- 无功功率损耗（近似）: {q_loss:.4f}"
    )
    return prompt

def main():
    parser = argparse.ArgumentParser(description="Generate preference dataset for Reward Model training")
    parser.add_argument("--scenario", type=str, default="case33_3min_final", help="场景名称")
    parser.add_argument("--num-episodes", type=int, default=100, help="采样 episode 数量")
    parser.add_argument("--max-steps", type=int, default=20, help="每个 episode 的最大步数")
    parser.add_argument("--output", type=str, default="./data/preference_dataset.jsonl", help="输出 jsonl 文件路径")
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

            # Take a warm-up step to get the first valid info dictionary
            try:
                _, terminated, info_dict = env.step(sample_action(env))
                if terminated:
                    print("  [警告] Episode terminated on warm-up step, skipping.")
                    continue
            except Exception as e:
                print(f"  [警告] Episode warm-up step failed, skipping episode: {e}")
                continue

            # Now start the main loop, we have a valid `info_dict`
            for step in range(args.max_steps - 1): # -1 because we already took a step
                # `info_dict` describes the current state of the environment.
                input_prompt = build_input_prompt(info_dict)

                # From this state, try two different actions
                action_A = sample_action(env)
                action_B = sample_action(env)

                try:
                    env_copy = copy.deepcopy(env)
                except Exception as e:
                    print(f"  [警告] env.deepcopy failed, skipping step: {e}")
                    # Just take one step to continue the episode
                    _, terminated, info_dict = env.step(action_A)
                    if terminated:
                        print(f"  Episode terminated early at step={step}")
                        break
                    continue

                # Evaluate action A on the main env, which transitions it to the next state
                reward_A, terminated_A, next_info_dict = env.step(action_A)
                
                # Evaluate action B on the copied (old state) env
                reward_B, _, _ = env_copy.step(action_B)

                # If rewards are identical, the preference is meaningless, skip it
                if reward_A == reward_B:
                    info_dict = next_info_dict # Still need to update state
                    if terminated_A:
                        print(f"  Episode terminated early at step={step}")
                        break
                    continue

                # Determine which is chosen and which is rejected
                if reward_A > reward_B:
                    chosen_action_str = str(np.round(action_A, 4).tolist())
                    rejected_action_str = str(np.round(action_B, 4).tolist())
                else:
                    chosen_action_str = str(np.round(action_B, 4).tolist())
                    rejected_action_str = str(np.round(action_A, 4).tolist())

                record = {
                    "instruction": "对于给定的电网状态，哪一个控制动作是更好的选择？",
                    "input": input_prompt,
                    "output": chosen_action_str,
                    "rejected": rejected_action_str
                }

                f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
                num_samples += 1
                
                # The new state for the next iteration is described by `next_info_dict`
                info_dict = next_info_dict

                if terminated_A:
                    print(f"  Episode terminated early at step={step}")
                    break
    
    print(f"\n生成完成：总共 {num_samples} 条偏好数据已写入: {args.output}")

if __name__ == "__main__":
    main()
