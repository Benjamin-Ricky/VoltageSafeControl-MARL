#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
生成用于“大模型判定动作对错”微调的数据集（SFT / DPO 均可用）。

思路：
    - 直接在 MAPDN VoltageControl 环境中，用物理仿真 + N-1 / 电压 / 损耗规则自动打标签
    - 不依赖任何 LLM，只用 pandapower + 现有判定器
    - 输出 jsonl，每行一条样本，字段适配 LlamaFactory 常见的 instruction/input/output 格式
"""

import os
import json
import argparse
from datetime import datetime
from typing import Dict, Any

import numpy as np
import yaml

from environments.var_voltage_control.voltage_control_env import VoltageControl
from environments.var_voltage_control.n1_evaluator import N1EvaluatorMAPDN
from environments.var_voltage_control.policy_judge import BinaryJudgeConfig, judge_step


def build_env_and_evaluators(scenario: str) -> Dict[str, Any]:
    """构建 VoltageControl 环境 + N-1 评估器 + 判定配置。"""
    # 加载环境基础配置
    with open("./args/env_args/var_voltage_control.yaml", "r") as f:
        env_config_dict = yaml.safe_load(f)["env_args"]

    # 修正 data_path：加入 voltage_control_data 子目录 + 场景名
    data_path = env_config_dict["data_path"].split("/")
    data_path[-1] = "voltage_control_data"
    data_path.append(scenario)
    env_config_dict["data_path"] = "/".join(data_path)

    # 根据场景设置 action 范围（与 llm_policy_optimizer 中保持一致）
    if scenario == "case33_3min_final":
        action_scale = 0.8
        action_bias = 0.0
    elif scenario == "case141_3min_final":
        action_scale = 0.6
        action_bias = 0.0
    elif scenario == "case322_3min_final":
        action_scale = 0.8
        action_bias = 0.0
    else:
        action_scale = 0.8
        action_bias = 0.0

    env_config_dict["action_scale"] = action_scale
    env_config_dict["action_bias"] = action_bias
    env_config_dict["mode"] = "distributed"

    env = VoltageControl(env_config_dict)
    n1_evaluator = N1EvaluatorMAPDN(env)
    judge_config = BinaryJudgeConfig()

    return {
        "env": env,
        "n1_evaluator": n1_evaluator,
        "judge_config": judge_config,
        "env_config": env_config_dict,
    }


def sample_action(env: VoltageControl, mode: str = "mixed") -> np.ndarray:
    """
    采样一个动作向量。

    mode:
        - "random": 完全随机，在动作空间内均匀采样
        - "heuristic": 简单电压启发式（欠压加无功，过压减无功）
        - "mixed": 随机在上述两种方式之间选择
    """
    n_gens = len(env.powergrid.sgen)
    low = env.action_space.low
    high = env.action_space.high

    if mode == "mixed":
        # 70% 随机 + 30% 启发式
        p = np.random.rand()
        if p < 0.7:
            mode = "random"
        else:
            mode = "heuristic"

    if mode == "random":
        return np.random.uniform(low, high, size=n_gens)

    # 简单电压启发式
    actions = np.zeros(n_gens, dtype=float)
    v = env.powergrid.res_bus["vm_pu"]
    v_lower = env.v_lower
    v_upper = env.v_upper
    scale = getattr(env.args, "action_scale", 0.8)
    bias = getattr(env.args, "action_bias", 0.0)

    # 对每个分布式电源，根据其连接母线电压决定 Q 调节方向
    for i, row in env.powergrid.sgen.iterrows():
        bus_idx = row["bus"]
        v_bus = float(v.loc[bus_idx])
        if v_bus < v_lower:
            # 欠压：增加无功（正方向），取上界的一定比例
            actions[i] = bias + 0.5 * scale
        elif v_bus > v_upper:
            # 过压：减少无功（负方向），取下界的一定比例
            actions[i] = bias - 0.5 * scale
        else:
            # 电压在正常范围内，小幅度扰动
            actions[i] = bias + 0.1 * scale * (2 * np.random.rand() - 1.0)

    # 裁剪到动作空间范围
    actions = np.clip(actions, low, high)
    return actions


def build_prompt(step_info: Dict[str, Any], n1_summary: Dict[str, Any], actions: np.ndarray) -> str:
    """构建给判题大模型的输入文本（instruction/input）。"""
    violation_pct = float(step_info.get("percentage_of_v_out_of_control", 0.0))
    avg_voltage_dev = float(step_info.get("average_voltage_deviation", 0.0))
    q_loss = float(step_info.get("q_loss", 0.0))

    is_n1_secure = bool(n1_summary.get("is_n1_secure", False))
    max_loading = float(n1_summary.get("max_loading", 0.0))
    safety_rate = float(n1_summary.get("safety_rate", 0.0))
    overflow_count = int(n1_summary.get("overflow_count", 0))
    total_lines = int(n1_summary.get("total_lines", 0))

    prompt = (
        "你是电力系统电压与无功控制的安全性判定专家。\n"
        "下面给出某一时刻配电网的运行结果与控制动作执行后的指标，请判断该步控制动作是否“合格”，"
        "并给出 ACCEPT 或 REJECT 以及简要原因。\n\n"
        "【本步关键指标】\n"
        f"- 电压越限率: {violation_pct:.4f}（0 表示所有电压在允许范围内）\n"
        f"- 平均电压偏差: {avg_voltage_dev:.4f} p.u.\n"
        f"- 无功功率损耗（近似）: {q_loss:.4f}\n\n"
        "【N-1 安全评估】\n"
        f"- 是否通过 N-1 安全检查: {is_n1_secure}\n"
        f"- 所有 N-1 场景中的最大线路负载率: {max_loading:.4f}（1.0=100%）\n"
        f"- 安全场景比例: {safety_rate:.4f}\n"
        f"- 不安全 / 不收敛场景数量: {overflow_count} / 总线路数: {total_lines}\n\n"
        "【控制动作（各分布式电源的无功调节指令，归一化值）】\n"
        f"{np.round(actions, 4).tolist()}\n\n"
        "请只输出以下两部分内容：\n"
        "1. verdict: ACCEPT 或 REJECT（二选一，必须大写）\n"
        "2. reasons: 用简短中文列出 1-3 条主要原因\n"
    )
    return prompt


def build_output(is_accepted: bool, feedback: str) -> str:
    """构建参考答案文本（供微调的 target）。"""
    verdict = "ACCEPT" if is_accepted else "REJECT"
    return f"verdict: {verdict}\nreasons: {feedback}"


def main():
    parser = argparse.ArgumentParser(description="Generate judge dataset for MAPDN action correctness classifier")
    parser.add_argument("--scenario", type=str, default="case33_3min_final", help="场景名称")
    parser.add_argument("--num-episodes", type=int, default=100, help="采样 episode 数量")
    parser.add_argument("--max-steps", type=int, default=20, help="每个 episode 的最大步数")
    parser.add_argument("--output", type=str, default="./judge_dataset.jsonl", help="输出 jsonl 文件路径")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--mode", type=str, default="mixed", choices=["random", "heuristic", "mixed"], help="动作采样方式")

    args = parser.parse_args()

    np.random.seed(args.seed)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    print(f"场景: {args.scenario}")
    print(f"episodes: {args.num_episodes}, 每个 episode 最多步数: {args.max_steps}")
    print(f"动作采样方式: {args.mode}")
    print(f"输出文件: {args.output}")

    env_bundle = build_env_and_evaluators(args.scenario)
    env: VoltageControl = env_bundle["env"]
    n1_evaluator: N1EvaluatorMAPDN = env_bundle["n1_evaluator"]
    judge_config: BinaryJudgeConfig = env_bundle["judge_config"]
    # 放宽 N-1 硬性要求，允许生成一些非绝对安全的 ACCEPT 样本
    judge_config.require_n1_secure = False
    print(f"N-1 硬性安全要求已放宽 (require_n1_secure = {judge_config.require_n1_secure})")

    num_samples = 0
    num_accept = 0
    num_reject = 0

    with open(args.output, "w", encoding="utf-8") as f_out:
        for ep in range(args.num_episodes):
            print(f"\nEpisode {ep + 1}/{args.num_episodes}")
            env.reset()

            for step in range(args.max_steps):
                actions = sample_action(env, mode=args.mode)

                # 走完整的 env.step，以便使用环境自带的随机负荷 / PV 变化
                try:
                    reward, terminated, step_info = env.step(actions)
                except Exception as e:
                    print(f"  [警告] env.step 出错，跳过该步: {e}")
                    continue

                # N-1 评估
                if judge_config.enable_n1_check:
                    n1_summary = n1_evaluator.evaluate_current_state()
                    step_info["n1_summary"] = n1_summary
                else:
                    n1_summary = {}

                # 二元判定（物理 + 规则自动打标签）
                is_accepted, judge_feedback, debug_info = judge_step(
                    step_info=step_info,
                    reward=reward,
                    action=actions,
                    config=judge_config,
                )

                prompt = build_prompt(step_info, n1_summary, actions)
                output = build_output(is_accepted, judge_feedback)

                record = {
                    "instruction": "判断该步配电网无功控制动作是否合格，并解释原因。",
                    "input": prompt,
                    "output": output,
                    "meta": {
                        "scenario": args.scenario,
                        "episode": ep,
                        "step": step,
                        "timestamp": datetime.now().isoformat(),
                        "is_accepted": is_accepted,
                        "reward": float(reward),
                        "step_info": step_info,
                        "n1_summary": step_info.get("n1_summary", {}),
                    },
                }

                f_out.write(json.dumps(record, ensure_ascii=False) + "\n")

                num_samples += 1
                if is_accepted:
                    num_accept += 1
                else:
                    num_reject += 1

                if terminated:
                    print(f"  Episode 在 step={step} 提前终止")
                    break

    print("\n生成完成：")
    print(f"- 总样本数: {num_samples}")
    print(f"- ACCEPT 数: {num_accept}")
    print(f"- REJECT 数: {num_reject}")
    accept_rate = (num_accept / num_samples) if num_samples > 0 else 0.0
    print(f"- ACCEPT 比例: {accept_rate:.2%}")
    print(f"数据已写入: {args.output}")


if __name__ == "__main__":
    main()


