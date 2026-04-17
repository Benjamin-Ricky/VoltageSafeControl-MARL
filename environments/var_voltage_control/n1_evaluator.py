#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
基于 pandapower 的 MAPDN N-1 潮流检查器

设计目标（效仿 Grid2Op 的 N1Evaluator 思路）：
    - 给定当前环境中的配电网状态（env.powergrid）
    - 对每一条线路依次“断开”做一次潮流计算
    - 统计在所有单一元件故障场景下：
        * 是否全部可行（is_n1_secure）
        * 各场景下线路最大负载率的最大值（max_loading）
        * 安全场景比例（safety_rate）
        * 不安全 / 潮流不收敛场景数量（overflow_count）

返回的汇总结果可直接写入 step_info["n1_summary"]，
再由 policy_judge 中的 BinaryJudgeConfig 进行二元判定（ACCEPT / REJECT）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any

import copy
import numpy as np
import pandapower as pp
from pandapower import ppException


@dataclass
class N1EvaluatorConfig:
    """
    N-1 评估配置

    属性：
        max_loading_threshold: 单一故障场景下允许的最大线路负载率上限（标幺，1.0 = 100%）
        v_upper: 电压上限（p.u.）
        v_lower: 电压下限（p.u.）
    """

    max_loading_threshold: float = 1.0
    v_upper: float = 1.05
    v_lower: float = 0.95


class N1EvaluatorMAPDN:
    """
    基于 pandapower 的 N-1 安全性评估器（适配 MAPDN VoltageControl 环境）
    """

    def __init__(self, env, config: N1EvaluatorConfig | None = None):
        """
        Args:
            env: VoltageControl 环境实例（需要提供 powergrid, v_upper, v_lower 等属性）
            config: N-1 评估配置，可选
        """
        self.env = env
        # 若未指定，则从环境中读取电压上下限
        default_cfg = N1EvaluatorConfig(
            max_loading_threshold=1.0,
            v_upper=getattr(env, "v_upper", 1.05),
            v_lower=getattr(env, "v_lower", 0.95),
        )
        self.config: N1EvaluatorConfig = config or default_cfg

    def evaluate_current_state(self) -> Dict[str, Any]:
        """
        对当前 env.powergrid 的状态进行 N-1 安全性评估。

        Returns:
            n1_summary: dict，包含以下字段：
                - is_n1_secure: bool
                - max_loading: float          所有 N-1 场景中的最大线路负载率（标幺）
                - safety_rate: float          安全场景比例（0~1）
                - overflow_count: int         不安全 / 不收敛场景数量
                - total_lines: int            纳入评估的线路总数
                - safe_lines: int             安全场景数量
        """
        net_base = self.env.powergrid

        if net_base is None or len(net_base.line) == 0:
            # 没有线路，视为 trivially secure
            return {
                "is_n1_secure": True,
                "max_loading": 0.0,
                "safety_rate": 1.0,
                "overflow_count": 0,
                "total_lines": 0,
                "safe_lines": 0,
            }

        line_indices = list(net_base.line.index)
        total_lines = len(line_indices)

        safe_count = 0
        overflow_count = 0
        max_loading_global = 0.0

        for line_idx in line_indices:
            # 复制当前网络，断开单条线路
            net = copy.deepcopy(net_base)
            try:
                net.line.at[line_idx, "in_service"] = False
            except Exception:
                # 防御性处理：如果出现意外索引问题，跳过该线路
                overflow_count += 1
                continue

            try:
                pp.runpp(net)
            except ppException:
                # 潮流不收敛，视为不安全
                overflow_count += 1
                continue

            # 线路负载率（pandapower 默认是百分数）
            if "loading_percent" in net.res_line.columns and len(net.res_line) > 0:
                loading = float(net.res_line["loading_percent"].max() / 100.0)
            else:
                # 若缺失 loading_percent，则退化为视为 0（极少发生）
                loading = 0.0

            # 电压越限检查
            voltages = net.res_bus["vm_pu"].to_numpy(copy=True)
            v_ok = np.all(
                (voltages >= self.config.v_lower)
                & (voltages <= self.config.v_upper)
            )

            max_loading_global = max(max_loading_global, loading)

            if loading <= self.config.max_loading_threshold and v_ok:
                safe_count += 1
            else:
                overflow_count += 1

        safety_rate = float(safe_count / total_lines) if total_lines > 0 else 1.0
        is_n1_secure = bool(safe_count == total_lines)

        return {
            "is_n1_secure": is_n1_secure,
            "max_loading": float(max_loading_global),
            "safety_rate": safety_rate,
            "overflow_count": int(overflow_count),
            "total_lines": int(total_lines),
            "safe_lines": int(safe_count),
        }


__all__ = ["N1EvaluatorMAPDN", "N1EvaluatorConfig"]


