"""
LLM Policy Interface for MAPDN

大模型直接作为策略网络，根据观测生成动作（替代强化学习算法）
"""

import os
import numpy as np
from typing import Dict, List, Optional, Tuple
import json
import requests
import re


class LLMPolicyInterface:
    """
    大模型策略接口
    
    功能：
    1. 将MAPDN观测转换为文本描述
    2. 调用大模型生成动作
    3. 解析大模型输出为连续动作值
    4. 支持策略迭代改进
    """
    
    def __init__(
        self,
        model_type: str = "openai",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: str = "gpt-4",
        action_scale: float = 0.8,
        action_bias: float = 0.0
    ):
        """
        初始化大模型策略接口
        
        Args:
            model_type: 模型类型 ("openai" or "ollama")
            api_key: API密钥（OpenAI需要）
            base_url: API基础URL（Ollama默认: http://localhost:11434）
            model: 模型名称
            action_scale: 动作范围缩放因子（默认0.8）
            action_bias: 动作偏移（默认0.0）
        """
        self.model_type = model_type.lower()
        self.model = model
        self.base_url = base_url
        self.action_scale = action_scale
        self.action_bias = action_bias
        
        if self.model_type == "openai":
            self.api_key = api_key or os.getenv("OPENAI_API_KEY")
            if not self.api_key:
                raise ValueError("OpenAI API key required. Set OPENAI_API_KEY env var or pass api_key parameter.")
            try:
                from openai import OpenAI
                self.client = OpenAI(api_key=self.api_key, base_url=base_url)
            except ImportError:
                raise ImportError("请安装openai库: pip install openai")
        elif self.model_type == "ollama":
            self.api_key = None
            self.base_url = (base_url or "http://localhost:11434").rstrip("/")
            self.client = None
            # 测试连接
            try:
                response = requests.get(f"{self.base_url}/api/tags", timeout=5)
                if response.status_code == 200:
                    print(f"✓ Ollama连接成功: {self.base_url}")
                else:
                    print(f"⚠ Ollama连接异常，状态码: {response.status_code}")
            except Exception as e:
                print(f"⚠ 无法连接到Ollama服务 ({self.base_url}): {e}")
                print("  请确保Ollama已启动: ollama serve")
        else:
            raise ValueError(f"不支持的模型类型: {model_type}，支持的类型: openai, ollama")
        
        # 基础系统提示词
        self.base_system_prompt = """你是一个电力系统电压控制专家。你需要根据当前电力系统状态，为每个PV逆变器生成无功功率控制动作。

任务目标：
- 保持所有节点电压在 0.95 p.u. 到 1.05 p.u. 之间
- 最小化无功功率使用（降低网损）
- 动作范围：-{action_scale} 到 {action_scale}（连续值）

动作含义：
- 动作值 > 0：产生感性无功功率（提高电压）
- 动作值 < 0：产生容性无功功率（降低电压）
- 动作值 = 0：不产生无功功率
- 绝对值越大，使用的无功功率容量越多

请根据观测到的电压、负荷、PV功率等信息，为每个智能体（PV逆变器）生成合适的动作值。""".format(action_scale=action_scale)
    
    def observation_to_text(
        self,
        obs: List[np.ndarray],
        state: np.ndarray,
        info: Dict,
        agent_id: Optional[int] = None
    ) -> str:
        """
        将MAPDN观测转换为文本描述
        
        Args:
            obs: 智能体观测列表（每个智能体一个观测向量）
            state: 全局状态
            info: 环境信息字典
            agent_id: 智能体ID（如果为None，返回所有智能体的信息）
            
        Returns:
            文本描述
        """
        lines = []
        lines.append("=== 电力系统当前状态 ===\n")
        
        # 电压信息
        if 'voltages' in info:
            voltages = info['voltages']
            lines.append("--- 节点电压 ---")
            lines.append(f"总节点数: {len(voltages)}")
            
            # 统计电压分布
            v_lower, v_upper = 0.95, 1.05
            violations = [v for v in voltages if v < v_lower or v > v_upper]
            safe = [v for v in voltages if v_lower <= v <= v_upper]
            
            lines.append(f"安全电压节点数: {len(safe)}/{len(voltages)}")
            lines.append(f"电压越限节点数: {len(violations)}")
            
            if violations:
                lines.append("\n越限节点详情:")
                for i, v in enumerate(voltages):
                    if v < v_lower or v > v_upper:
                        status = "欠电压" if v < v_lower else "过电压"
                        lines.append(f"  节点 {i}: {v:.4f} p.u. ({status})")
            
            lines.append(f"\n平均电压: {np.mean(voltages):.4f} p.u.")
            lines.append(f"电压范围: [{np.min(voltages):.4f}, {np.max(voltages):.4f}] p.u.")
        
        # PV功率信息
        if 'pv_power' in info:
            pv_power = info['pv_power']
            lines.append(f"\n--- PV功率 ---")
            lines.append(f"总PV数: {len(pv_power)}")
            lines.append(f"总PV有功功率: {np.sum(pv_power):.2f} MW")
            for i, p in enumerate(pv_power[:10]):  # 显示前10个
                lines.append(f"  PV {i}: {p:.2f} MW")
        
        # 负荷信息
        if 'load_power' in info:
            load_power = info['load_power']
            lines.append(f"\n--- 负荷功率 ---")
            lines.append(f"总负荷有功功率: {np.sum(load_power):.2f} MW")
        
        # 当前无功功率
        if 'q_mvar' in info:
            q_mvar = info['q_mvar']
            lines.append(f"\n--- 当前无功功率 ---")
            lines.append(f"总无功功率: {np.sum(q_mvar):.2f} MVar")
            for i, q in enumerate(q_mvar[:10]):  # 显示前10个
                lines.append(f"  PV {i}: {q:.2f} MVar")
        
        # 功率损失
        if 'q_loss' in info:
            lines.append(f"\n--- 功率损失 ---")
            lines.append(f"无功功率损失: {info['q_loss']:.4f}")
        
        # 如果指定了智能体ID，添加该智能体的局部观测
        if agent_id is not None and agent_id < len(obs):
            lines.append(f"\n--- 智能体 {agent_id} 局部观测 ---")
            agent_obs = obs[agent_id]
            lines.append(f"观测维度: {len(agent_obs)}")
            # 可以添加更详细的局部观测解析
        
        return "\n".join(lines)
    
    def generate_action(
        self,
        obs: List[np.ndarray],
        state: np.ndarray,
        info: Dict,
        num_agents: int,
        system_prompt: Optional[str] = None,
        previous_performance: Optional[Dict] = None,
        temperature: float = 0.7
    ) -> np.ndarray:
        """
        调用大模型生成动作
        
        Args:
            obs: 智能体观测列表
            state: 全局状态
            info: 环境信息
            num_agents: 智能体数量
            system_prompt: 自定义系统提示词（可选）
            previous_performance: 上一轮的性能数据（用于改进策略）
            temperature: 采样温度（默认0.7）
            
        Returns:
            动作数组，形状为 (num_agents,)
        """
        candidates = self.generate_multiple_candidates(
            obs=obs,
            state=state,
            info=info,
            num_agents=num_agents,
            num_candidates=1,
            system_prompt=system_prompt,
            previous_performance=previous_performance,
            temperature=temperature
        )
        return candidates[0] if candidates else np.zeros(num_agents)

    def generate_multiple_candidates(
        self,
        obs: List[np.ndarray],
        state: np.ndarray,
        info: Dict,
        num_agents: int,
        num_candidates: int = 5,
        system_prompt: Optional[str] = None,
        previous_performance: Optional[Dict] = None,
        temperature: float = 0.8
    ) -> List[np.ndarray]:
        """
        调用大模型生成多个动作候选
        
        Args:
            obs: 智能体观测列表
            state: 全局状态
            info: 环境信息
            num_agents: 智能体数量
            num_candidates: 生成的候选数量
            system_prompt: 自定义系统提示词
            previous_performance: 上一轮的性能数据
            temperature: 采样温度（较高温度利于生成多样化候选）
            
        Returns:
            动作数组列表，每个数组形状为 (num_agents,)
        """
        # 构建观测文本
        obs_text = self.observation_to_text(obs, state, info)
        
        # 构建用户提示词
        user_prompt = f"""请根据以下电力系统状态，为 {num_agents} 个PV逆变器生成无功功率控制动作。

{obs_text}

要求：
1. 输出 {num_agents} 个动作值，每个值在 [-{self.action_scale}, {self.action_scale}] 范围内
2. 如果电压越限，优先调整相关节点的PV动作
3. 如果电压正常，尽量减小动作值以降低网损
4. 输出格式：JSON格式，键为 "actions"，值为动作数组

示例输出格式：
{{
  "actions": [0.3, -0.2, 0.5, 0.1, ...]
}}"""
        
        if previous_performance:
            user_prompt += f"\n\n上一轮性能反馈：\n"
            user_prompt += f"- 电压越限率: {previous_performance.get('avg_violation_percentage', 'N/A')}\n"
            user_prompt += f"- 功率损失: {previous_performance.get('power_loss', 'N/A')}\n"
            user_prompt += "请根据反馈改进动作策略。"
        
        # 使用系统提示词
        sys_prompt = system_prompt or self.base_system_prompt
        
        candidates = []
        try:
            if self.model_type == "openai":
                # OpenAI 支持一次请求返回多个候选 (n 参数)
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    temperature=temperature,
                    n=num_candidates,
                    max_tokens=500
                )
                for choice in response.choices:
                    response_text = choice.message.content.strip()
                    actions = self._parse_action_text(response_text, num_agents)
                    candidates.append(actions)
                
            elif self.model_type == "ollama":
                # Ollama 通常需要循环请求来获取多个候选
                for i in range(num_candidates):
                    url = f"{self.base_url}/api/chat"
                    payload = {
                        "model": self.model,
                        "messages": [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": user_prompt}
                        ],
                        "stream": False,
                        "options": {
                            "temperature": temperature,
                            "num_predict": 500
                        }
                    }
                    response = requests.post(url, json=payload, timeout=120)
                    response.raise_for_status()
                    result = response.json()
                    response_text = result["message"]["content"].strip()
                    actions = self._parse_action_text(response_text, num_agents)
                    candidates.append(actions)
            else:
                raise ValueError(f"不支持的模型类型: {self.model_type}")
            
            return candidates
            
        except Exception as e:
            print(f"Error generating candidates: {e}")
            # 如果失败且列表为空，至少返回一个零动作
            if not candidates:
                candidates.append(np.zeros(num_agents))
            return candidates
    
    def _parse_action_text(self, action_text: str, num_agents: int) -> np.ndarray:
        """
        解析大模型输出的动作文本
        
        Args:
            action_text: 大模型输出的文本
            num_agents: 智能体数量
            
        Returns:
            动作数组
        """
        # 尝试解析JSON格式
        try:
            # 提取JSON部分
            json_match = re.search(r'\{[^{}]*"actions"[^{}]*\[[^\]]+\][^{}]*\}', action_text, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
                data = json.loads(json_str)
                if "actions" in data:
                    actions = np.array(data["actions"], dtype=np.float32)
                    if len(actions) == num_agents:
                        # 裁剪到有效范围
                        actions = np.clip(actions, -self.action_scale, self.action_scale)
                        return actions
        except Exception as e:
            print(f"JSON解析失败: {e}")
        
        # 尝试直接提取数字数组
        try:
            # 查找形如 [0.1, 0.2, ...] 的数组
            array_match = re.search(r'\[([^\]]+)\]', action_text)
            if array_match:
                array_str = array_match.group(1)
                numbers = re.findall(r'-?\d+\.?\d*', array_str)
                if len(numbers) >= num_agents:
                    actions = np.array([float(n) for n in numbers[:num_agents]], dtype=np.float32)
                    actions = np.clip(actions, -self.action_scale, self.action_scale)
                    return actions
        except Exception as e:
            print(f"数组解析失败: {e}")
        
        # 提取所有数字
        try:
            numbers = re.findall(r'-?\d+\.?\d*', action_text)
            if len(numbers) >= num_agents:
                actions = np.array([float(n) for n in numbers[:num_agents]], dtype=np.float32)
                actions = np.clip(actions, -self.action_scale, self.action_scale)
                return actions
        except Exception as e:
            print(f"数字提取失败: {e}")
        
        # 如果都失败了，返回零动作
        print(f"警告：无法解析动作文本，返回零动作。文本内容：\n{action_text[:200]}")
        return np.zeros(num_agents)
    
    def update_system_prompt(self, new_prompt: str):
        """更新系统提示词（用于策略迭代改进）"""
        self.base_system_prompt = new_prompt

