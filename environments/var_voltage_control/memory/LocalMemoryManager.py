"""
Local Memory Manager for MAPDN Reward Function Optimization

管理任务内记忆（Local Memory），用于在奖励函数优化过程中：
- 维护全局状态（当前代数、最佳性能、最佳奖励函数ID）
- 记录尝试过的奖励函数策略及其成败（direction board）
- 沉淀可迁移的成功/失败经验（experience_library）

参考EvoControl的LocalMemoryManager设计，适配MAPDN的奖励函数优化场景。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    # Avoid circular import
    from ...llm_strategy_optimizer import LLMRewardGenerator


class LocalMemoryManager:
    """
    本地记忆管理器（JSON 后端）
    
    存储结构：
    {
        "global_status": {
            "current_generation": 5,
            "current_reward_function_id": "Gen5_Reward_2",
            "best_reward_function_id": "Gen3_Reward_4",
            "best_fitness": 0.2341
        },
        
        "direction_board": [
            {
                "direction": "Heavy penalty for voltage violations",
                "description": "Apply strong negative reward when voltage exceeds [0.95, 1.05] p.u. range",
                "status": "Success",  # Success | Failed | Neutral | Untried
                "success_count": 2,
                "failure_count": 1,
                "evidence": [
                    {
                        "reward_function_id": "Gen5_Reward_2",
                        "metrics_delta": "Voltage violation: 5.2% -> 3.1% (-40%)",
                        "code_change": "Increased violation penalty from -10.0 to -20.0",
                        "context": "Case33 scenario with high PV variability",
                        "step_outcome": "Success"
                    }
                ]
            }
        ],
        
        "experience_library": [
            {
                "type": "Success",  # Success | Failure | Neutral
                "title": "Quadratic penalty for voltage deviation",
                "description": "Using squared voltage deviation provides smoother gradient for learning",
                "content": "- Quadratic penalty (v - v_ref)^2 encourages gradual voltage control\n- Better than linear penalty for fine-tuning\n- Works well when voltage is close to bounds",
                "evidence": [
                    {
                        "reward_function_id": "Gen5_Reward_2",
                        "code_change": "Changed from abs(v - 1.0) to (v - 1.0)^2",
                        "metrics_delta": "Voltage variance: 0.023 -> 0.018 (-22%)",
                        "context": "Case33 with moderate load variation"
                    }
                ]
            }
        ]
    }
    """
    
    def __init__(
        self,
        memory_path: str | Path,
        llm_generator: Optional[Any] = None,  # LLMRewardGenerator type, but avoid circular import
        token_limit: int = 3000,
        format_mode: str = "short",
    ) -> None:
        """
        初始化本地记忆管理器。
        
        Args:
            memory_path: 记忆库 JSON 文件路径
            llm_generator: 可选的 LLM 生成器，用于进行记忆提炼
            token_limit: 触发压缩的近似 token/字符阈值
            format_mode: 格式模式 ("short" 或 "full")
        """
        self.path = Path(memory_path)
        self.llm_generator = llm_generator
        self.token_limit = int(token_limit)
        self.format_mode = str(format_mode or "short").lower()
        
    def initialize(self) -> None:
        """确保记忆库文件存在，若不存在则创建空结构。"""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            empty = {
                "global_status": {
                    "current_generation": 0,
                    "current_reward_function_id": None,
                    "best_reward_function_id": None,
                    "best_fitness": float('inf'),
                },
                "direction_board": [],
                "experience_library": [],
            }
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump(empty, f, ensure_ascii=False, indent=2)
    
    def load(self) -> dict[str, Any]:
        """加载记忆库 JSON。"""
        try:
            with open(self.path, encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            return {"global_status": {}, "direction_board": [], "experience_library": []}
        except Exception as e:
            print(f"Warning: Failed to load local memory: {e}")
            return {"global_status": {}, "direction_board": [], "experience_library": []}
    
    def save(self, memory: dict[str, Any]) -> None:
        """保存记忆库 JSON。"""
        try:
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump(memory, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"Error: Failed to save local memory: {e}")
            raise
    
    def render_as_markdown(self, memory: dict[str, Any]) -> str:
        """
        将结构化记忆渲染为简洁的 Markdown 文本，便于注入 System Prompt。
        """
        dirs = memory.get("direction_board") or []
        bank = memory.get("experience_library") or []
        
        lines: list[str] = []
        
        # 总体说明
        lines.append("## Local Memory (Reward Function Evolution History)")
        lines.append("")
        lines.append("This is the accumulated knowledge from previous reward function optimization attempts on THIS scenario.")
        lines.append("**How to use this memory:**")
        lines.append("1. **Learn from successful patterns**: Apply or improve insights from Success experiences.")
        lines.append("2. **Avoid repeated failures**: Do NOT retry directions that have failed multiple times.")
        lines.append("3. **Explore new directions**: If existing directions are exhausted, try fundamentally different approaches.")
        lines.append("")
        
        # Tried Directions 部分
        lines.append("### Tried Directions (Strategy Board)")
        lines.append("")
        lines.append("These are high-level reward function strategies that have been attempted.")
        lines.append("- **[Success]**: This direction worked well. Consider building upon it.")
        lines.append("- **[Failed]**: This direction did NOT work. Do NOT retry the same approach.")
        lines.append("- **[Neutral]**: No effect; may be worth exploring with modifications.")
        lines.append("- **(✓N ✗M)**: N successful attempts, M failed attempts.")
        lines.append("")
        
        if dirs:
            for d in dirs:
                status = d.get("status", "Unknown")
                succ = d.get("success_count", 0)
                fail = d.get("failure_count", 0)
                lines.append(f"- [{status}] {d.get('direction', '')} (✓{succ} ✗{fail}) — {d.get('description', '')}")
        else:
            lines.append("- (No directions recorded yet)")
        lines.append("")
        
        # Learned Patterns 部分
        lines.append("### Learned Patterns (Experience Library)")
        lines.append("")
        lines.append("These are specific insights extracted from successful/failed attempts.")
        lines.append("- **✅ Apply**: Proven techniques that improve performance. Use or Improve Them!")
        lines.append("- **⚠️ Avoid**: Anti-patterns that caused failures. Do NOT repeat these mistakes!")
        lines.append("")
        
        if bank:
            for item in bank:
                item_type = str(item.get("type", "")).strip()
                title = str(item.get("title", "")).strip()
                description = str(item.get("description", "")).strip()
                content = item.get("content", "")
                
                if item_type.lower() == "failure":
                    prefix = "⚠️ Avoid"
                    type_label = "Anti-pattern"
                elif item_type.lower() == "success":
                    prefix = "✅ Apply"
                    type_label = "Better Practice"
                else:
                    prefix = "📝"
                    type_label = "Observation"
                
                lines.append(f"#### {prefix}: {title}")
                lines.append(f"- ({type_label}) {description}")
                lines.append(f"- Detail: {content}")
                lines.append("")
        else:
            lines.append("- (No patterns learned yet)")
        
        return "\n".join(lines)
    
    def extract_and_update(
        self,
        scenario_name: str,
        current_reward_code: str,
        current_performance: dict[str, Any],
        previous_performance: Optional[dict[str, Any]] = None,
        best_performance: Optional[dict[str, Any]] = None,
        reward_function_id: str = "",
    ) -> None:
        """
        根据一次迭代的性能数据，进行记忆提炼并更新本地记忆库。
        
        Args:
            scenario_name: 场景名称
            current_reward_code: 当前奖励函数代码
            current_performance: 当前性能指标
            previous_performance: 之前的性能指标（用于对比）
            best_performance: 最佳性能指标
            reward_function_id: 当前奖励函数ID
        """
        memory = self.load()
        
        # 计算性能差异
        perf_old = previous_performance.get('fitness_score', float('inf')) if previous_performance else None
        perf_new = current_performance.get('fitness_score', float('inf'))
        
        # 判断是成功还是失败
        if perf_old is not None:
            perf_diff = perf_old - perf_new  # 正数表示改进（fitness降低）
        else:
            # 初始解
            perf_diff = float('inf') if not math.isinf(perf_new) else float('-inf')
        
        # 更新全局状态
        gs = memory.get("global_status") or {}
        gs["current_reward_function_id"] = reward_function_id
        if best_performance:
            gs["best_reward_function_id"] = best_performance.get('reward_function_id', reward_function_id)
            gs["best_fitness"] = best_performance.get('fitness_score', perf_new)
        memory["global_status"] = gs
        
        # 如果LLM可用，进行记忆提炼
        if self.llm_generator and abs(perf_diff) > 1e-6:  # 有显著变化
            try:
                # 构建提炼prompt
                extraction_prompt = self._build_extraction_prompt(
                    current_reward_code,
                    previous_performance,
                    current_performance,
                    perf_diff,
                    memory.get("direction_board", [])
                )
                
                # 调用LLM提炼（这里简化处理，实际可以更复杂）
                # 注意：这里需要LLM返回JSON格式的经验
                # 为了简化，我们先用规则提取，后续可以增强
                pass  # TODO: 实现LLM提炼逻辑
            except Exception as e:
                print(f"Warning: Memory extraction failed: {e}")
        
        # 压缩（必要时）并保存
        self.compress_if_needed(memory)
        self.save(memory)
    
    def _build_extraction_prompt(
        self,
        current_code: str,
        previous_perf: Optional[dict],
        current_perf: dict,
        perf_diff: float,
        existing_directions: list[dict],
    ) -> str:
        """构建记忆提炼的prompt（简化版）"""
        prompt = f"""Analyze the reward function optimization step:

Current Reward Function Code:
```python
{current_code}
```

Performance Change:
- Previous: {previous_perf.get('fitness_score', 'N/A') if previous_perf else 'N/A'}
- Current: {current_perf.get('fitness_score', 'N/A')}
- Change: {perf_diff:.4f} ({'improvement' if perf_diff > 0 else 'regression'})

Extract reusable strategies and patterns.
"""
        return prompt
    
    def compress_if_needed(self, memory: dict[str, Any]) -> None:
        """
        如果记忆体量超过阈值，分别压缩 direction_board 和 experience_library。
        """
        try:
            if self._estimate_chars(memory) <= self.token_limit:
                return
            if not self.llm_generator:
                print("Warning: LLM不可用，跳过记忆压缩")
                return
            
            # 分别压缩 direction_board 和 experience_library
            self._compress_direction_board(memory)
            self._compress_experience_library(memory)
            
            print("✓ LLM记忆压缩完成")
        except Exception as e:
            print(f"Warning: 压缩记忆失败: {e}")
    
    def _estimate_chars(self, memory: dict[str, Any]) -> int:
        """粗略估计记忆体量（按字符计）。"""
        try:
            return len(self.render_as_markdown(memory))
        except Exception:
            return 0
    
    def _compress_direction_board(self, memory: dict[str, Any]) -> None:
        """压缩 direction_board。"""
        direction_board = memory.get("direction_board") or []
        if len(direction_board) <= 3:
            return  # 太少，不需要压缩
        
        sys_prompt, user_prompt = self._build_compress_direction_board_prompts(direction_board)
        
        for attempt in range(1, 4):
            try:
                # 调用LLM进行压缩
                if hasattr(self.llm_generator, 'client'):
                    # OpenAI API
                    response = self.llm_generator.client.chat.completions.create(
                        model=self.llm_generator.model,
                        messages=[
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": user_prompt}
                        ],
                        temperature=0.7,
                        max_tokens=2000
                    )
                    llm_response = response.choices[0].message.content.strip()
                else:
                    # Ollama API
                    import requests
                    url = f"{self.llm_generator.base_url}/api/chat"
                    payload = {
                        "model": self.llm_generator.model,
                        "messages": [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": user_prompt}
                        ],
                        "stream": False,
                        "options": {"temperature": 0.7, "num_predict": 2000}
                    }
                    response = requests.post(url, json=payload, timeout=120)
                    response.raise_for_status()
                    result = response.json()
                    llm_response = result["message"]["content"].strip()
                
                # 解析JSON
                parsed = self._parse_llm_json(llm_response)
                db = parsed.get("direction_board")
                if isinstance(db, list):
                    memory["direction_board"] = db
                    print(f"✓ direction_board 压缩成功: {len(direction_board)} -> {len(db)} 条")
                    return
            except Exception as e:
                if attempt == 3:
                    print(f"Warning: direction_board 压缩失败: {e}")
                continue
    
    def _compress_experience_library(self, memory: dict[str, Any]) -> None:
        """压缩 experience_library。"""
        experience_library = memory.get("experience_library") or []
        if len(experience_library) <= 3:
            return  # 太少，不需要压缩
        
        sys_prompt, user_prompt = self._build_compress_experience_library_prompts(experience_library)
        
        for attempt in range(1, 4):
            try:
                # 调用LLM进行压缩
                if hasattr(self.llm_generator, 'client'):
                    # OpenAI API
                    response = self.llm_generator.client.chat.completions.create(
                        model=self.llm_generator.model,
                        messages=[
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": user_prompt}
                        ],
                        temperature=0.7,
                        max_tokens=2000
                    )
                    llm_response = response.choices[0].message.content.strip()
                else:
                    # Ollama API
                    import requests
                    url = f"{self.llm_generator.base_url}/api/chat"
                    payload = {
                        "model": self.llm_generator.model,
                        "messages": [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": user_prompt}
                        ],
                        "stream": False,
                        "options": {"temperature": 0.7, "num_predict": 2000}
                    }
                    response = requests.post(url, json=payload, timeout=120)
                    response.raise_for_status()
                    result = response.json()
                    llm_response = result["message"]["content"].strip()
                
                # 解析JSON
                parsed = self._parse_llm_json(llm_response)
                el = parsed.get("experience_library")
                if isinstance(el, list):
                    memory["experience_library"] = el
                    print(f"✓ experience_library 压缩成功: {len(experience_library)} -> {len(el)} 条")
                    return
            except Exception as e:
                if attempt == 3:
                    print(f"Warning: experience_library 压缩失败: {e}")
                continue
    
    def _parse_llm_json(self, text: str) -> dict[str, Any]:
        """提取并解析 LLM 返回的 JSON 内容。"""
        content = (text or "").strip()
        if not content:
            raise ValueError("空响应内容，无法解析为JSON")
        
        # 尝试直接解析完整JSON
        if content.startswith("{"):
            return json.loads(content)
        
        # 尝试提取JSON片段进行解析
        start_idx = content.find("{")
        end_idx = content.rfind("}") + 1
        if start_idx >= 0 and end_idx > start_idx:
            json_content = content[start_idx:end_idx]
            return json.loads(json_content)
        
        raise ValueError("响应中未找到可解析的JSON内容")
    
    def _build_compress_direction_board_prompts(
        self, direction_board: list[dict[str, Any]]
    ) -> tuple[str, str]:
        """构建压缩 direction_board 的 prompt。"""
        system_prompt = """You are compressing the **direction_board** (Strategy Board) of a reward function optimization agent.

## Task
Consolidate and compress the list of tried reward function strategies while preserving useful information.

## Rules

1. **Merge semantically similar strategies**
   - If multiple entries describe the same idea, merge them.
   - Rewrite as a clear, unique strategy name.

2. **IMPORTANT: Do NOT merge strategies with DIFFERENT failure modes**
   - "Heavy voltage penalty caused instability" and "Light penalty caused violations" are DIFFERENT, keep them separate.

3. **Aggregate counts when merging**
   - When merging similar strategies, SUM their success_count and failure_count.
   - Update status based on aggregated counts.

4. **Prune low-value directions**
   - Remove vague entries.
   - Remove noise entries.
   - Keep roughly **5–10** useful directions.

## Output Format

```json
{
  "thought_process": "Brief explanation.",
  "direction_board": [
    {
      "direction": "Strategy name",
      "description": "1–3 sentences explaining the strategy.",
      "status": "Success | Failed | Neutral",
      "success_count": int,
      "failure_count": int
    }
  ]
}
```
"""
        user_prompt = f"""## Current Direction Board

{json.dumps(direction_board, indent=2, ensure_ascii=False)}

## Task
Compress and consolidate the direction_board above. Output ONLY the valid JSON object.
"""
        return system_prompt, user_prompt
    
    def _build_compress_experience_library_prompts(
        self, experience_library: list[dict[str, Any]]
    ) -> tuple[str, str]:
        """构建压缩 experience_library 的 prompt。"""
        system_prompt = """You are compressing the **experience_library** of a reward function optimization agent.

## Task
Consolidate and compress the list of learned experiences while preserving actionable insights.

## Rules

1. **Merge overlapping experiences**
   - If multiple entries describe the same lesson, merge them into one stronger experience.

2. **IMPORTANT: Do NOT merge experiences with DIFFERENT root causes**
   - "Avoid heavy penalty (causes instability)" and "Avoid light penalty (causes violations)" are DIFFERENT lessons, keep them separate.

3. **Content Guidelines by Type**

   **For Success type:**
   - Title: Describe the successful technique/approach
   - Content: Explain WHY it works and WHAT insight makes it effective

   **For Failure type:**
   - Title: Describe the SPECIFIC mistake
   - Content: Explain WHY it failed and WHAT specific condition triggered the failure

4. **Filter out trivial items**
   - Remove entries that only reflect measurement noise.
   - Keep roughly **5–8** useful experiences.

## Output Format

```json
{
  "thought_process": "Brief explanation (1-2 sentences).",
  "experience_library": [
    {
      "type": "Success | Failure | Neutral",
      "title": "Specific, descriptive title",
      "description": "One-sentence summary of the insight/lesson.",
      "content": "2–6 sentences explaining when/why this works or fails."
    }
  ]
}
```
"""
        user_prompt = f"""## Current Experience Library

{json.dumps(experience_library, indent=2, ensure_ascii=False)}

## Task
Compress and consolidate the experience_library above. Output ONLY the valid JSON object.
"""
        return system_prompt, user_prompt

