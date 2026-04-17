# LLM策略优化器说明

## 概述

`llm_policy_optimizer.py` 实现了**大模型直接作为策略网络**，替代强化学习算法。

### 核心区别

| 特性 | 原实现（llm_strategy_optimizer） | 新实现（llm_policy_optimizer） |
|------|--------------------------------|-------------------------------|
| **策略来源** | 强化学习算法（MAPPO等） | 大模型直接生成 |
| **大模型作用** | 生成奖励函数 | 生成动作（策略） |
| **训练过程** | 需要RL训练（1000步） | 直接评估，无需训练 |
| **迭代改进** | 改进奖励函数 | 改进系统提示词 |

## 工作流程

```
观测 → 大模型 → 动作 → 环境执行 → 评估 → 改进提示词 → 下一轮
```

### 详细步骤

1. **观测转换**：将MAPDN环境观测转换为文本描述
2. **大模型生成动作**：调用LLM根据观测生成动作值
3. **动作解析**：将LLM输出的文本解析为连续动作数组
4. **环境执行**：将动作输入环境，执行并获取奖励
5. **性能评估**：评估策略好坏（电压越限率、功率损失等）
6. **提示词改进**：基于评估结果改进系统提示词
7. **迭代优化**：重复上述过程

## 文件结构

```
MAPDN/
├── environments/var_voltage_control/
│   └── llm_policy_interface.py      # LLM策略接口
├── llm_policy_optimizer.py          # 策略优化器主程序
└── LLM_POLICY_README.md            # 本文档
```

## 核心组件

### 1. LLMPolicyInterface

**功能**：
- 将观测转换为文本
- 调用大模型生成动作
- 解析动作文本为数值

**关键方法**：
```python
observation_to_text(obs, state, info) -> str
generate_action(obs, state, info, num_agents) -> np.ndarray
_parse_action_text(action_text, num_agents) -> np.ndarray
```

### 2. LLMPolicyEvaluator

**功能**：
- 在测试集上评估策略性能
- 收集性能指标

**评估指标**：
- 平均奖励（avg_reward）
- 电压越限率（avg_violation_percentage）
- 功率损失（avg_q_loss）
- 电压方差（voltage_variance）

### 3. LLMPolicyOptimizer

**功能**：
- 管理优化循环
- 基于性能反馈改进提示词
- 记录优化历史

## 使用方法

### 基本使用

```bash
python llm_policy_optimizer.py \
    --model-type ollama \
    --model qwen2.5:7b \
    --scenario case33_3min_final \
    --max-iterations 5 \
    --test-episodes 10 \
    --max-steps 100
```

### 使用OpenAI

```bash
export OPENAI_API_KEY="your-api-key"
python llm_policy_optimizer.py \
    --model-type openai \
    --model gpt-4 \
    --scenario case33_3min_final \
    --max-iterations 5
```

### 启用记忆和反思

```bash
python llm_policy_optimizer.py \
    --model-type ollama \
    --model qwen2.5:7b \
    --scenario case33_3min_final \
    --use-memory \
    --use-reflection \
    --max-iterations 10
```

## 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--model-type` | 模型类型（openai/ollama） | ollama |
| `--model` | 模型名称 | qwen2.5:7b |
| `--api-key` | OpenAI API密钥 | None |
| `--base-url` | API基础URL | None |
| `--scenario` | 场景名称 | case33_3min_final |
| `--max-iterations` | 最大迭代次数 | 5 |
| `--test-episodes` | 每次评估的episode数 | 10 |
| `--max-steps` | 每个episode的最大步数 | 100 |
| `--use-memory` | 启用记忆系统 | False |
| `--use-reflection` | 启用反思循环 | False |
| `--save-path` | 结果保存路径 | ./llm_policy_results |

## 输出结果

优化过程会生成：

1. **policy_optimization_results.json**：每轮迭代的详细结果
   - 评估指标
   - 系统提示词
   - 时间戳

2. **memory/**：记忆系统数据（如果启用）
   - local_memory.json：本地记忆
   - global_memory/：全局记忆

## 示例输出

```
================================================================================
LLM Policy Optimizer
================================================================================

Max iterations: 5
Test episodes per iteration: 10
Max steps per episode: 100
Memory system: Enabled
Reflection loop: Enabled

================================================================================
Iteration 1/5
================================================================================

Step 1: Evaluating policy...

Evaluation Results:
  Average Reward: -12.3456
  Avg Violation %: 8.50%
  Avg Q Loss: 2.3456
  Voltage Variance: 0.001234

Step 2: Updating local memory...
✓ Local memory updated

Iteration 1 completed!

...

================================================================================
Optimization Summary
================================================================================

Best Performance (Iteration 3):
  Average Reward: -8.1234
  Avg Violation %: 2.10%
  Avg Q Loss: 1.8765
  Voltage Variance: 0.000567

Results saved to: ./llm_policy_results
```

## 与强化学习的对比

### 优势

1. **无需训练**：直接评估，节省时间
2. **可解释性强**：提示词清晰，易于理解
3. **快速迭代**：修改提示词即可改进策略
4. **灵活性强**：可以快速尝试不同的策略思路

### 劣势

1. **性能上限**：可能不如训练充分的RL算法
2. **API成本**：每次生成动作都需要调用LLM
3. **延迟较高**：LLM推理比神经网络慢

## 改进方向

1. **Few-shot Learning**：在提示词中加入成功案例
2. **Fine-tuning**：对LLM进行微调以适应任务
3. **动作缓存**：缓存相似观测的动作
4. **混合策略**：LLM生成初始策略，RL算法微调

## 注意事项

1. **动作解析**：确保LLM输出格式正确，否则会fallback到零动作
2. **API限制**：注意API调用频率限制
3. **成本控制**：OpenAI API按token计费，注意控制成本
4. **观测质量**：观测文本的质量直接影响策略质量

