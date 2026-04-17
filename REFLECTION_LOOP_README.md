# 反思循环（Reflection Loop）与演化算法说明

## 概述

`llm_strategy_optimizer.py` 已集成反思循环机制，实现基于演化算法的奖励函数优化。

## 核心功能

### 1. 反思循环（Reflection Loop）

每一轮训练结束后，系统会：

1. **收集性能数据**：
   - `avg_voltage_violation`: 平均电压越限百分比
   - `power_loss`: 功率损失（q_loss 或 line_loss）
   - `agent_convergence_speed`: 智能体收敛速度（基于策略损失）

2. **分析问题**：
   - 识别电压越限频繁的节点（如果可用）
   - 分析奖励函数的不足

3. **生成改进版本**：
   - 将当前奖励函数代码和性能数据发送给LLM
   - LLM分析问题并生成改进的奖励函数（v+1版本）

### 2. 演化日志系统

`EvolutionLogger` 类记录每一代的：
- 奖励函数代码
- 性能指标
- 适应度分数（Fitness Score）
- 时间戳

## 工作流程

```
Generation 0:
  1. LLM生成初始奖励函数
  2. 训练智能体
  3. 评估性能
  4. 记录到演化日志

Generation 1:
  1. 反思循环：
     - 收集Generation 0的性能数据
     - 分析问题（如：节点X频繁过电压）
     - LLM生成改进版本v2
  2. 训练智能体（使用v2）
  3. 评估性能
  4. 记录到演化日志

Generation 2+:
  重复Generation 1的流程
```

## 性能指标收集

### avg_voltage_violation
从评估结果中提取：
```python
avg_voltage_violation = eval_results.get('avg_violation_percentage', 0.0)
```

### power_loss
优先从测试结果中获取：
```python
if 'mean_test_q_loss' in test_results:
    power_loss = test_results['mean_test_q_loss'][0]
elif 'mean_test_total_line_loss' in test_results:
    power_loss = test_results['mean_test_total_line_loss'][0]
```

### agent_convergence_speed
基于训练统计计算：
```python
# 使用策略损失的倒数作为收敛速度的代理指标
policy_loss = train_stats.get('mean_train_policy_loss', 1.0)
agent_convergence_speed = 1.0 / (abs(policy_loss) + 0.1)
```

## 反思Prompt设计

反思Prompt包含：

1. **当前奖励函数代码**
2. **性能评估数据**：
   - 平均电压越限百分比
   - 功率损失
   - 智能体收敛速度
   - 电压方差
   - 越限次数

3. **问题识别**（如果越限率>5%）：
   - 指出频繁越限问题
   - 要求分析原因
   - 要求修改惩罚项权重或逻辑

4. **改进要求**：
   - 保持函数签名不变
   - 在代码注释中说明改进点
   - 输出优化后的v+1版本

## 演化日志系统

### 日志文件结构

```
evolution_logs/
├── evolution_YYYYMMDD_HHMMSS.csv      # CSV格式的演化记录
├── evolution_YYYYMMDD_HHMMSS.json     # JSON格式的完整记录
└── reward_functions/                  # 每代的奖励函数代码
    ├── generation_000.py
    ├── generation_001.py
    └── ...
```

### CSV格式

包含以下列：
- Generation: 代数
- Timestamp: 时间戳
- Avg_Voltage_Violation: 平均电压越限
- Power_Loss: 功率损失
- Agent_Convergence_Speed: 收敛速度
- Voltage_Variance: 电压方差
- Violation_Count: 越限次数
- Avg_Violation_Percentage: 平均越限百分比
- Reward_Code_File: 代码文件路径
- Fitness_Score: 适应度分数

### 适应度分数计算

```python
fitness = (
    avg_violation * 10.0 +      # 越限权重高
    power_loss * 0.1 +          # 功率损失权重
    voltage_variance * 5.0      # 电压方差权重
)
```

分数越低越好。

## 使用方法

### 启用反思循环（默认）

```bash
python llm_strategy_optimizer.py \
    --scenario case33_3min_final \
    --max-iterations 5 \
    --use-reflection
```

### 禁用反思循环

```bash
python llm_strategy_optimizer.py \
    --scenario case33_3min_final \
    --max-iterations 5 \
    --no-reflection
```

## 输出示例

### 控制台输出

```
================================================================================
Iteration 2/5
================================================================================

Step 1: Generating reward function with LLM...
Using reflection loop to improve reward function...
Generated improved reward function (v3)

Step 2: Loading reward function...
✓ Reward function loaded successfully

Step 3: Training agent...
Training for 4 episodes (approximately 960 steps)...
✓ Training completed

Step 4: Evaluating on test set (10 episodes)...
✓ Evaluation completed

Evaluation Results:
  Voltage Variance: 0.0234
  Violation Count: 15
  Avg Violation %: 3.12%
  Power Loss: 2.345

Step 5: Collecting performance metrics for reflection...
✓ Performance metrics collected:
  Avg Voltage Violation: 0.0312
  Power Loss: 2.345
  Convergence Speed: 0.5234

Step 6: Logging generation 1...
[Evolution Logger] Generation 1 logged:
  Code file: ./llm_optimizer_results/evolution_logs/reward_functions/generation_001.py
  Fitness score: 0.5234
```

### 演化日志

每次迭代后，可以在 `evolution_logs/` 目录查看：
- CSV文件：便于Excel分析
- JSON文件：完整数据
- 代码文件：每代的奖励函数

### 演化摘要

优化结束后会显示：

```
================================================================================
Evolution Summary
================================================================================
Total generations: 5
Best fitness: 0.2341
Worst fitness: 0.8234
Average fitness: 0.4567
Fitness improvement: 0.5893 (↑)

Best generation: 4
  Fitness: 0.2341
  Code file: ./llm_optimizer_results/evolution_logs/reward_functions/generation_004.py
```

## 分析演化过程

### 使用CSV文件

```python
import pandas as pd

# 读取演化记录
df = pd.read_csv('evolution_logs/evolution_YYYYMMDD_HHMMSS.csv')

# 查看适应度趋势
print(df[['Generation', 'Fitness_Score']])

# 查看性能指标变化
print(df[['Generation', 'Avg_Voltage_Violation', 'Power_Loss']])
```

### 使用JSON文件

```python
import json

with open('evolution_logs/evolution_YYYYMMDD_HHMMSS.json', 'r') as f:
    generations = json.load(f)

# 查看最佳代
best = min(generations, key=lambda x: x['fitness_score'])
print(f"Best generation: {best['generation']}")
print(f"Fitness: {best['fitness_score']}")
```

## 反思Prompt示例

发送给LLM的Prompt格式：

```
当前是第 2 代奖励函数。请分析以下性能数据并改进奖励函数。

【当前奖励函数代码】
```python
def calculate_llm_reward(obs, action, info):
    v_violation = info.get('percentage_of_v_out_of_control', 0.0)
    return -v_violation * 10.0
```

【性能评估数据】
- 平均电压越限百分比: 0.0312
- 功率损失: 2.345
- 智能体收敛速度: 0.5234
- 电压方差: 0.0234
- 越限次数: 15

【问题识别】
当前奖励函数导致了频繁的电压越限（平均越限率 3.12%）。
请分析原因并修改奖励函数中的惩罚项权重或逻辑。
特别关注：
1. 电压越限惩罚是否足够强？
2. 不同电压偏差程度的惩罚是否合理？
3. 功率损失与电压控制的权衡是否平衡？

请输出优化后的代码版本 v3，要求：
1. 保持函数签名不变：def calculate_llm_reward(obs, action, info) -> float:
2. 明确说明改进点（在代码注释中）
3. 只输出Python代码，不要输出其他解释或markdown格式
```

## 扩展功能

### 节点分析（未来扩展）

`analyze_node_violations()` 方法目前返回None，可以扩展为：

```python
def analyze_node_violations(self, reward_function, iteration):
    # 运行额外的测试，识别哪些节点频繁越限
    # 返回类似：
    # {
    #     5: "节点5频繁过电压（>1.05 p.u.）",
    #     12: "节点12频繁欠电压（<0.95 p.u.）"
    # }
    pass
```

## 注意事项

1. **API成本**: 每次反思都会调用LLM API，注意成本
2. **训练时间**: 每代都需要完整训练，总时间较长
3. **适应度设计**: 可以根据需求调整适应度分数计算公式
4. **日志管理**: 演化日志会累积，定期清理旧日志

## 最佳实践

1. **初始函数**: 提供合理的初始奖励函数可以加速收敛
2. **迭代次数**: 建议5-10代，过多可能过拟合
3. **适应度权重**: 根据实际需求调整适应度计算中的权重
4. **定期检查**: 查看演化日志，识别改进趋势

