# LLM Strategy Optimizer 使用说明

## 概述

`llm_strategy_optimizer.py` 是一个自动化工具，使用LLM（OpenAI API）作为Policy Designer来迭代优化MAPDN环境的奖励函数。

## 核心功能

1. **LLM奖励函数生成**: 使用OpenAI API生成Python奖励函数代码
2. **动态代码加载**: 将生成的代码写入临时文件并动态导入
3. **训练与评估**: 自动运行训练和测试，收集性能指标
4. **迭代优化**: 基于评估结果迭代改进奖励函数

## 工作流程

```
迭代循环:
  1. 调用LLM生成奖励函数代码
  2. 将代码写入临时文件并动态加载
  3. 使用LLMRewardWrapper包装环境
  4. 训练智能体（默认1000步）
  5. 在测试集上评估（电压方差、越限次数）
  6. 将结果反馈给LLM，生成改进的奖励函数
  7. 重复步骤2-6
```

## 安装依赖

确保已安装OpenAI Python库：

```bash
pip install openai
```

设置API密钥：

```bash
export OPENAI_API_KEY="your-api-key-here"
```

## 基本使用

### 命令行运行

```bash
python llm_strategy_optimizer.py \
    --scenario case33_3min_final \
    --mode distributed \
    --alg maddpg \
    --max-iterations 5 \
    --train-steps 1000 \
    --test-episodes 10 \
    --save-path ./llm_optimizer_results/
```

### 参数说明

- `--scenario`: 场景名称 (case33_3min_final / case141_3min_final / case322_3min_final)
- `--mode`: 模式 (distributed / decentralised)
- `--alg`: 算法名称 (maddpg / matd3 / ippo 等)
- `--voltage-barrier-type`: 电压barrier类型 (l1 / l2 / bowl 等)
- `--max-iterations`: 最大迭代次数 (默认: 5)
- `--train-steps`: 每次迭代的训练步数 (默认: 1000)
- `--test-episodes`: 每次评估的测试episode数 (默认: 10)
- `--save-path`: 结果保存路径 (默认: ./llm_optimizer_results/)
- `--llm-reward-weight`: LLM奖励权重 (默认: 0.5)
- `--llm-reward-mode`: 奖励组合模式 (additive / multiplicative / replace)
- `--api-key`: OpenAI API密钥 (或设置环境变量)
- `--model`: LLM模型名称 (默认: gpt-4)
- `--base-url`: 自定义API基础URL (用于其他提供商)

## 输出结果

### 目录结构

```
llm_optimizer_results/
├── optimization_results.json      # 所有迭代的结果汇总
├── temp_reward_functions/         # 生成的奖励函数代码
│   ├── reward_iteration_0.py
│   ├── reward_iteration_1.py
│   └── ...
├── iteration_0/
│   ├── model_save/
│   │   └── model.pt               # 训练好的模型
│   └── tensorboard/               # TensorBoard日志
├── iteration_1/
│   └── ...
└── ...
```

### 结果文件格式

`optimization_results.json` 包含每次迭代的详细信息：

```json
[
  {
    "iteration": 0,
    "reward_code": "def calculate_llm_reward(obs, action, info):\n    ...",
    "reward_code_file": "./llm_optimizer_results/temp_reward_functions/reward_iteration_0.py",
    "eval_results": {
      "voltage_variance": 0.0234,
      "violation_count": 15,
      "avg_violation_percentage": 0.0312
    },
    "timestamp": "2024-01-01T12:00:00"
  },
  ...
]
```

## 评估指标

每次迭代后，脚本会评估以下指标：

1. **电压方差 (voltage_variance)**: 电压的标准差，越小越好
2. **越限次数 (violation_count)**: 电压超出[0.95, 1.05] p.u.的次数，越少越好
3. **平均越限百分比 (avg_violation_percentage)**: 平均每个时间步的越限比例

这些指标会被传递给LLM，用于生成改进的奖励函数。

## LLM提示词设计

系统提示词包含：

- 环境信息（电压约束、观测、动作、信息字典）
- 目标说明（最小化电压越限和网损）
- 代码格式要求

用户提示词包含：

- 当前迭代次数
- 之前迭代的评估结果（用于改进）

## 自定义使用

### 在Python代码中使用

```python
from llm_strategy_optimizer import (
    LLMRewardGenerator,
    RewardFunctionLoader,
    LLMStrategyOptimizer
)
import yaml

# 加载配置
with open("./args/env_args/var_voltage_control.yaml", "r") as f:
    env_config_dict = yaml.safe_load(f)["env_args"]

with open("./args/alg_args/maddpg.yaml", "r") as f:
    alg_config_dict = yaml.safe_load(f)["alg_args"]

# 创建LLM生成器
llm_generator = LLMRewardGenerator(
    api_key="REDACTED",
    model="gpt-4"
)

# 创建优化器
optimizer = LLMStrategyOptimizer(
    env_config_dict=env_config_dict,
    alg_config_dict=alg_config_dict,
    llm_generator=llm_generator,
    train_steps=1000,
    test_episodes=10
)

# 运行优化
results = optimizer.optimize(max_iterations=5)
```

### 提供初始奖励函数

```python
initial_code = """
def calculate_llm_reward(obs, action, info):
    v_violation = info.get('percentage_of_v_out_of_control', 0.0)
    return -v_violation * 10.0
"""

results = optimizer.optimize(
    max_iterations=5,
    initial_reward_code=initial_code
)
```

## 注意事项

1. **API成本**: 每次迭代都会调用LLM API，注意成本控制
2. **训练时间**: 训练1000步可能需要较长时间，建议先用较少步数测试
3. **代码验证**: 生成的代码会自动验证，无效代码会跳过该迭代
4. **结果保存**: 所有结果自动保存，可以随时查看历史迭代

## 故障排除

### LLM API调用失败

- 检查API密钥是否正确
- 检查网络连接
- 检查API配额

### 生成的代码无法加载

- 检查代码是否正确定义了 `calculate_llm_reward` 函数
- 查看临时文件中的代码内容
- 确保代码语法正确

### 训练失败

- 检查环境配置是否正确
- 检查算法配置是否兼容
- 查看错误日志

## 示例输出

```
================================================================================
LLM Strategy Optimizer for MAPDN
================================================================================
Training steps per iteration: 1000
Test episodes per iteration: 10
Max iterations: 5

================================================================================
Iteration 1/5
================================================================================

Step 1: Generating reward function with LLM...
Reward function code saved to: ./llm_optimizer_results/temp_reward_functions/reward_iteration_0.py

Generated code:
--------------------------------------------------------------------------------
def calculate_llm_reward(obs, action, info):
    v_violation = info.get('percentage_of_v_out_of_control', 0.0)
    v_deviation = info.get('average_voltage_deviation', 0.0)
    return -v_violation * 20.0 - v_deviation * 5.0
--------------------------------------------------------------------------------

Step 2: Loading reward function...
✓ Reward function loaded successfully

Step 3: Training agent (1000 steps)...
✓ Training completed

Step 4: Evaluating on test set (10 episodes)...
✓ Evaluation completed

Evaluation Results:
  Voltage Variance: 0.0234
  Violation Count: 15
  Avg Violation %: 3.12%

Iteration 1 completed!
```

## 扩展功能

### 使用其他LLM提供商

```bash
python llm_strategy_optimizer.py \
    --base-url "https://api.openai.com/v1" \
    --model "gpt-4" \
    ...
```

### 调整奖励权重

```bash
python llm_strategy_optimizer.py \
    --llm-reward-weight 0.8 \
    --llm-reward-mode "multiplicative" \
    ...
```

