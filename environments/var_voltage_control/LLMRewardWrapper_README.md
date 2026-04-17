# LLM Reward Wrapper 使用说明

## 环境分析总结

### 电压控制核心约束

根据 `voltage_control_env.py` 的实现：

- **电压下限**: `v_lower = 0.95 p.u.` (默认值，可通过配置修改)
- **电压上限**: `v_upper = 1.05 p.u.` (默认值，可通过配置修改)
- **约束范围**: `0.95 p.u. ≤ v_k ≤ 1.05 p.u., ∀k ∈ V`

这些约束在代码中定义于：
```python
self.v_lower = getattr(args, "v_lower", 0.95)  # Line 68
self.v_upper = getattr(args, "v_upper", 1.05)  # Line 69
```

### 原始奖励函数逻辑（Primal-Dual方法）

原始奖励函数在 `_calc_reward()` 方法中实现（Line 577-626）：

```python
reward = -loss
where:
    loss = v_loss * voltage_weight + q_loss * q_weight
    v_loss = mean(voltage_barrier.step(v)) * voltage_weight
    q_loss = mean(|q|)  # 平均无功功率损失
```

**Primal约束（电压barrier函数）**:
- 使用电压barrier函数惩罚电压越界
- 支持的barrier类型：`l1`, `l2`, `bowl`, `bump`, `courant_beltrami`
- 例如L1: `l1(v) = |v - v_ref|`，其中 `v_ref = 1.0 p.u.`

**Dual目标（功率损失）**:
- `q_loss = mean(|q|)` - 平均无功功率损失
- 或 `line_loss = mean(pl_mw)` - 平均线路损失（可选）

**权重参数**:
- `voltage_weight`: 电压barrier权重（默认1.0）
- `q_weight`: 无功功率损失权重（默认0.1）

## LLMRewardWrapper 功能

### 核心特性

1. **保留原始Primal-Dual逻辑**: 默认情况下保留环境原有的奖励计算
2. **LLM奖励注入**: 允许外部函数计算LLM奖励
3. **灵活组合模式**: 支持多种奖励组合方式
4. **动态替换接口**: 运行时可以替换奖励函数和权重

### 奖励组合公式

#### 模式1: Additive (加法模式)
```
combined_reward = original_reward + llm_reward_weight * llm_reward
```

#### 模式2: Multiplicative (乘法模式)
```
combined_reward = original_reward * (1 + llm_reward_weight * llm_reward)
```

#### 模式3: Replace (替换模式)
```
combined_reward = llm_reward_weight * llm_reward  # 忽略原始奖励
```

## 使用方法

### 基本使用

```python
from environments.var_voltage_control.voltage_control_env import VoltageControl
from environments.var_voltage_control.LLMRewardWrapper import LLMRewardWrapper

# 1. 创建基础环境
base_env = VoltageControl(env_config_dict)

# 2. 定义LLM奖励函数
def my_llm_reward(obs, action, info):
    # 基于观测、动作和信息计算奖励
    voltage_violation = info.get('percentage_of_v_out_of_control', 0.0)
    return -voltage_violation * 10.0

# 3. 创建包装环境
wrapped_env = LLMRewardWrapper(
    base_env,
    calculate_llm_reward=my_llm_reward,
    llm_reward_weight=0.5,
    llm_reward_mode="additive",
    preserve_original=True
)

# 4. 正常使用环境
state, global_state = wrapped_env.reset()
reward, done, info = wrapped_env.step(actions)
```

### 动态替换奖励函数

```python
# 运行时替换奖励函数
def new_llm_reward(obs, action, info):
    # 新的奖励逻辑
    return compute_new_reward(obs, action, info)

wrapped_env.set_llm_reward_function(new_llm_reward)

# 调整权重
wrapped_env.set_llm_reward_weight(0.8)

# 改变组合模式
wrapped_env.set_llm_reward_mode("multiplicative")
```

### 访问奖励组件

```python
# 获取奖励组件用于分析
reward_components = wrapped_env.get_reward_components()
print(f"Original reward: {reward_components['original_reward']}")
print(f"LLM reward: {reward_components['llm_reward']}")
print(f"Combined reward: {reward_components['combined_reward']}")

# 获取电压约束信息
voltage_constraints = wrapped_env.get_voltage_constraints()
print(f"Voltage range: [{voltage_constraints['v_lower']}, {voltage_constraints['v_upper']}]")
```

## LLM奖励函数接口规范

### 函数签名

```python
def calculate_llm_reward(obs, action, info) -> float:
    """
    Args:
        obs: List of agent observations
            - Each element is a numpy array representing one agent's observation
            - Observation includes: demand, PV, reactive power, voltage, etc.
        
        action: Numpy array of actions
            - Shape: (n_agents,) for distributed mode
            - Values: Continuous actions in range [action_low, action_high]
        
        info: Dictionary containing environment metrics
            - 'percentage_of_v_out_of_control': Percentage of buses outside [0.95, 1.05] p.u.
            - 'average_voltage_deviation': Average deviation from voltage reference
            - 'average_voltage': Mean voltage across all buses
            - 'max_voltage_drop_deviation': Maximum voltage below 0.95 p.u.
            - 'max_voltage_rise_deviation': Maximum voltage above 1.05 p.u.
            - 'q_loss': Average reactive power loss
            - 'total_line_loss': Total line losses
            - 'totally_controllable_ratio': 1.0 if all voltages in range, else 0.0
    
    Returns:
        float, np.ndarray, or list: Reward value(s)
        - Scalar: Single reward value
        - Array/List: Will be averaged to scalar
    """
    pass
```

### 可用的Info字段

从 `_calc_reward()` 方法中，info字典包含：

- `percentage_of_v_out_of_control`: 电压越界百分比
- `percentage_of_lower_than_lower_v`: 低于下限的百分比
- `percentage_of_higher_than_upper_v`: 高于上限的百分比
- `totally_controllable_ratio`: 完全可控比例（0或1）
- `average_voltage_deviation`: 平均电压偏差
- `average_voltage`: 平均电压
- `max_voltage_drop_deviation`: 最大电压下降偏差
- `max_voltage_rise_deviation`: 最大电压上升偏差
- `total_line_loss`: 总线路损失
- `q_loss`: 无功功率损失

## 集成到训练脚本

### 修改训练脚本

在 `train.py` 中，将环境创建部分修改为：

```python
from environments.var_voltage_control.LLMRewardWrapper import LLMRewardWrapper

# 原有代码
env = VoltageControl(env_config_dict)

# 添加包装
def llm_reward_fn(obs, action, info):
    # 你的LLM奖励逻辑
    return compute_llm_reward(obs, action, info)

wrapped_env = LLMRewardWrapper(
    env,
    calculate_llm_reward=llm_reward_fn,
    llm_reward_weight=args.llm_reward_weight,  # 从命令行参数读取
    llm_reward_mode=args.llm_reward_mode,      # 从命令行参数读取
)

# 使用 wrapped_env 替代 env
```

### 从外部脚本加载奖励函数

```python
import importlib.util

# 动态加载奖励函数模块
spec = importlib.util.spec_from_file_location("llm_reward", "path/to/llm_reward.py")
llm_reward_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(llm_reward_module)

# 获取奖励函数
llm_reward_fn = llm_reward_module.calculate_llm_reward

# 创建包装环境
wrapped_env = LLMRewardWrapper(env, calculate_llm_reward=llm_reward_fn)
```

## 注意事项

1. **电压约束**: 始终通过 `get_voltage_constraints()` 获取当前约束值，不要硬编码
2. **奖励范围**: LLM奖励应该与原始奖励在相似的数值范围内，避免权重失衡
3. **性能**: LLM奖励函数会在每一步调用，确保计算效率
4. **错误处理**: Wrapper会自动捕获LLM奖励函数的异常，返回0.0并打印警告

## 示例

完整示例请参考 `LLMRewardWrapper_example.py`

