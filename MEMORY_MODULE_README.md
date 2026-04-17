# 记忆模块使用说明

## 概述

基于EvoControl的分层经验记忆设计，为MAPDN的LLM奖励函数优化器实现了记忆模块系统。

## 架构

### 1. Local Memory（本地记忆）

**功能**：
- 记录当前场景（scenario）的优化历史
- 维护策略板（direction_board）：记录尝试过的奖励函数策略
- 经验库（experience_library）：提炼的成功/失败模式

**存储位置**：
```
{save_path}/memory/local_memory.json
```

**数据结构**：
```json
{
  "global_status": {
    "current_generation": 5,
    "current_reward_function_id": "Gen5_Reward",
    "best_reward_function_id": "Gen3_Reward",
    "best_fitness": 0.2341
  },
  "direction_board": [
    {
      "direction": "Heavy penalty for voltage violations",
      "description": "Apply strong negative reward when voltage exceeds bounds",
      "status": "Success",
      "success_count": 2,
      "failure_count": 1
    }
  ],
  "experience_library": [
    {
      "type": "Success",
      "title": "Quadratic penalty for voltage deviation",
      "description": "Using squared deviation provides smoother gradient",
      "content": "Detailed explanation..."
    }
  ]
}
```

### 2. Global Memory（全局记忆）

**功能**：
- 跨场景/跨任务的经验复用
- 使用向量检索（可扩展）或关键词匹配
- 存储最佳奖励函数模式

**存储位置**：
```
{save_path}/memory/global_memory/global_memory.json
```

## 使用方法

### 启用记忆模块（默认）

```bash
python llm_strategy_optimizer.py \
    --scenario case33_3min_final \
    --use-memory \
    --max-iterations 5
```

### 禁用记忆模块

```bash
python llm_strategy_optimizer.py \
    --scenario case33_3min_final \
    --no-memory \
    --max-iterations 5
```

## 工作流程

### 每次迭代

1. **检索记忆**：
   - 从Local Memory加载当前场景的历史
   - 从Global Memory检索相似场景的经验

2. **生成奖励函数**：
   - LLM生成时，系统提示词包含：
     - Local Memory的Markdown格式历史
     - Global Memory的相关经验

3. **训练和评估**：
   - 使用新奖励函数训练
   - 评估性能指标

4. **更新记忆**：
   - 更新Local Memory（记录策略和经验）
   - 如果是最佳结果，添加到Global Memory

### 记忆提炼

Local Memory会自动：
- 记录每次迭代的奖励函数代码
- 记录性能变化
- 提炼策略级的变化（成功/失败）

## 输出文件

```
{save_path}/
├── memory/
│   ├── local_memory.json          # 本地记忆（JSON格式）
│   └── global_memory/
│       └── global_memory.json     # 全局记忆（JSON格式）
├── evolution_logs/                # 演化日志
└── temp_reward_functions/         # 临时奖励函数代码
```

## 与EvoControl的对比

| 特性 | EvoControl | MAPDN实现 |
|------|-----------|----------|
| Local Memory | ✅ JSON存储 | ✅ JSON存储 |
| Global Memory | ✅ ChromaDB向量库 | ✅ 简单JSON（可扩展） |
| LLM提炼 | ✅ 自动提炼 | ✅ 支持（需完善） |
| 记忆压缩 | ✅ 自动压缩 | ⚠️ 待实现 |
| 向量检索 | ✅ Embedding模型 | ⚠️ 关键词匹配（可升级） |

## 扩展方向

1. **向量数据库集成**：
   - 集成ChromaDB或Pinecone
   - 使用embedding模型进行相似度搜索

2. **LLM记忆提炼**：
   - 完善自动提炼逻辑
   - 区分策略级变化和噪声

3. **记忆压缩**：
   - 当记忆过大时自动压缩
   - 合并相似经验

4. **跨场景迁移**：
   - 在case33上训练的经验应用到case141
   - 场景相似度匹配

## 示例

### 查看Local Memory

```python
import json

with open("llm_optimizer_results/memory/local_memory.json", "r") as f:
    memory = json.load(f)

print("Tried Directions:")
for d in memory.get("direction_board", []):
    print(f"  - {d['direction']}: {d['status']} (✓{d['success_count']} ✗{d['failure_count']})")

print("\nExperience Library:")
for e in memory.get("experience_library", []):
    print(f"  - [{e['type']}] {e['title']}")
```

### 查看Global Memory

```python
import json

with open("llm_optimizer_results/memory/global_memory/global_memory.json", "r") as f:
    global_mem = json.load(f)

print(f"Total experiences: {len(global_mem)}")
for item in global_mem:
    print(f"  Scenario: {item['metadata'].get('scenario', 'N/A')}")
    print(f"  Fitness: {item['metadata'].get('fitness_score', 'N/A')}")
```

## 注意事项

1. **记忆文件会累积**：定期清理旧记忆或实现压缩机制
2. **LLM提炼需要API调用**：会增加成本和时间
3. **向量检索需要embedding模型**：当前使用简单关键词匹配
4. **记忆质量依赖LLM**：提炼的质量取决于LLM的能力

