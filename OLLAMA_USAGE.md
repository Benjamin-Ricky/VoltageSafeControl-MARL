# Ollama 使用指南 - MAPDN LLM优化器

## 概述

MAPDN的`llm_strategy_optimizer.py`现在支持使用本地Ollama部署的模型，无需OpenAI API密钥，完全免费使用。

## 安装Ollama

### Linux/macOS

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

### Windows

从 [Ollama官网](https://ollama.com/download) 下载安装程序。

## 启动Ollama服务

```bash
ollama serve
```

服务默认运行在 `http://localhost:11434`

## 下载模型

```bash
# 推荐模型（按大小和性能）
ollama pull qwen2.5:7b      # 7B参数，速度快
ollama pull qwen2.5:14b     # 14B参数，平衡
ollama pull qwen2.5:32b     # 32B参数，质量高但慢

# 其他可选模型
ollama pull llama2         # Meta的Llama2
ollama pull mistral        # Mistral模型
ollama pull codellama      # 代码专用模型
```

## 使用方法

### 基本使用

```bash
# 激活环境
conda activate grid2op_llm

# 确保Ollama服务运行
ollama serve  # 在另一个终端运行

# 使用Ollama运行优化器
cd /home/rag/code/test_cy/MAPDN
python llm_strategy_optimizer.py \
    --model-type ollama \
    --model qwen2.5:7b \
    --scenario case33_3min_final \
    --max-iterations 3 \
    --train-steps 500 \
    --test-episodes 5
```

### 完整参数示例

```bash
python llm_strategy_optimizer.py \
    --model-type ollama \
    --model qwen2.5:7b \
    --base-url http://localhost:11434 \
    --scenario case33_3min_final \
    --mode distributed \
    --alg maddpg \
    --max-iterations 5 \
    --train-steps 1000 \
    --test-episodes 10 \
    --use-reflection
```

### 自定义Ollama服务地址

如果Ollama运行在其他机器或端口：

```bash
python llm_strategy_optimizer.py \
    --model-type ollama \
    --model qwen2.5:7b \
    --base-url http://REDACTED \
    --scenario case33_3min_final
```

## 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--model-type` | 模型类型：`openai` 或 `ollama` | `openai` |
| `--model` | 模型名称（Ollama: `qwen2.5:7b`，OpenAI: `gpt-4`） | `gpt-4` |
| `--base-url` | API基础URL（Ollama默认: `http://localhost:11434`） | `None` |
| `--api-key` | API密钥（Ollama不需要，OpenAI需要） | `None` |

## 模型选择建议

### 快速测试（推荐）

```bash
--model qwen2.5:7b
```
- 速度快，响应时间短
- 适合快速迭代和测试
- 内存占用较小（~4GB）

### 平衡性能

```bash
--model qwen2.5:14b
```
- 速度和质量的平衡
- 适合正式实验
- 内存占用中等（~8GB）

### 最佳质量

```bash
--model qwen2.5:32b
```
- 生成质量最高
- 响应时间较长
- 需要较大内存（~20GB）

## 对比：OpenAI vs Ollama

| 特性 | OpenAI | Ollama |
|------|--------|--------|
| 成本 | 按token收费 | 完全免费 |
| 速度 | 快（云端） | 取决于本地硬件 |
| 隐私 | 数据发送到云端 | 完全本地 |
| 网络 | 需要网络连接 | 无需网络 |
| 模型选择 | 固定模型 | 可自由选择 |
| API密钥 | 需要 | 不需要 |

## 故障排除

### 问题1: 无法连接到Ollama

```
⚠ 无法连接到Ollama服务 (http://localhost:11434)
```

**解决方案**:
1. 确保Ollama服务已启动：`ollama serve`
2. 检查端口是否正确（默认11434）
3. 如果使用自定义地址，检查`--base-url`参数

### 问题2: 模型不存在

```
Error: model 'xxx' not found
```

**解决方案**:
```bash
# 查看已安装的模型
ollama list

# 下载缺失的模型
ollama pull qwen2.5:7b
```

### 问题3: 响应时间过长

**解决方案**:
1. 使用更小的模型（如7b而不是32b）
2. 减少`num_predict`参数（在代码中调整）
3. 使用更快的硬件（GPU加速）

### 问题4: 内存不足

**解决方案**:
1. 使用更小的模型
2. 关闭其他占用内存的程序
3. 增加系统交换空间

## 性能优化

### GPU加速

Ollama自动使用GPU（如果可用）。检查GPU使用：

```bash
# 查看GPU使用情况
nvidia-smi

# 或使用其他GPU监控工具
```

### 调整生成参数

在代码中可以调整Ollama的生成参数：

```python
payload = {
    "model": self.model,
    "messages": [...],
    "stream": False,
    "options": {
        "temperature": 0.7,      # 降低温度可提高一致性
        "num_predict": 1000,     # 减少token数可加快速度
        "top_p": 0.9,            # 核采样参数
        "top_k": 40              # Top-K采样
    }
}
```

## 示例输出

使用Ollama时，启动时会显示：

```
✓ Ollama连接成功: http://localhost:11434
  使用模型: qwen2.5:7b

================================================================================
LLM Strategy Optimizer for MAPDN
================================================================================
Training steps per iteration: 1000
Test episodes per iteration: 10
Max iterations: 5
Reflection loop: Enabled

================================================================================
Iteration 1/5
================================================================================

Step 1: Generating reward function with LLM...
...
```

## 最佳实践

1. **首次使用**: 先用小模型（7b）测试，确保流程正常
2. **正式实验**: 使用中等模型（14b）平衡质量和速度
3. **最终优化**: 使用大模型（32b）获得最佳结果
4. **批量运行**: 考虑在后台运行Ollama服务
5. **监控资源**: 注意内存和GPU使用情况

## 与Grid2Op评估系统的一致性

MAPDN的Ollama接口与Grid2Op评估系统保持一致：
- 相同的API格式
- 相同的错误处理
- 相同的连接测试机制

这使得两个系统可以在同一环境中无缝切换使用。

