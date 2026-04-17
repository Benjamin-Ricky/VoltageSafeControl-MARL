# 安装指南 - 基于grid2op_llm环境

## 前提条件

- 已有conda环境：`grid2op_llm`
- Python版本：3.9+（推荐3.10）

## 一、激活环境

```bash
conda activate grid2op_llm
```

## 二、安装Grid2Op评估系统

### 2.1 安装Grid2Op

```bash
# 进入Grid2Op目录
cd /home/rag/code/test_cy/Grid2Op

# 安装Grid2Op（开发模式）
pip install -e .

# 安装可选依赖（用于可视化等功能）
pip install -e .[optional]
```

### 2.2 安装评估系统依赖

```bash
# 进入评估系统目录
cd llm_dispatch_evaluator

# 安装依赖
pip install -r requirements.txt
```

### 2.3 验证Grid2Op安装

```bash
# 测试Grid2Op
python -c "import grid2op; print('Grid2Op版本:', grid2op.__version__)"

# 测试评估系统
python test_installation.py
```

## 三、安装MAPDN相关依赖

### 3.1 安装核心依赖

```bash
# 进入MAPDN目录
cd /home/rag/code/test_cy/MAPDN

# 安装关键依赖（检查是否已安装）
pip install pandapower>=3.3.0
pip install tensorboardx>=2.6.4
pip install torch>=2.9.0
pip install gym==0.26.2
pip install pyyaml>=6.0.3
pip install scipy>=1.15.0
pip install networkx>=3.4.0
```

### 3.2 验证MAPDN安装

```bash
# 测试MAPDN环境
python -c "from environments.var_voltage_control.voltage_control_env import VoltageControl; print('✓ VoltageControl导入成功')"

# 测试LLMRewardWrapper
python -c "from environments.var_voltage_control.LLMRewardWrapper import LLMRewardWrapper; print('✓ LLMRewardWrapper导入成功')"

# 测试优化器
python -c "from llm_strategy_optimizer import LLMStrategyOptimizer; print('✓ LLM优化器导入成功')"
```

## 四、安装大模型接口

### 4.1 OpenAI API（可选）

```bash
pip install openai>=1.0.0
```

### 4.2 Ollama（推荐，本地免费）

```bash
# 安装Ollama（如果还没安装）
curl -fsSL https://ollama.com/install.sh | sh

# Python只需要requests库（通常已安装）
pip install requests>=2.25.0

# 启动Ollama服务
ollama serve

# 下载模型（新终端）
ollama pull qwen2.5:7b  # 或 qwen2.5:32b
```

## 五、配置API密钥

### 5.1 OpenAI API

```bash
export OPENAI_API_KEY="your-api-key-here"
# 或添加到 ~/.bashrc
echo 'export OPENAI_API_KEY="your-api-key-here"' >> ~/.bashrc
source ~/.bashrc
```

### 5.2 Ollama

无需API密钥，只需确保服务运行：
```bash
ollama serve
```

## 六、下载MAPDN数据（如果使用MAPDN）

```bash
# 下载电压控制数据
# 从 https://huggingface.co/datasets/hsvgbkhgbv/Multi-Agent-Power-Distribution-Networks/resolve/main/voltage_control_data.zip

# 解压后移动到
cd /home/rag/code/test_cy/MAPDN/environments/var_voltage_control/
mkdir -p data
# 将解压的文件夹（case33_3min_final, case141_3min_final, case322_3min_final）移动到 data/ 目录
```

## 七、完整安装脚本

创建一键安装脚本：

```bash
#!/bin/bash
# install_all.sh

echo "=========================================="
echo "安装Grid2Op和MAPDN系统"
echo "=========================================="

# 激活环境
source $(conda info --base)/etc/profile.d/conda.sh
conda activate grid2op_llm

# 1. 安装Grid2Op
echo ""
echo "[1/5] 安装Grid2Op..."
cd /home/rag/code/test_cy/Grid2Op
pip install -e . > /dev/null 2>&1
pip install -e .[optional] > /dev/null 2>&1
echo "✓ Grid2Op安装完成"

# 2. 安装Grid2Op评估系统依赖
echo ""
echo "[2/5] 安装Grid2Op评估系统依赖..."
cd llm_dispatch_evaluator
pip install -r requirements.txt > /dev/null 2>&1
echo "✓ 评估系统依赖安装完成"

# 3. 安装MAPDN依赖
echo ""
echo "[3/5] 安装MAPDN依赖..."
cd /home/rag/code/test_cy/MAPDN
pip install pandapower>=3.3.0 tensorboardx>=2.6.4 torch>=2.9.0 gym==0.26.2 pyyaml>=6.0.3 > /dev/null 2>&1
echo "✓ MAPDN依赖安装完成"

# 4. 安装大模型接口
echo ""
echo "[4/5] 安装大模型接口..."
pip install openai>=1.0.0 requests>=2.25.0 > /dev/null 2>&1
echo "✓ 大模型接口安装完成"

# 5. 验证安装
echo ""
echo "[5/5] 验证安装..."
cd /home/rag/code/test_cy/Grid2Op/llm_dispatch_evaluator
python test_installation.py

echo ""
echo "=========================================="
echo "安装完成！"
echo "=========================================="
echo ""
echo "下一步："
echo "1. 设置API密钥: export OPENAI_API_KEY='your-key'"
echo "2. 或启动Ollama: ollama serve"
echo "3. 运行Grid2Op评估: python -m llm_dispatch_evaluator.main"
echo "4. 运行MAPDN优化器: python llm_strategy_optimizer.py"
```

## 八、依赖冲突处理

如果遇到依赖冲突：

### 8.1 检查版本

```bash
pip list | grep -E "pandapower|torch|numpy|pandas"
```

### 8.2 常见冲突解决

```bash
# 如果pandas版本冲突
pip install "pandas>=1.0.3,<3"

# 如果numpy版本冲突
pip install "numpy>=1.20.0,<2"

# 如果torch版本冲突（MAPDN需要2.9.0）
pip install torch==2.9.0
```

## 九、测试安装

### 9.1 测试Grid2Op评估系统

```bash
cd /home/rag/code/test_cy/Grid2Op/llm_dispatch_evaluator
python test_installation.py
```

### 9.2 测试MAPDN

```bash
cd /home/rag/code/test_cy/MAPDN
python -c "
from environments.var_voltage_control.voltage_control_env import VoltageControl
from environments.var_voltage_control.LLMRewardWrapper import LLMRewardWrapper
from llm_strategy_optimizer import LLMStrategyOptimizer
print('✓ 所有模块导入成功')
"
```

## 十、快速测试

### 10.1 Grid2Op评估系统（快速测试）

```bash
cd /home/rag/code/test_cy/Grid2Op

# 使用Ollama（需要先启动ollama serve）
python -m llm_dispatch_evaluator.main \
    --model_type ollama \
    --model_name qwen2.5:7b \
    --max_steps 10 \
    --n_lines_eval 5
```

### 10.2 MAPDN优化器（快速测试）

```bash
cd /home/rag/code/test_cy/MAPDN

# 快速测试（1次迭代，少量步数）
python llm_strategy_optimizer.py \
    --scenario case33_3min_final \
    --max-iterations 1 \
    --train-steps 100 \
    --test-episodes 2
```

## 十一、故障排除

### 问题1: Grid2Op导入失败

```bash
cd /home/rag/code/test_cy/Grid2Op
pip install -e . --force-reinstall
```

### 问题2: MAPDN环境创建失败

- 检查数据文件是否下载
- 检查pandapower版本：`pip install pandapower==3.3.0`

### 问题3: 大模型API调用失败

- OpenAI: 检查API密钥和网络
- Ollama: 确保`ollama serve`正在运行

### 问题4: 依赖版本冲突

```bash
# 创建新的conda环境（如果冲突严重）
conda create -n mapdn_grid2op python=3.10 -y
conda activate mapdn_grid2op
# 然后重新安装
```

## 十二、环境信息总结

**推荐环境配置**:
- Python: 3.10
- Grid2Op: 最新版本（从源码安装）
- Pandapower: 3.3.0
- PyTorch: 2.9.0
- OpenAI: >=1.0.0
- Requests: >=2.25.0

**已验证兼容性**:
- grid2op_llm环境（Python 3.9+）
- 两个系统可以在同一环境中运行

