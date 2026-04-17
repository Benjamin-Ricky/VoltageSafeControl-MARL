# 记忆模块增强说明

## 新增功能

### 1. 向量数据库集成（ChromaDB）

**功能**：
- 使用ChromaDB存储和检索经验向量
- 支持OpenAI和Ollama embedding模型
- 自动降级到关键词检索（如果ChromaDB不可用）

**安装依赖**：
```bash
pip install chromadb
```

**使用OpenAI Embedding**：
```bash
# 自动检测，如果使用OpenAI模型会自动启用
python llm_strategy_optimizer.py \
    --model-type openai \
    --model gpt-4 \
    --scenario case33_3min_final
```

**使用Ollama Embedding**：
```bash
# 需要先下载embedding模型
ollama pull nomic-embed-text

# 运行优化器（自动使用Ollama embedding）
python llm_strategy_optimizer.py \
    --model-type ollama \
    --model qwen2.5:7b \
    --scenario case33_3min_final
```

### 2. 记忆压缩功能

**功能**：
- 当Local Memory超过token_limit（默认3000字符）时自动压缩
- 使用LLM合并相似策略和经验
- 分别压缩direction_board和experience_library

**压缩规则**：
- 合并语义相似的策略
- 聚合成功/失败计数
- 保留5-10个最有用的方向
- 保留5-8个最有用的经验

**触发条件**：
- 记忆体量超过token_limit
- LLM可用
- direction_board或experience_library超过3条

## 文件结构

```
environments/var_voltage_control/memory/
├── __init__.py
├── LocalMemoryManager.py      # 本地记忆（已增强压缩）
├── GlobalMemoryManager.py     # 全局记忆（已增强向量检索）
├── embeddings/
│   ├── __init__.py
│   ├── openai_embedding.py    # OpenAI embedding模型
│   └── ollama_embedding.py    # Ollama embedding模型
└── vector_store/
    ├── __init__.py
    ├── base.py                # 向量存储基类
    └── chroma_backend.py      # ChromaDB实现
```

## 配置

### 自动配置（推荐）

优化器会自动检测并配置：
- 如果使用OpenAI模型 → 自动使用OpenAI embedding
- 如果使用Ollama模型 → 自动尝试Ollama embedding
- 如果ChromaDB未安装 → 降级到关键词检索

### 手动配置

可以在代码中手动指定embedding模型：

```python
from environments.var_voltage_control.memory.embeddings import OpenAIEmbeddingModel

embedding_model = OpenAIEmbeddingModel(
    api_base="https://api.openai.com/v1",
    api_key="REDACTED",
    model="text-embedding-3-small"
)
```

## 工作流程

### 向量检索流程

1. **生成查询**：根据当前场景和问题生成2-3个查询
2. **编码查询**：使用embedding模型将查询编码为向量
3. **向量检索**：在ChromaDB中检索最相似的k个经验
4. **格式化输出**：将检索结果格式化为Markdown注入LLM提示词

### 记忆压缩流程

1. **检查阈值**：每次更新Local Memory后检查字符数
2. **触发压缩**：如果超过token_limit，触发压缩
3. **LLM压缩**：
   - 分别压缩direction_board和experience_library
   - 合并相似项，聚合计数
   - 保留最有价值的经验
4. **保存压缩结果**：更新并保存压缩后的记忆

## 性能优化

### 向量检索优势

- **语义相似度**：比关键词匹配更准确
- **跨场景复用**：找到语义相似但场景不同的经验
- **可扩展性**：支持大规模经验库

### 记忆压缩优势

- **减少token消耗**：压缩后记忆更简洁
- **保留关键信息**：自动识别并保留最有价值的经验
- **防止记忆膨胀**：长期运行不会导致记忆无限增长

## 示例输出

### 向量检索日志

```
✓ ChromaDB initialized at: ./llm_optimizer_results/memory/global_memory/chroma_db
✓ Using OpenAI embedding model for vector retrieval
✓ Experience added to vector database
```

### 记忆压缩日志

```
✓ direction_board 压缩成功: 15 -> 8 条
✓ experience_library 压缩成功: 12 -> 6 条
✓ LLM记忆压缩完成
```

## 故障排除

### ChromaDB未安装

```
Warning: ChromaDB not available (pip install chromadb), falling back to simple storage
```

**解决**：
```bash
pip install chromadb
```

### Ollama embedding模型不存在

```
Warning: Ollama embedding not available: ...
```

**解决**：
```bash
ollama pull nomic-embed-text
# 或使用其他embedding模型
```

### 记忆压缩失败

```
Warning: direction_board 压缩失败: ...
```

**解决**：
- 检查LLM API是否可用
- 检查网络连接
- 压缩失败不影响主流程，会保留原始记忆

## 与EvoControl的对比

| 特性 | EvoControl | MAPDN实现 |
|------|-----------|----------|
| ChromaDB向量库 | ✅ | ✅ |
| OpenAI Embedding | ✅ | ✅ |
| Ollama Embedding | ⚠️ | ✅ 新增 |
| 记忆压缩 | ✅ | ✅ |
| 自动降级 | ⚠️ | ✅ 关键词检索fallback |

## 下一步扩展

1. **批量embedding**：优化批量编码性能
2. **混合检索**：结合向量检索和关键词检索
3. **记忆去重**：自动检测并合并重复经验
4. **记忆评分**：根据使用频率和效果评分经验

