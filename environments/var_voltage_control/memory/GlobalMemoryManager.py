"""
Global Memory Manager for MAPDN Reward Function Optimization

管理跨任务/跨场景的全局记忆，使用向量数据库存储和检索经验。
参考EvoControl的GlobalMemoryManager设计，适配MAPDN的奖励函数优化场景。
"""

from __future__ import annotations

import json
import numpy as np
from typing import Any, Optional, List, TYPE_CHECKING
from pathlib import Path

if TYPE_CHECKING:
    from .vector_store import ChromaMemoryBackend, MemoryBackend
    from .embeddings import OpenAIEmbeddingModel, OllamaEmbeddingModel


class GlobalMemoryManager:
    """
    全局记忆管理器
    
    使用向量数据库（ChromaDB）存储跨场景的经验，支持：
    - 添加经验（reward function patterns）
    - 向量检索相关经验（基于场景相似度）
    - 相关性筛选
    """
    
    def __init__(
        self,
        persist_dir: Optional[str | Path] = None,
        collection_name: str = "mapdn_reward_experiences",
        embedding_model: Optional[Any] = None,
        enabled: bool = True,
        use_vector_db: bool = True,
    ):
        """
        初始化全局记忆管理器。
        
        Args:
            persist_dir: 持久化目录（ChromaDB使用）
            collection_name: 集合名称
            embedding_model: Embedding模型（OpenAIEmbeddingModel或OllamaEmbeddingModel）
            enabled: 是否启用全局记忆
            use_vector_db: 是否使用向量数据库（需要chromadb和embedding_model）
        """
        self.enabled = enabled
        self.persist_dir = Path(persist_dir) if persist_dir else None
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.use_vector_db = use_vector_db and embedding_model is not None
        
        # 初始化向量数据库后端
        self.memory_backend: Optional[Any] = None
        if self.use_vector_db and self.persist_dir:
            try:
                from .vector_store import ChromaMemoryBackend, CHROMADB_AVAILABLE
                if not CHROMADB_AVAILABLE or ChromaMemoryBackend is None:
                    raise ImportError("ChromaDB not installed")
                persist_path = str(self.persist_dir / "chroma_db")
                self.memory_backend = ChromaMemoryBackend(
                    collection_name=collection_name,
                    persist_path=persist_path
                )
                print(f"✓ ChromaDB initialized at: {persist_path}")
            except ImportError:
                print("Warning: ChromaDB not available (pip install chromadb), falling back to simple storage")
                self.use_vector_db = False
            except Exception as e:
                print(f"Warning: Failed to initialize ChromaDB: {e}, falling back to simple storage")
                self.use_vector_db = False
        
        # 如果未使用向量数据库，使用简单的基于关键词的检索
        self._simple_store: List[dict[str, Any]] = []
        
        if self.enabled and self.persist_dir and not self.use_vector_db:
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self._load_simple_store()
    
    def _load_simple_store(self) -> None:
        """加载简单的存储（当没有向量数据库时）"""
        store_file = self.persist_dir / "global_memory.json"
        if store_file.exists():
            try:
                with open(store_file, encoding="utf-8") as f:
                    self._simple_store = json.load(f)
            except Exception:
                self._simple_store = []
    
    def _save_simple_store(self) -> None:
        """保存简单的存储"""
        if self.persist_dir:
            store_file = self.persist_dir / "global_memory.json"
            try:
                with open(store_file, "w", encoding="utf-8") as f:
                    json.dump(self._simple_store, f, ensure_ascii=False, indent=2)
            except Exception as e:
                print(f"Warning: Failed to save global memory: {e}")
    
    def _clean_metadata(self, metadata: dict[str, Any]) -> dict[str, Any]:
        """
        清理元数据，确保所有值都是 ChromaDB 支持的基本类型。
        
        ChromaDB 只支持: str, int, float, bool, None
        不支持: dict, list, numpy 类型等
        
        Args:
            metadata: 原始元数据字典
            
        Returns:
            清理后的元数据字典（展平并转换类型）
        """
        cleaned = {}
        
        for key, value in metadata.items():
            # 跳过 None 值
            if value is None:
                cleaned[key] = None
                continue
            
            # 处理嵌套字典：展平并添加前缀
            if isinstance(value, dict):
                for nested_key, nested_value in value.items():
                    flat_key = f"{key}_{nested_key}"
                    # 递归处理嵌套值
                    if isinstance(nested_value, dict):
                        # 如果还是字典，转换为 JSON 字符串
                        cleaned[flat_key] = json.dumps(nested_value, ensure_ascii=False)
                    else:
                        cleaned[flat_key] = self._convert_to_basic_type(nested_value)
            # 处理列表：转换为 JSON 字符串
            elif isinstance(value, list):
                cleaned[key] = json.dumps(value, ensure_ascii=False)
            else:
                cleaned[key] = self._convert_to_basic_type(value)
        
        return cleaned
    
    def _convert_to_basic_type(self, value: Any) -> Any:
        """
        将值转换为 ChromaDB 支持的基本类型。
        
        Args:
            value: 任意类型的值
            
        Returns:
            基本类型（str, int, float, bool, None）
        """
        # None
        if value is None:
            return None
        
        # 布尔值
        if isinstance(value, bool):
            return value
        
        # numpy 类型
        if isinstance(value, (np.integer, np.int8, np.int16, np.int32, np.int64,
                             np.uint8, np.uint16, np.uint32, np.uint64)):
            return int(value)
        
        if isinstance(value, (np.floating, np.float16, np.float32, np.float64)):
            return float(value)
        
        if isinstance(value, np.bool_):
            return bool(value)
        
        # numpy 数组：转换为列表的 JSON 字符串
        if isinstance(value, np.ndarray):
            return json.dumps(value.tolist(), ensure_ascii=False)
        
        # Python 基本类型
        if isinstance(value, (str, int, float)):
            return value
        
        # 其他类型：转换为字符串
        return str(value)
    
    def add_experience(
        self,
        experience_text: str,
        metadata: dict[str, Any],
    ) -> None:
        """
        添加经验到全局记忆库。
        
        Args:
            experience_text: 经验文本（Markdown格式）
            metadata: 元数据（场景、性能指标等）
        """
        if not self.enabled:
            return
        
        # 清理元数据，确保兼容 ChromaDB
        cleaned_metadata = self._clean_metadata(metadata)
        
        if self.use_vector_db and self.memory_backend and self.embedding_model:
            # 使用向量数据库
            try:
                embedding = self.embedding_model.encode(experience_text)
                item = {
                    "embedding": embedding,
                    "metadata": cleaned_metadata,
                    "document": experience_text
                }
                self.memory_backend.add([item])
                print(f"✓ Experience added to vector database")
            except Exception as e:
                print(f"Warning: Failed to add to vector DB: {e}, falling back to simple storage")
                # Fallback to simple storage
                item = {
                    "content": experience_text,
                    "metadata": metadata,  # 简单存储可以使用原始 metadata
                }
                self._simple_store.append(item)
                self._save_simple_store()
        else:
            # 使用简单存储
            item = {
                "content": experience_text,
                "metadata": metadata,
            }
            self._simple_store.append(item)
            self._save_simple_store()
    
    def retrieve(
        self,
        queries: List[str],
        k: int = 3,
        context: Optional[dict[str, Any]] = None,
    ) -> str:
        """
        根据查询检索相关经验。
        
        Args:
            queries: 查询字符串列表
            k: 每个查询返回的数量
            context: 上下文信息（用于筛选）
            
        Returns:
            格式化后的检索结果字符串
        """
        if not self.enabled:
            return ""
        
        results: List[dict[str, Any]] = []
        seen = set()
        
        if self.use_vector_db and self.memory_backend and self.embedding_model:
            # 使用向量检索
            try:
                for query in queries:
                    query_embedding = self.embedding_model.encode(query)
                    ret = self.memory_backend.query(query_embedding, k=k)
                    
                    documents = ret.get("documents", [])
                    metadatas = ret.get("metadatas", [])
                    distances = ret.get("distances", [])
                    
                    for i, doc in enumerate(documents):
                        doc_id = f"vec_{i}_{hash(doc)}"
                        if doc_id not in seen:
                            seen.add(doc_id)
                            results.append({
                                "content": doc,
                                "metadata": metadatas[i] if i < len(metadatas) else {},
                                "distance": distances[i] if i < len(distances) else 0.0
                            })
                            if len(results) >= k * len(queries):
                                break
            except Exception as e:
                print(f"Warning: Vector retrieval failed: {e}, falling back to keyword search")
                # Fallback to keyword search
                results = self._keyword_retrieve(queries, k)
        else:
            # 使用关键词检索
            results = self._keyword_retrieve(queries, k)
        
        if not results:
            return ""
        
        # 格式化输出
        lines = []
        for i, item in enumerate(results[:k * len(queries)], 1):
            content = item.get("content", "")
            lines.append(content.strip())
            lines.append("")
        
        return "\n".join(lines)
    
    def _keyword_retrieve(self, queries: List[str], k: int) -> List[dict[str, Any]]:
        """简单的关键词匹配检索（fallback）"""
        if not self._simple_store:
            return []
        
        results: List[dict[str, Any]] = []
        seen = set()
        
        for query in queries:
            query_lower = query.lower()
            for item in self._simple_store:
                content = item.get("content", "").lower()
                metadata_str = json.dumps(item.get("metadata", {}), ensure_ascii=False).lower()
                
                # 简单的关键词匹配
                if query_lower in content or any(word in content for word in query_lower.split() if len(word) > 3):
                    item_id = id(item)
                    if item_id not in seen:
                        seen.add(item_id)
                        results.append(item)
                        if len(results) >= k * len(queries):
                            break
        
        return results
    
    def generate_queries(
        self,
        context: dict[str, Any],
        llm_generator: Optional[Any] = None,
    ) -> List[str]:
        """
        根据上下文生成检索查询。
        
        Args:
            context: 上下文信息（场景、性能指标等）
            llm_generator: LLM生成器（可选，用于生成查询）
            
        Returns:
            查询字符串列表
        """
        # 简单的基于规则的查询生成
        queries = []
        
        scenario = context.get("scenario", "")
        if scenario:
            queries.append(f"voltage control reward function for {scenario}")
        
        problem = context.get("problem_description", "")
        if problem:
            queries.append(f"reward function optimization {problem}")
        
        # 如果有LLM，可以生成更智能的查询
        if llm_generator:
            try:
                prompt = f"""Generate 2-3 search queries for finding relevant reward function optimization experiences.

Context:
- Scenario: {scenario}
- Problem: {problem}
- Current metrics: {context.get('performance_metrics', {})}

Generate queries that would help find similar past experiences.
Return JSON: {{"queries": ["query1", "query2", ...]}}
"""
                # TODO: 调用LLM生成查询
            except Exception:
                pass
        
        return queries[:3]  # 最多3个查询

