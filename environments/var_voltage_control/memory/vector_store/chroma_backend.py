"""
ChromaDB-based memory backend implementation.
"""

import uuid
from typing import Dict, List, Any, Optional

try:
    import chromadb
    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False
    chromadb = None

from .base import MemoryBackend


class ChromaMemoryBackend(MemoryBackend):
    """A memory backend using ChromaDB collections for vector storage."""
    
    def __init__(
        self, 
        collection_name: str = "mapdn_global_memory", 
        persist_path: Optional[str] = None
    ) -> None:
        """
        Initialize ChromaDB memory backend.
        
        Args:
            collection_name: Name of the ChromaDB collection
            persist_path: Path to persist the database (None for in-memory)
        """
        if not CHROMADB_AVAILABLE:
            raise ImportError(
                "ChromaDB is not installed. Install it with: pip install chromadb"
            )
        
        if persist_path:
            try:
                self.client = chromadb.PersistentClient(path=persist_path)
            except Exception as e:
                print(f"Warning: Failed to create persistent client: {e}. Using in-memory client.")
                self.client = chromadb.Client()
        else:
            self.client = chromadb.Client()
        
        self.collection = self.client.get_or_create_collection(name=collection_name)
    
    def add(self, items: List[Dict[str, Any]]) -> None:
        """Add items to ChromaDB collection."""
        if not items:
            return
        
        ids = [str(uuid.uuid4()) for _ in items]
        embeddings = [item["embedding"] for item in items]
        metadatas = [item["metadata"] for item in items]
        documents = [item["document"] for item in items]
        
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
            documents=documents,
        )
    
    def query(self, query_embedding: List[float], k: int) -> Dict[str, List]:
        """Query ChromaDB collection."""
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k
        )
        
        _ids = results["ids"][0] if results.get("ids") else []
        metadatas = results["metadatas"][0] if results.get("metadatas") else []
        documents = results["documents"][0] if results.get("documents") else []
        distances = results["distances"][0] if results.get("distances") else []
        
        return {
            "ids": _ids,
            "metadatas": metadatas,
            "documents": documents,
            "distances": distances,
        }
    
    def reset(self) -> None:
        """Reset/clear the collection."""
        try:
            self.client.delete_collection(name=self.collection.name)
            self.collection = self.client.get_or_create_collection(name=self.collection.name)
        except Exception as e:
            print(f"Warning: Failed to reset collection: {e}")

