"""
Base class for memory backends.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Any


class MemoryBackend(ABC):
    """Abstract base class for memory backends."""
    
    @abstractmethod
    def add(self, items: List[Dict[str, Any]]) -> None:
        """
        Add items to the memory backend.
        
        Args:
            items: List of dicts with keys: 'embedding', 'metadata', 'document'
        """
        pass
    
    @abstractmethod
    def query(self, query_embedding: List[float], k: int) -> Dict[str, List]:
        """
        Query the memory backend.
        
        Args:
            query_embedding: Query embedding vector
            k: Number of results to return
            
        Returns:
            Dict with keys: 'ids', 'metadatas', 'documents', 'distances'
        """
        pass
    
    @abstractmethod
    def reset(self) -> None:
        """Reset/clear the memory backend."""
        pass

