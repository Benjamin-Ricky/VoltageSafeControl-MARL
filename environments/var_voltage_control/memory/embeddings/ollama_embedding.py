"""
Ollama Embedding Model Wrapper
"""

from typing import List, Sequence
import requests


class OllamaEmbeddingModel:
    """Embedding model that uses Ollama local embeddings."""
    
    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "nomic-embed-text",
        request_timeout: float = 60.0
    ):
        """
        Initialize Ollama embedding model.
        
        Args:
            base_url: Ollama API base URL
            model: Model name (default: nomic-embed-text)
            request_timeout: Request timeout in seconds
        """
        self.base_url = base_url.rstrip('/')
        self.model = model
        self.request_timeout = request_timeout
    
    def encode(self, text: str) -> List[float]:
        """Encode a single string into an embedding vector."""
        url = f"{self.base_url}/api/embeddings"
        payload = {
            "model": self.model,
            "prompt": text
        }
        
        response = requests.post(url, json=payload, timeout=self.request_timeout)
        response.raise_for_status()
        result = response.json()
        
        if "embedding" in result:
            return list(result["embedding"])
        else:
            raise ValueError(f"Ollama embedding API returned unexpected format: {result}")
    
    def encode_batch(self, texts: Sequence[str]) -> List[List[float]]:
        """Encode a batch of strings into embedding vectors."""
        embeddings = []
        for text in texts:
            embeddings.append(self.encode(text))
        return embeddings

