"""
OpenAI Embedding Model Wrapper
"""

from typing import List, Sequence
from openai import OpenAI


class OpenAIEmbeddingModel:
    """Embedding model that uses OpenAI Embeddings API."""
    
    def __init__(
        self, 
        api_base: str, 
        api_key: str, 
        model: str = "text-embedding-3-small",
        request_timeout: float = 60.0
    ):
        """
        Initialize OpenAI embedding model.
        
        Args:
            api_base: API base URL
            api_key: API key
            model: Model name (default: text-embedding-3-small)
            request_timeout: Request timeout in seconds
        """
        self.client = OpenAI(base_url=api_base, api_key=api_key, timeout=request_timeout)
        self.model = model
    
    def encode(self, text: str) -> List[float]:
        """Encode a single string into an embedding vector."""
        resp = self.client.embeddings.create(model=self.model, input=text)
        return list(resp.data[0].embedding)
    
    def encode_batch(self, texts: Sequence[str]) -> List[List[float]]:
        """Encode a batch of strings into embedding vectors."""
        resp = self.client.embeddings.create(model=self.model, input=list(texts))
        return [list(d.embedding) for d in resp.data]

