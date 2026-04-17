"""
Vector store backends for global memory.
"""

try:
    from .chroma_backend import ChromaMemoryBackend
    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False
    ChromaMemoryBackend = None

from .base import MemoryBackend

__all__ = ["ChromaMemoryBackend", "MemoryBackend", "CHROMADB_AVAILABLE"]

