"""
Embedding generation for job descriptions and resume content.

Uses sentence-transformers to generate dense vector embeddings.
The model runs locally — no API keys needed.
"""

import json
from typing import List, Optional

import numpy as np

from utils.logger import get_logger

logger = get_logger(__name__)

# Model name — this downloads once and caches locally (~90MB)
# all-MiniLM-L6-v2 is fast, lightweight, and good for semantic similarity
DEFAULT_MODEL = "all-MiniLM-L6-v2"


class EmbeddingEngine:
    """
    Generates text embeddings using sentence-transformers.

    The model is loaded lazily on first use to avoid slow imports
    at startup when embeddings aren't needed yet.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self._model = None

    def _load_model(self):
        """Load the sentence-transformers model (lazy initialization)."""
        if self._model is None:
            logger.info("Loading embedding model: %s", self.model_name)
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
            logger.info("Embedding model loaded successfully")
        return self._model

    def embed_text(self, text: str) -> np.ndarray:
        """
        Generate an embedding vector for a single text.

        Args:
            text: Input text to embed.

        Returns:
            numpy array of shape (384,) for all-MiniLM-L6-v2.
        """
        model = self._load_model()
        embedding = model.encode(text, show_progress_bar=False)
        return np.array(embedding, dtype=np.float32)

    def embed_texts(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Generate embeddings for multiple texts in batches.

        Args:
            texts: List of input texts.
            batch_size: Batch size for encoding.

        Returns:
            numpy array of shape (len(texts), 384).
        """
        model = self._load_model()
        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
        )
        return np.array(embeddings, dtype=np.float32)

    @staticmethod
    def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        """
        Compute cosine similarity between two vectors.

        Returns:
            Float between -1 and 1 (1 = identical, 0 = unrelated).
        """
        dot = np.dot(vec_a, vec_b)
        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(dot / (norm_a * norm_b))

    @staticmethod
    def serialize_embedding(embedding: np.ndarray) -> str:
        """Convert embedding to JSON string for database storage."""
        return json.dumps(embedding.tolist())

    @staticmethod
    def deserialize_embedding(embedding_str: str) -> np.ndarray:
        """Convert JSON string back to numpy array."""
        return np.array(json.loads(embedding_str), dtype=np.float32)
