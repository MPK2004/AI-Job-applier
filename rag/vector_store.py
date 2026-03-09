"""
Qdrant Cloud vector store for job and resume embeddings.

Connects to Qdrant Cloud for fast similarity search.
No local Docker container needed.
"""

import uuid
from typing import Dict, List, Optional, Tuple

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PointStruct,
    VectorParams,
    Filter,
    FieldCondition,
    MatchValue,
)

from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)


class VectorStore:
    """
    Qdrant Cloud vector store for similarity search.

    Connects to a remote Qdrant Cloud cluster using URL + API key.
    Stores vectors alongside metadata (job_id, title, company, etc.).
    """

    def __init__(
        self,
        collection_name: Optional[str] = None,
        dimension: int = 384,
    ):
        """
        Args:
            collection_name: Qdrant collection name (defaults to settings).
            dimension: Embedding vector dimension (384 for all-MiniLM-L6-v2).
        """
        self.collection_name = collection_name or settings.qdrant_collection
        self.dimension = dimension
        self._client = None

    def _get_client(self) -> QdrantClient:
        """Lazy-initialize the Qdrant Cloud client and ensure collection exists."""
        if self._client is None:
            if not settings.qdrant_url or not settings.qdrant_api_key:
                raise RuntimeError(
                    "QDRANT_URL and QDRANT_API_KEY must be set in .env"
                )

            self._client = QdrantClient(
                url=settings.qdrant_url,
                api_key=settings.qdrant_api_key,
            )
            logger.info("Connected to Qdrant Cloud at %s", settings.qdrant_url)

            # Create collection if it doesn't exist
            collections = self._client.get_collections().collections
            existing_names = [c.name for c in collections]

            if self.collection_name not in existing_names:
                self._client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=self.dimension,
                        distance=Distance.COSINE,
                    ),
                )
                logger.info(
                    "Created Qdrant collection '%s' (dimension=%d)",
                    self.collection_name,
                    self.dimension,
                )
            else:
                info = self._client.get_collection(self.collection_name)
                logger.info(
                    "Using existing Qdrant collection '%s' (%d points)",
                    self.collection_name,
                    info.points_count,
                )

        return self._client

    def add(self, embeddings: np.ndarray, metadata_list: List[Dict]):
        """
        Add vectors with associated metadata to the store.

        Args:
            embeddings: numpy array of shape (n, dimension).
            metadata_list: List of dicts, one per vector.
        """
        if len(embeddings.shape) == 1:
            embeddings = embeddings.reshape(1, -1)

        assert embeddings.shape[0] == len(metadata_list), (
            f"Embeddings ({embeddings.shape[0]}) and metadata ({len(metadata_list)}) count mismatch"
        )

        client = self._get_client()
        points = []
        for emb, meta in zip(embeddings, metadata_list):
            point_id = str(uuid.uuid4())
            points.append(
                PointStruct(
                    id=point_id,
                    vector=emb.tolist(),
                    payload=meta,
                )
            )

        client.upsert(
            collection_name=self.collection_name,
            points=points,
        )
        logger.info("Added %d vectors to '%s'", len(points), self.collection_name)

    def search(
        self, query_embedding: np.ndarray, top_k: int = 10
    ) -> List[Tuple[Dict, float]]:
        """
        Find the most similar vectors to the query.

        Args:
            query_embedding: Query vector of shape (dimension,).
            top_k: Number of results to return.

        Returns:
            List of (metadata_dict, similarity_score) tuples, sorted by score descending.
        """
        client = self._get_client()

        results = client.search(
            collection_name=self.collection_name,
            query_vector=query_embedding.tolist(),
            limit=top_k,
        )

        return [(hit.payload, hit.score) for hit in results]

    def search_by_field(
        self,
        query_embedding: np.ndarray,
        field: str,
        value: str,
        top_k: int = 10,
    ) -> List[Tuple[Dict, float]]:
        """
        Search with a metadata field filter.

        Example: search_by_field(emb, "source", "greenhouse", top_k=5)
        """
        client = self._get_client()

        results = client.search(
            collection_name=self.collection_name,
            query_vector=query_embedding.tolist(),
            query_filter=Filter(
                must=[
                    FieldCondition(key=field, match=MatchValue(value=value))
                ]
            ),
            limit=top_k,
        )

        return [(hit.payload, hit.score) for hit in results]

    def clear(self):
        """Delete and recreate the collection."""
        client = self._get_client()

        client.delete_collection(collection_name=self.collection_name)
        client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(
                size=self.dimension,
                distance=Distance.COSINE,
            ),
        )
        logger.info("Collection '%s' cleared", self.collection_name)

    @property
    def size(self) -> int:
        """Number of vectors in the collection."""
        client = self._get_client()
        info = client.get_collection(self.collection_name)
        return info.points_count
