
from app.embeddings.embedding_model import EmbeddingModel

from app.database.qdrant_db import (
    QdrantDatabase,
    COLLECTION_NAME,
)


class DocumentRetriever:

    def __init__(self):
        self.db = QdrantDatabase()
        self.client = self.db.get_client()
        self.embedding_model = EmbeddingModel()

    def search(self, query: str, limit: int = 3) -> list[dict]:
        """
        Search the vector database for the most relevant document chunks.

        Args:
            query: User's question.
            limit: Number of chunks to retrieve.

        Returns:
            A list of dictionaries containing:
            - score
            - text
            - source
            - page_number
        """

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        # Convert the user's question into an embedding.
        query_embedding = self.embedding_model.embed_text(query)

        # Search Qdrant.
        results = self.client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_embedding,
            limit=limit,
            with_payload=True,
        )

        # Convert Qdrant results into simple Python dictionaries.
        retrieved_chunks = []

        for result in results.points:
            retrieved_chunks.append(
    {
        "score": result.score,
        "text": result.payload.get("text", ""),
        "source": result.payload.get("source", ""),
        "page_number": result.payload.get("page_number"),
        "title": result.payload.get("title", ""),
        "source_type": result.payload.get(
            "source_type",
            "document"
        ),
    }
)

        return retrieved_chunks

