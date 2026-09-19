from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams


COLLECTION_NAME = "uet_documents"
VECTOR_SIZE = 384


class QdrantDatabase:
    def __init__(self, path: str = "vector_db"):
        self.client = QdrantClient(path=path)

    def create_collection(self):
        collections = self.client.get_collections().collections

        collection_names = [collection.name for collection in collections]

        if COLLECTION_NAME not in collection_names:
            self.client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(
                    size=VECTOR_SIZE,
                    distance=Distance.COSINE,
                ),
            )

    def get_client(self):
        return self.client