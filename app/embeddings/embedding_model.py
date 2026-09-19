from sentence_transformers import SentenceTransformer


MODEL_NAME = "all-MiniLM-L6-v2"


class EmbeddingModel:
    def __init__(self):
        self.model = SentenceTransformer(MODEL_NAME)

    def embed_text(self, text: str) -> list[float]:
        """
        Convert one piece of text into an embedding vector.
        """

        if not text.strip():
            raise ValueError("Cannot create an embedding for empty text.")

        embedding = self.model.encode(text)

        return embedding.tolist()

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """
        Convert multiple pieces of text into embedding vectors.
        """

        if not texts:
            return []

        embeddings = self.model.encode(texts)

        return embeddings.tolist()