from app.embeddings.embedding_model import EmbeddingModel


def main():
    model = EmbeddingModel()

    text = "University admission requirements"

    embedding = model.embed_text(text)

    print(f"Embedding dimensions: {len(embedding)}")
    print(f"First 10 values: {embedding[:10]}")


if __name__ == "__main__":
    main()