
from uuid import uuid4

from qdrant_client.models import PointStruct

from app.ingestion.pdf_parser import extract_pdf_text
from app.ingestion.cleaner import clean_text
from app.ingestion.chunker import chunk_text

from app.embeddings.embedding_model import EmbeddingModel

from app.database.qdrant_db import (
    QdrantDatabase,
    COLLECTION_NAME,
)


PDF_PATH = "uploaded_docs/recommendation_letter_ahsan.pdf"


def index_document():
    # --------------------------------------------------
    # 1. Extract text from PDF
    # --------------------------------------------------
    pages = extract_pdf_text(PDF_PATH)

    print(f"Extracted {len(pages)} page(s)")

    # --------------------------------------------------
    # 2. Clean text
    # --------------------------------------------------
    cleaned_pages = []

    for page in pages:
        cleaned_text = clean_text(page["text"])

        cleaned_pages.append({
            "page_number": page["page_number"],
            "text": cleaned_text,
            "source": page["source"],
        })

    # --------------------------------------------------
    # 3. Create chunks
    # --------------------------------------------------
    chunks = []

    for page in cleaned_pages:
        page_chunks = chunk_text(
            page["text"],
            chunk_size=100,
            overlap=2,
        )

        for chunk in page_chunks:
            chunks.append({
                "text": chunk,
                "page_number": page["page_number"],
                "source": page["source"],
            })

    print(f"Created {len(chunks)} chunk(s)")

    if not chunks:
        print("No chunks found.")
        return

    # --------------------------------------------------
    # 4. Generate embeddings
    # --------------------------------------------------
    embedding_model = EmbeddingModel()

    texts = [chunk["text"] for chunk in chunks]

    embeddings = embedding_model.embed_texts(texts)

    print(f"Generated {len(embeddings)} embedding(s)")

    # --------------------------------------------------
    # 5. Connect to Qdrant
    # --------------------------------------------------
    db = QdrantDatabase()

    db.create_collection()

    client = db.get_client()

    # --------------------------------------------------
    # 6. Prepare Qdrant points
    # --------------------------------------------------
    points = []

    for chunk, embedding in zip(chunks, embeddings):

        point = PointStruct(
            id=str(uuid4()),
            vector=embedding,
            payload={
                "text": chunk["text"],
                "source": chunk["source"],
                "page_number": chunk["page_number"],
            },
        )

        points.append(point)

    # --------------------------------------------------
    # 7. Store points in Qdrant
    # --------------------------------------------------
    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
    )

    print()
    print("Document indexed successfully!")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Points stored: {len(points)}")


if __name__ == "__main__":
    index_document()
