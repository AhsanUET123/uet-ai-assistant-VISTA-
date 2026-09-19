from uuid import uuid4

from qdrant_client.models import PointStruct

from app.crawler.web_crawler import WebCrawler

from app.ingestion.cleaner import clean_text
from app.ingestion.chunker import chunk_text

from app.embeddings.embedding_model import EmbeddingModel

from app.database.qdrant_db import (
    QdrantDatabase,
    COLLECTION_NAME,
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

START_URL = "https://www.uetpeshawar.edu.pk/"

MAX_PAGES = 10


# --------------------------------------------------
# Website indexing
# --------------------------------------------------

def index_website():

    print()
    print("=" * 60)
    print("UET WEBSITE INDEXER")
    print("=" * 60)
    print()

    # --------------------------------------------------
    # Crawl website
    # --------------------------------------------------

    crawler = WebCrawler(
        start_url=START_URL,
        max_pages=MAX_PAGES,
    )

    pages = crawler.crawl()

    print()
    print(
        f"Crawled {len(pages)} page(s)"
    )

    if not pages:

        print(
            "No pages were collected."
        )

        return

    # --------------------------------------------------
    # Clean and chunk pages
    # --------------------------------------------------

    chunks = []

    for page in pages:

        cleaned_text = clean_text(
            page["text"]
        )

        page_chunks = chunk_text(
            cleaned_text,
            chunk_size=100,
            overlap=2,
        )

        for chunk in page_chunks:

            chunks.append(
                {
                    "text": chunk,

                    # Keep the real webpage URL
                    "source": page["url"],

                    # Websites don't have PDF pages
                    "page_number": None,

                    "title": page["title"],

                    "source_type": "website",
                }
            )

    print(
        f"Created {len(chunks)} website chunk(s)"
    )

    if not chunks:

        print(
            "No chunks were created."
        )

        return

    # --------------------------------------------------
    # Generate embeddings
    # --------------------------------------------------

    print()
    print(
        "Generating embeddings..."
    )

    embedding_model = EmbeddingModel()

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = embedding_model.embed_texts(
        texts
    )

    print(
        f"Generated {len(embeddings)} embedding(s)"
    )

    # --------------------------------------------------
    # Connect to Qdrant
    # --------------------------------------------------

    db = QdrantDatabase()

    db.create_collection()

    client = db.get_client()

    # --------------------------------------------------
    # Create Qdrant points
    # --------------------------------------------------

    points = []

    for chunk, embedding in zip(
        chunks,
        embeddings,
    ):

        point = PointStruct(
            id=str(uuid4()),

            vector=embedding,

            payload={
                "text": chunk["text"],
                "source": chunk["source"],
                "page_number": chunk["page_number"],
                "title": chunk["title"],
                "source_type": chunk["source_type"],
            },
        )

        points.append(point)

    # --------------------------------------------------
    # Store in Qdrant
    # --------------------------------------------------

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
    )

    # --------------------------------------------------
    # Finished
    # --------------------------------------------------

    print()
    print("=" * 60)
    print("WEBSITE INDEXING COMPLETE")
    print("=" * 60)

    print(
        f"Website: {START_URL}"
    )

    print(
        f"Pages: {len(pages)}"
    )

    print(
        f"Chunks: {len(chunks)}"
    )

    print(
        f"Collection: {COLLECTION_NAME}"
    )

    print()
    print(
        "Website content is now stored in Qdrant."
    )


if __name__ == "__main__":

    index_website()