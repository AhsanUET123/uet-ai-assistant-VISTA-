from pathlib import Path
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


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DOCUMENTS_DIR = Path("uploaded_docs")


# --------------------------------------------------
# Find PDFs
# --------------------------------------------------

def find_pdf_files():
    """
    Find all PDF files inside uploaded_docs.
    """

    if not DOCUMENTS_DIR.exists():
        print(f"Directory not found: {DOCUMENTS_DIR}")
        return []

    return sorted(DOCUMENTS_DIR.glob("*.pdf"))


# --------------------------------------------------
# Process one PDF
# --------------------------------------------------

def process_pdf(pdf_path):
    """
    Extract, clean, and chunk one PDF.
    """

    print()
    print("-" * 60)
    print(f"Processing: {pdf_path.name}")
    print("-" * 60)

    # --------------------------------------------------
    # Extract
    # --------------------------------------------------

    pages = extract_pdf_text(str(pdf_path))

    print(f"Extracted pages: {len(pages)}")

    # --------------------------------------------------
    # Clean
    # --------------------------------------------------

    cleaned_pages = []

    for page in pages:

        cleaned_text = clean_text(page["text"])

        cleaned_pages.append(
            {
                "page_number": page["page_number"],
                "text": cleaned_text,
                "source": page["source"],
            }
        )

    # --------------------------------------------------
    # Chunk
    # --------------------------------------------------

    chunks = []

    for page in cleaned_pages:

        if not page["text"].strip():
            continue

        page_chunks = chunk_text(
            page["text"],
            chunk_size=400,
            overlap=5,
        )

        for chunk in page_chunks:

            if not chunk.strip():
                continue

            chunks.append(
                {
                    "text": chunk,
                    "page_number": page["page_number"],
                    "source": page["source"],
                }
            )

    print(f"Created chunks: {len(chunks)}")

    return chunks


# --------------------------------------------------
# Main indexing function
# --------------------------------------------------

def index_documents():

    print()
    print("=" * 60)
    print("UET AI ASSISTANT - MULTI-PDF INDEXER")
    print("=" * 60)

    # --------------------------------------------------
    # 1. Find all PDFs
    # --------------------------------------------------

    pdf_files = find_pdf_files()

    print()
    print(f"Documents directory: {DOCUMENTS_DIR}")
    print(f"PDF files found: {len(pdf_files)}")

    if not pdf_files:

        print()
        print("No PDF files found.")
        print("Place PDF files inside:")
        print("uploaded_docs/")

        return

    print()
    print("Files discovered:")

    for index, pdf in enumerate(pdf_files, start=1):
        print(f"{index:02d}. {pdf.name}")

    # --------------------------------------------------
    # 2. Process all PDFs
    # --------------------------------------------------

    all_chunks = []

    successful_files = []
    failed_files = []

    print()

    for pdf_path in pdf_files:

        try:

            pdf_chunks = process_pdf(pdf_path)

            all_chunks.extend(pdf_chunks)

            successful_files.append(pdf_path.name)

        except Exception as error:

            failed_files.append(
                {
                    "file": pdf_path.name,
                    "error": str(error),
                }
            )

            print()
            print(f"ERROR processing {pdf_path.name}")
            print(f"Reason: {error}")

    # --------------------------------------------------
    # 3. Processing summary
    # --------------------------------------------------

    print()
    print("=" * 60)
    print("PDF PROCESSING SUMMARY")
    print("=" * 60)

    print(f"PDF files discovered: {len(pdf_files)}")
    print(f"Successfully processed: {len(successful_files)}")
    print(f"Failed: {len(failed_files)}")
    print(f"Total chunks created: {len(all_chunks)}")

    if failed_files:

        print()
        print("Failed files:")

        for item in failed_files:
            print(f"- {item['file']}")
            print(f"  Error: {item['error']}")

    # --------------------------------------------------
    # 4. Check chunks
    # --------------------------------------------------

    if not all_chunks:

        print()
        print("No chunks were created.")
        print("Nothing will be added to Qdrant.")

        return

    # --------------------------------------------------
    # 5. Generate embeddings
    # --------------------------------------------------

    print()
    print("=" * 60)
    print("GENERATING EMBEDDINGS")
    print("=" * 60)

    embedding_model = EmbeddingModel()

    texts = [
        chunk["text"]
        for chunk in all_chunks
    ]

    embeddings = embedding_model.embed_texts(texts)

    print(
        f"Generated embeddings: {len(embeddings)}"
    )

    # --------------------------------------------------
    # 6. Connect to Qdrant
    # --------------------------------------------------

    print()
    print("Connecting to Qdrant...")

    db = QdrantDatabase()

    db.create_collection()

    client = db.get_client()

    # --------------------------------------------------
    # 7. Create Qdrant points
    # --------------------------------------------------

    points = []

    for chunk, embedding in zip(
        all_chunks,
        embeddings,
    ):

        point = PointStruct(
            id=str(uuid4()),

            vector=embedding,

            payload={
                "text": chunk["text"],
                "source": chunk["source"],
                "page_number": chunk["page_number"],
                "source_type": "document",
            },
        )

        points.append(point)

    # --------------------------------------------------
    # 8. Store in Qdrant
    # --------------------------------------------------

    print()
    print("Storing document chunks in Qdrant...")

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
    )

    # --------------------------------------------------
    # 9. Final summary
    # --------------------------------------------------

    print()
    print("=" * 60)
    print("MULTI-PDF INDEXING COMPLETE")
    print("=" * 60)

    print(f"Collection: {COLLECTION_NAME}")
    print(f"PDF files discovered: {len(pdf_files)}")
    print(f"Successfully processed: {len(successful_files)}")
    print(f"Failed: {len(failed_files)}")
    print(f"Chunks stored: {len(points)}")

    print()
    print("Source type:")
    print("  document")

    print()
    print("PDF knowledge has been added to Qdrant.")

    if failed_files:
        print()
        print("WARNING:")
        print("Some PDFs could not be processed.")
        print("Review the errors above.")


# --------------------------------------------------
# Entry point
# --------------------------------------------------

if __name__ == "__main__":
    index_documents()