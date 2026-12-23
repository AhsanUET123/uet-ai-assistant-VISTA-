from pathlib import Path

from app.ingestion.pdf_parser import extract_pdf_text
from app.ingestion.cleaner import clean_text
from app.ingestion.chunker import chunk_text


PDF_PATH = Path("uploaded_docs/SYN131_MeetingMinutes.pdf")


def main():
    print("=" * 60)
    print("CHUNKING TEST")
    print("=" * 60)

    pages = extract_pdf_text(str(PDF_PATH))

    print()
    print(f"PDF: {PDF_PATH.name}")
    print(f"Pages: {len(pages)}")

    total_chunks = 0

    for page in pages:
        cleaned = clean_text(page["text"])

        if not cleaned.strip():
            continue

        chunks = chunk_text(
            cleaned,
            chunk_size=400,
            overlap=5,
        )

        print()
        print(f"Page {page['page_number']}")
        print(f"Chunks: {len(chunks)}")

        for index, chunk in enumerate(chunks, start=1):
            word_count = len(chunk.split())

            print()
            print(f"Chunk {index}")
            print(f"Words: {word_count}")
            print(chunk[:1000])
            print("-" * 60)

        total_chunks += len(chunks)

    print()
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Total chunks: {total_chunks}")


if __name__ == "__main__":
    main()