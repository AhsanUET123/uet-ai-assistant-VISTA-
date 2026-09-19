from app.ingestion.pdf_parser import extract_pdf_text
from app.ingestion.cleaner import clean_text
from app.ingestion.chunker import chunk_text


PDF_PATH = "uploaded_docs/recommendation_letter_ahsan.pdf"


def main():
    pages = extract_pdf_text(PDF_PATH)

    all_chunks = []

    for page in pages:
        cleaned_text = clean_text(page["text"])

        chunks = chunk_text(cleaned_text)

        for chunk in chunks:
            all_chunks.append(
                {
                    "text": chunk,
                    "source": page["source"],
                    "page_number": page["page_number"],
                }
            )

    print(f"Total chunks: {len(all_chunks)}")
    print("=" * 80)

    for index, chunk in enumerate(all_chunks, start=1):
        print(f"\nCHUNK {index}")
        print("-" * 80)
        print(f"Source: {chunk['source']}")
        print(f"Page: {chunk['page_number']}")
        print()
        print(chunk["text"])


if __name__ == "__main__":
    main()