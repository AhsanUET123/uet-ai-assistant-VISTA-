from app.ingestion.pdf_parser import extract_pdf_text


PDF_PATH = "uploaded_docs/recommendation_letter_ahsan.pdf"


def main():
    pages = extract_pdf_text(PDF_PATH)

    print(f"Number of pages extracted: {len(pages)}")
    print("=" * 80)

    for page in pages:
        print(f"\nPAGE {page['page_number']}")
        print("-" * 80)

        text = page["text"]

        if text:
            print(text)
        else:
            print("[NO TEXT FOUND]")


if __name__ == "__main__":
    main()