from app.ingestion.pdf_parser import extract_pdf_text
from app.ingestion.cleaner import clean_text


PDF_PATH = "uploaded_docs/recommendation_letter_ahsan.pdf"


def main():
    pages = extract_pdf_text(PDF_PATH)

    for page in pages:
        original_text = page["text"]
        cleaned_text = clean_text(original_text)

        print(f"\nPAGE {page['page_number']}")
        print("=" * 80)

        print("CLEANED TEXT")
        print("-" * 80)
        print(cleaned_text)


if __name__ == "__main__":
    main()