from pathlib import Path
import pymupdf


def extract_pdf_text(pdf_path: str) -> list[dict]:
    """
    Extract text from a PDF page by page.

    Returns:
        A list of dictionaries containing:
        - page_number
        - text
        - source
    """

    pdf_file = Path(pdf_path)

    if not pdf_file.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_file}")

    if pdf_file.suffix.lower() != ".pdf":
        raise ValueError("The provided file is not a PDF.")

    document = pymupdf.open(pdf_file)

    pages = []

    try:
        for page_number, page in enumerate(document, start=1):
            text = page.get_text("text").strip()

            pages.append(
                {
                    "page_number": page_number,
                    "text": text,
                    "source": pdf_file.name,
                }
            )
    finally:
        document.close()

    return pages