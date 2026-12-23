
from pathlib import Path
import pymupdf


def _extract_column(words: list, midpoint: float, left_column: bool) -> str:
    """Reconstruct text lines from one side of a PDF page."""

    selected_words = []

    for word in words:
        x0, y0, x1, y1, text = word[:5]
        center_x = (x0 + x1) / 2

        if left_column and center_x < midpoint:
            selected_words.append((x0, y0, text))
        elif not left_column and center_x >= midpoint:
            selected_words.append((x0, y0, text))

    # Sort words by vertical position first.
    selected_words.sort(key=lambda item: (item[1], item[0]))

    lines = []
    current_line = []
    current_y = None
    tolerance = 2.0

    for x0, y0, text in selected_words:
        if current_y is None or abs(y0 - current_y) <= tolerance:
            current_line.append((x0, text))
            if current_y is None:
                current_y = y0
        else:
            current_line.sort(key=lambda item: item[0])
            lines.append(" ".join(word for _, word in current_line))

            current_line = [(x0, text)]
            current_y = y0

    if current_line:
        current_line.sort(key=lambda item: item[0])
        lines.append(" ".join(word for _, word in current_line))

    return "\n".join(lines)


def extract_pdf_text(pdf_path: str) -> list[dict]:
    """
    Extract PDF text page by page, separating two-column layouts.

    Returns:
        A list containing page_number, text, and source.
    """

    pdf_file = Path(pdf_path)

    if not pdf_file.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_file}")

    if pdf_file.suffix.lower() != ".pdf":
        raise ValueError("The provided file is not a PDF.")

    pages = []

    with pymupdf.open(pdf_file) as document:
        for page_number, page in enumerate(document, start=1):
            words = page.get_text("words")
            midpoint = page.rect.width / 2

            left_text = _extract_column(words, midpoint, True)
            right_text = _extract_column(words, midpoint, False)

            text = "\n\n".join(
                part for part in [left_text, right_text] if part.strip()
            )

            pages.append({
                "page_number": page_number,
                "text": text.strip(),
                "source": pdf_file.name,
            })

    return pages
