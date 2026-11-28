from pathlib import Path
import pymupdf  # PyMuPDF


def extract_text_from_pdf(pdf_path: str) -> list[dict]:
    """
    Extract text from a PDF page by page.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        List of dictionaries containing page number and text.
    """

    pdf_path = Path(pdf_path)

    # Validate the file
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    pages = []

    # Open PDF
    document = pymupdf.open(pdf_path)

    try:
        for page_index, page in enumerate(document):

            # Extract text from the current page
            text = page.get_text("text")

            # Clean unnecessary whitespace
            text = text.strip()

            # Ignore empty pages
            if not text:
                continue

            pages.append({"page": page_index + 1, "text": text})

    finally:
        document.close()

    return pages
