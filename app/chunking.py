def chunk_text(
    pages: list[dict], chunk_size: int = 500, overlap: int = 100
) -> list[dict]:

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")

    if overlap < 0:
        raise ValueError("overlap cannot be negative")

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks = []
    chunk_id = 0

    # Process each page separately
    for page_data in pages:

        page_number = page_data["page"]
        text = page_data["text"].strip()

        if not text:
            continue

        start = 0
        text_length = len(text)

        while start < text_length:

            end = min(start + chunk_size, text_length)

            chunk = text[start:end].strip()

            if chunk:
                chunks.append(
                    {"chunk_id": chunk_id, "page": page_number, "text": chunk}
                )

                chunk_id += 1

            # Stop when we reach the end
            if end == text_length:
                break

            # Move forward while keeping overlap
            start = end - overlap

    return chunks
