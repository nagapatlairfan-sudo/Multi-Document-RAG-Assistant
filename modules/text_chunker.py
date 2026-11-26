def chunk_documents(pages, chunk_size=800, overlap=150):
    """
    Split extracted document text into smaller chunks.

    Each chunk retains its original page number.
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be between zero and chunk size.")

    all_chunks = []

    for page_data in pages:
        text = page_data["text"]
        page_number = page_data.get("page")

        start = 0

        while start < len(text):
            end = min(start + chunk_size, len(text))

            chunk_text = text[start:end].strip()

            if chunk_text:
                all_chunks.append({
                    "text": chunk_text,
                    "page": page_number
                })

            if end == len(text):
                break

            start = end - overlap

    return all_chunks