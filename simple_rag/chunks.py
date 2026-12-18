"""Simple word-based text chunking utilities."""

DEFAULT_CHUNK_SIZE = 10
DEFAULT_OVERLAP = 3


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[str]:
    """Split a single text string into overlapping word chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and less than chunk_size")

    words = text.split()
    if not words:
        return []

    chunks: list[str] = []
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        chunk_words = words[start : start + chunk_size]
        chunks.append(" ".join(chunk_words))
        if start + chunk_size >= len(words):
            break
    return chunks


def create_chunks(
    documents: list[str],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[str]:
    """Split a list of document strings into a flat list of chunks."""
    all_chunks: list[str] = []
    for doc in documents:
        all_chunks.extend(chunk_text(doc, chunk_size=chunk_size, overlap=overlap))
    return all_chunks


if __name__ == "__main__":
    from documents import DOCUMENTS

    sample_chunks = create_chunks(DOCUMENTS)
    for idx, chunk in enumerate(sample_chunks, start=1):
        print(f"Chunk {idx}: {chunk}")
