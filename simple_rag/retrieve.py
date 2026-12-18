"""Cosine similarity and chunk retrieval using NumPy."""

import sys
import numpy as np

from chunks import create_chunks
from documents import DOCUMENTS
from embeddings import embed_chunks, embed_text


DEFAULT_QUERIES = [
    "How does cosine similarity measure vectors?",
    "What is NumPy used for?",
    "How does RAG improve answers?",
    "who is good boy?",
]


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D NumPy vectors."""
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


def retrieve(
    query: str,
    chunks: list[str],
    chunk_embeddings: np.ndarray,
    vocab: list[str],
    top_k: int = 1,
) -> list[tuple[str, float]]:
    """Retrieve the top_k most similar chunks for a query using cosine similarity."""
    if top_k <= 0 or not chunks:
        return []

    query_vec = embed_text(query, vocab)
    scored_chunks: list[tuple[str, float]] = []

    for chunk, chunk_vec in zip(chunks, chunk_embeddings):
        score = cosine_similarity(query_vec, chunk_vec)
        scored_chunks.append((chunk, score))

    scored_chunks.sort(key=lambda item: item[1], reverse=True)
    return scored_chunks[:top_k]


def main() -> None:
    chunks = create_chunks(DOCUMENTS)
    chunk_embeddings, vocab = embed_chunks(chunks)

    queries = (
        [" ".join(sys.argv[1:])]
        if len(sys.argv) > 1
        else DEFAULT_QUERIES
    )

    for query in queries:
        print(f"\nQuery: {query}")
        results = retrieve(query, chunks, chunk_embeddings, vocab, top_k=2)
        for rank, (chunk, score) in enumerate(results, start=1):
            print(f"  {rank}. [score={score:.4f}] {chunk}")


if __name__ == "__main__":
    main()
