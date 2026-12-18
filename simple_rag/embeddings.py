"""Simple manual vector embeddings using NumPy (no LLMs or external vector DBs)."""

import re
import numpy as np


def tokenize(text: str) -> list[str]:
    """Convert text into lowercase alphanumeric word tokens."""
    return re.findall(r"[a-z0-9]+", text.lower())


def build_vocab(chunks: list[str]) -> list[str]:
    """Build a sorted vocabulary list of unique tokens across all chunks."""
    vocab_set: set[str] = set()
    for chunk in chunks:
        vocab_set.update(tokenize(chunk))
    return sorted(vocab_set)


def embed_text(text: str, vocab: list[str]) -> np.ndarray:
    """Create a simple word-count embedding vector for a text string."""
    vector = np.zeros(len(vocab), dtype=np.float64)
    word_to_index = {word: idx for idx, word in enumerate(vocab)}

    for token in tokenize(text):
        idx = word_to_index.get(token)
        if idx is not None:
            vector[idx] += 1.0

    return vector


def embed_chunks(
    chunks: list[str], vocab: list[str] | None = None
) -> tuple[np.ndarray, list[str]]:
    """Convert a list of chunks into a 2D NumPy matrix of sample embeddings."""
    if vocab is None:
        vocab = build_vocab(chunks)

    if not chunks:
        return np.zeros((0, len(vocab)), dtype=np.float64), vocab

    vectors = [embed_text(chunk, vocab) for chunk in chunks]
    return np.vstack(vectors), vocab


if __name__ == "__main__":
    from chunks import create_chunks
    from documents import DOCUMENTS

    chunks = create_chunks(DOCUMENTS)
    embeddings, vocab = embed_chunks(chunks)
    print(f"Vocabulary size: {len(vocab)}")
    print(f"Embeddings shape: {embeddings.shape}")
    print(f"First chunk vector (non-zero count): {int(np.count_nonzero(embeddings[0]))}")
