"""End-to-end RAG generation: retrieve chunks with NumPy and refine with Gemini."""

import sys

from chunks import create_chunks
from documents import DOCUMENTS
from embeddings import embed_chunks
from llm import DEFAULT_MODEL, generate_answer
from retrieve import DEFAULT_QUERIES, retrieve


def build_prompt(query: str, retrieved_chunks: list[tuple[str, float]]) -> str:
    """Format retrieved chunks and the user query into a grounded RAG prompt."""
    context_lines = [
        f"[{idx}] (score={score:.4f}) {chunk}"
        for idx, (chunk, score) in enumerate(retrieved_chunks, start=1)
    ]
    context_text = "\n".join(context_lines) if context_lines else "No context found."

    return (
        "You are a helpful assistant. Answer the question clearly and concisely "
        "using the retrieved context below. If the context does not contain the "
        "answer, say so.\n\n"
        f"Context:\n{context_text}\n\n"
        f"Question: {query}\n\n"
        "Answer:"
    )


def answer_query(
    query: str,
    top_k: int = 3,
    model: str = DEFAULT_MODEL,
) -> tuple[str, list[tuple[str, float]]]:
    """Run retrieval and refine the final answer using the Gemini API."""
    chunks = create_chunks(DOCUMENTS)
    chunk_embeddings, vocab = embed_chunks(chunks)
    results = retrieve(query, chunks, chunk_embeddings, vocab, top_k=top_k)

    prompt = build_prompt(query, results)
    answer = generate_answer(prompt, model=model)
    return answer, results


def main() -> None:
    queries = (
        [" ".join(sys.argv[1:])]
        if len(sys.argv) > 1
        else DEFAULT_QUERIES
    )

    chunks = create_chunks(DOCUMENTS)
    chunk_embeddings, vocab = embed_chunks(chunks)

    for query in queries:
        print(f"\nQuery: {query}")
        results = retrieve(query, chunks, chunk_embeddings, vocab, top_k=3)

        print("Retrieved chunks:")
        for rank, (chunk, score) in enumerate(results, start=1):
            print(f"  {rank}. [score={score:.4f}] {chunk}")

        prompt = build_prompt(query, results)
        try:
            answer = generate_answer(prompt)
            print(f"\nRefined Answer:\n{answer}")
        except RuntimeError as err:
            print(f"\nSetup needed:\n{err}")
            break


if __name__ == "__main__":
    main()
