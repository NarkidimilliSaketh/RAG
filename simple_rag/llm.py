"""Simple Google Gemini API wrapper using the official google-genai SDK."""

import os
from google import genai

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


def get_client(api_key: str | None = None) -> genai.Client:
    """Create a Gemini API client using the provided key or GEMINI_API_KEY."""
    resolved_key = api_key or os.getenv("GEMINI_API_KEY")
    if not resolved_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Set it before calling Gemini, e.g.:\n"
            '  CMD:        set GEMINI_API_KEY=your_api_key_here\n'
            '  PowerShell: $env:GEMINI_API_KEY="your_api_key_here"'
        )
    return genai.Client(api_key=resolved_key)


def generate_answer(
    prompt: str,
    model: str = DEFAULT_MODEL,
    api_key: str | None = None,
) -> str:
    """Send a prompt to Google Gemini and return the generated text."""
    client = get_client(api_key=api_key)
    response = client.models.generate_content(
        model=model,
        contents=prompt,
    )
    return (response.text or "").strip()


if __name__ == "__main__":
    sample_prompt = "Say hello and confirm the Gemini API is working in one sentence."
    print(generate_answer(sample_prompt))
