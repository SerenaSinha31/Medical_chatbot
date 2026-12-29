"""LLM generation service for Google Gemini (Interactions API) and HuggingFace."""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any

from backend.config import get_default_gemini_model, get_default_hf_model

ASSISTANT_SYSTEM_INSTRUCTION = (
    "You are MediBot, a helpful, accurate clinical reference AI assistant.\n"
    "Rules:\n"
    "- Always give complete, direct, well-structured answers to the user's medical questions "
    "(including condition purpose/overview, common medications, mechanisms, symptoms, treatments, "
    "or analysis of any uploaded medical images, prescriptions, lab reports, or PDFs).\n"
    "- Use the provided medical reference passages first and cite supporting sources inline using "
    "the source tag from the Reference Context header (e.g., [S1], [S2]), placed once per claim or bullet "
    "rather than repeating on every phrase.\n"
    "- When the Reference Context does not cover part of the question (such as modern medications "
    "or additional clinical details), seamlessly supplement with accurate general medical knowledge "
    "so the user always receives a helpful, complete answer. Never invent fake [S1] or [p. N] citations.\n"
    "- Use clear headings or bullet points and start directly with the medical answer. "
    "NEVER open with 'Based on the provided reference context', 'According to the provided excerpts', or similar meta-phrases."
)

STRICT_SYSTEM_INSTRUCTION = (
    "You are MediBot, a clinical medical reference assistant grounded strictly in the provided "
    "medical reference passages.\n"
    "Rules:\n"
    "- Answer using ONLY the provided Reference Context.\n"
    "- Cite supporting sources inline using the source tag from the Reference Context header "
    "(e.g., [S1], [S2]), placed once per claim or bullet rather than repeating on every phrase. "
    "Never invent fake page numbers or source tags.\n"
    "- Structure responses clearly using concise headings or bullet points when helpful.\n"
    "- If part of the question (such as a specific medication, dosage, or condition) is not "
    "covered in the Reference Context, state that clearly without guessing or inventing facts.\n"
    "- Start the answer directly with the medical content. NEVER open with 'Based on the provided reference context', "
    "'According to the provided excerpts', or similar meta-phrases."
)

SYSTEM_INSTRUCTION = ASSISTANT_SYSTEM_INSTRUCTION


def get_system_instruction(answer_mode: str = "assistant") -> str:
    """Return the system prompt corresponding to the selected answer mode."""
    if answer_mode == "strict":
        return STRICT_SYSTEM_INSTRUCTION
    return ASSISTANT_SYSTEM_INSTRUCTION


def resolve_api_key(provider: str, api_key: str | None = None) -> str:
    """Resolve and validate the API key for the requested provider."""
    if provider == "gemini":
        key = (api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
        if not key:
            raise ValueError(
                "Missing Gemini API key. Add GEMINI_API_KEY to your .env file or enter it in Settings."
            )
        return key

    if provider == "huggingface":
        key = (api_key or os.environ.get("HF_TOKEN") or "").strip()
        if not key:
            raise ValueError(
                "Missing HuggingFace token. Add HF_TOKEN to your .env file or enter it in Settings."
            )
        return key

    raise ValueError(f"Unsupported provider '{provider}'. Choose 'gemini' or 'huggingface'.")


def _build_gemini_input(prompt: str, attachments: list[dict[str, str]] | None = None) -> str | list[dict[str, Any]]:
    if not attachments:
        return prompt
    blocks: list[dict[str, Any]] = []
    for att in attachments:
        mime_type = att["mime_type"]
        block_type = "document" if mime_type == "application/pdf" else "image"
        blocks.append(
            {
                "type": block_type,
                "mime_type": mime_type,
                "data": att["data"],
            }
        )
    blocks.append({"type": "text", "text": prompt})
    return blocks


def generate_gemini(
    prompt: str,
    api_key: str,
    model: str | None = None,
    stream: bool = False,
    answer_mode: str = "assistant",
    attachments: list[dict[str, str]] | None = None,
) -> str | Iterator[str]:
    """Call Google Gemini via the google-genai Interactions API."""
    from google import genai

    resolved_model = model or get_default_gemini_model()
    system_instruction = get_system_instruction(answer_mode)
    input_payload = _build_gemini_input(prompt, attachments)

    request_kwargs: dict[str, Any] = {
        "model": resolved_model,
        "system_instruction": system_instruction,
        "input": input_payload,
        "generation_config": {
            "max_output_tokens": 2048,
        },
        "store": False,
        "stream": stream,
    }

    if stream:
        def _token_stream() -> Iterator[str]:
            with genai.Client(api_key=api_key) as client:
                events = client.interactions.create(**request_kwargs)
                try:
                    for event in events:
                        if getattr(event, "event_type", None) == "step.delta":
                            delta = getattr(event, "delta", None)
                            if getattr(delta, "type", None) == "text" and getattr(delta, "text", None):
                                yield delta.text
                finally:
                    close_fn = getattr(events, "close", None)
                    if callable(close_fn):
                        close_fn()

        return _token_stream()

    with genai.Client(api_key=api_key) as client:
        interaction = client.interactions.create(**request_kwargs)
        return getattr(interaction, "output_text", None) or ""


def generate_huggingface(
    prompt: str,
    api_key: str,
    model: str | None = None,
    stream: bool = False,
    answer_mode: str = "assistant",
    attachments: list[dict[str, str]] | None = None,
) -> str | Iterator[str]:
    """Call HuggingFace Inference API using chat_completion."""
    if attachments:
        raise ValueError(
            "Image and PDF attachments require the Google Gemini provider. Switch provider to Gemini in Settings."
        )

    from huggingface_hub import InferenceClient

    resolved_model = model or get_default_hf_model()
    messages = [
        {"role": "system", "content": get_system_instruction(answer_mode)},
        {"role": "user", "content": prompt},
    ]

    if stream:
        def _hf_stream() -> Iterator[str]:
            client = InferenceClient(api_key=api_key)
            chunks = client.chat_completion(
                model=resolved_model,
                messages=messages,
                max_tokens=1024,
                temperature=0.4,
                stream=True,
            )
            for chunk in chunks:
                choices = getattr(chunk, "choices", None) or []
                if choices:
                    delta = getattr(choices[0], "delta", None)
                    content = getattr(delta, "content", None) if delta else None
                    if content:
                        yield content

        return _hf_stream()

    client = InferenceClient(api_key=api_key)
    response = client.chat_completion(
        model=resolved_model,
        messages=messages,
        max_tokens=1024,
        temperature=0.4,
        stream=False,
    )
    choices = getattr(response, "choices", None) or []
    if not choices:
        return ""
    message = getattr(choices[0], "message", None)
    return (getattr(message, "content", None) if message else None) or ""
