"""Interactive CLI for querying the Medical Chatbot Hybrid RAG pipeline."""

from __future__ import annotations

import os
import sys

from rag_pipeline import (
    answer_question,
    detect_default_provider,
    get_default_gemini_model,
    get_default_hf_model,
    load_environment,
    load_vectorstore,
)


def main() -> None:
    load_environment()
    provider = detect_default_provider()
    model = get_default_gemini_model() if provider == "gemini" else get_default_hf_model()

    if provider == "gemini" and not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        print(
            "Error: GEMINI_API_KEY is not set. Copy .env.example to .env and add your key "
            "(or set HF_TOKEN to use HuggingFace).",
            file=sys.stderr,
        )
        sys.exit(1)
    if provider == "huggingface" and not os.environ.get("HF_TOKEN"):
        print(
            "Error: HF_TOKEN is not set. Copy .env.example to .env and add your token.",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"Loading Hybrid RAG engine (provider={provider}, model={model})...")
    engine = load_vectorstore()
    print(f"Ready ({engine.total_chunks} chunks indexed)! Type your medical question, or 'exit' to quit.\n")

    chat_history: list[dict[str, str]] = []
    while True:
        try:
            user_query = input("Ask MediBot: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_query:
            continue
        if user_query.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break

        try:
            result, sources = answer_question(
                vectorstore=engine,
                question=user_query,
                provider=provider,
                model=model,
                chat_history=chat_history,
                k=5,
                mode="hybrid",
            )
        except Exception as exc:
            print(f"\nError: {exc}\n", file=sys.stderr)
            continue

        print(f"\nMediBot:\n{result}\n")
        if sources:
            print("Sources:")
            for src in sources:
                score_pct = f" · {round(src['score'] * 100)}% match" if isinstance(src.get("score"), float) else ""
                print(f"  - {src['source']} (page {src['page']}{score_pct})")
            print()

        chat_history.append({"role": "user", "content": user_query})
        chat_history.append({"role": "assistant", "content": result})


if __name__ == "__main__":
    main()
