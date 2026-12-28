"""Streamlit web UI connected to the upgraded Hybrid RAG engine."""

from __future__ import annotations

import os
from typing import Any

import streamlit as st

from rag_pipeline import (
    detect_default_provider,
    get_default_gemini_model,
    get_default_hf_model,
    load_environment,
    load_vectorstore,
    stream_answer,
)

load_environment()


@st.cache_resource
def get_vectorstore():
    """Load and cache the Hybrid RAG engine across Streamlit reruns."""
    return load_vectorstore()


def render_sources(sources: list[dict[str, Any]]) -> None:
    """Display retrieved encyclopedia excerpts inside a collapsible expander."""
    if not sources:
        return
    with st.expander(f"Evidence & Sources ({len(sources)} passages)"):
        for idx, src in enumerate(sources, start=1):
            score_txt = (
                f" · {round(src['score'] * 100)}% match"
                if isinstance(src.get("score"), float)
                else ""
            )
            method_txt = f" ({src.get('retrieval_method', 'hybrid')})"
            st.markdown(f"**{idx}. {src['source']} — Page {src['page']}{score_txt}{method_txt}**")
            st.caption(src["excerpt"])


def main() -> None:
    load_environment()
    st.set_page_config(
        page_title="MediBot — Clinical Reference Assistant",
        page_icon="🩺",
        layout="centered",
    )
    st.title("🩺 MediBot — Clinical Reference Assistant")
    st.info(
        "Answers are grounded in *The Gale Encyclopedia of Medicine (2nd Ed.)* for "
        "informational purposes only and do not constitute professional medical advice."
    )

    default_provider = detect_default_provider()
    provider_options = ["Google Gemini (Recommended)", "HuggingFace"]
    default_index = 0 if default_provider == "gemini" else 1

    with st.sidebar:
        st.header("Settings")
        provider_label = st.selectbox("LLM Provider", provider_options, index=default_index)
        provider = "gemini" if provider_label.startswith("Google Gemini") else "huggingface"

        if provider == "gemini":
            model_name = st.text_input("Model", value=get_default_gemini_model())
            env_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
            api_key = st.text_input("Gemini API Key", value=env_key, type="password")
        else:
            model_name = st.text_input("Model", value=get_default_hf_model())
            env_key = os.environ.get("HF_TOKEN") or ""
            api_key = st.text_input("HuggingFace Token", value=env_key, type="password")

        st.caption("Keys in `.env` are loaded automatically.")
        retrieval_mode = st.selectbox(
            "Retrieval Strategy",
            options=["hybrid", "semantic", "keyword"],
            index=0,
            format_func=lambda m: {
                "hybrid": "Hybrid (FAISS + TF-IDF)",
                "semantic": "Semantic (FAISS)",
                "keyword": "Keyword (TF-IDF)",
            }[m],
        )
        top_k = st.slider("Retrieved context chunks (k)", min_value=1, max_value=8, value=5)

        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                render_sources(message.get("sources", []))

    prompt = st.chat_input("Ask a medical question...")
    if not prompt:
        return

    if not api_key.strip():
        key_name = "GEMINI_API_KEY" if provider == "gemini" else "HF_TOKEN"
        st.warning(f"Please provide a `{key_name}` in the sidebar or `.env` file to continue.")
        st.stop()

    try:
        engine = get_vectorstore()
    except Exception as exc:
        st.error(f"Failed to load vector store: {exc}")
        st.stop()

    prior_messages = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": prompt, "sources": []})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            token_stream, sources = stream_answer(
                vectorstore=engine,
                question=prompt,
                provider=provider,
                api_key=api_key.strip(),
                model=model_name.strip() or None,
                chat_history=prior_messages,
                k=top_k,
                mode=retrieval_mode,
            )
            full_response = st.write_stream(token_stream)
            if not isinstance(full_response, str):
                full_response = str(full_response)
            if not full_response.strip():
                st.warning("No response text was returned by the model.")
                return
            render_sources(sources)
            st.session_state.messages.append(
                {"role": "assistant", "content": full_response, "sources": sources}
            )
        except Exception as exc:
            st.error(f"Error generating response: {exc}")


if __name__ == "__main__":
    main()
