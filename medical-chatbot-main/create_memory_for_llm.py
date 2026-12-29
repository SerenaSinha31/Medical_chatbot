"""Build the FAISS + BM25 vector store from PDF documents (delegates to ingestion/build_index.py)."""

from __future__ import annotations

from pathlib import Path

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_pipeline import DATA_PATH, DB_FAISS_PATH, get_embedding_model, load_environment


def load_pdf_files(data_dir: Path = DATA_PATH) -> list[Document]:
    """Load all PDF files from the given directory."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: '{data_dir}'")

    pdf_files = list(data_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in '{data_dir}'")

    loader = DirectoryLoader(str(data_dir), glob="*.pdf", loader_cls=PyPDFLoader)
    return loader.load()


def create_chunks(
    documents: list[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[Document]:
    """Split loaded documents into overlapping text chunks."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return text_splitter.split_documents(documents)


def build_vectorstore(
    data_dir: Path = DATA_PATH,
    db_path: Path = DB_FAISS_PATH,
) -> FAISS:
    """Load PDFs, chunk text, embed, and save the FAISS index locally."""
    documents = load_pdf_files(data_dir)
    print(f"Loaded {len(documents)} PDF pages from '{data_dir}'.")

    text_chunks = create_chunks(documents)
    print(f"Created {len(text_chunks)} text chunks.")

    embedding_model = get_embedding_model()
    db = FAISS.from_documents(text_chunks, embedding_model)

    db_path.mkdir(parents=True, exist_ok=True)
    db.save_local(str(db_path))
    print(f"Saved FAISS vector store to '{db_path}'.")
    return db


def main() -> None:
    load_environment()
    print("Note: For multi-source Docling + BM25 + index_manifest.json builds, use ingestion/build_index.py.")
    build_vectorstore()


if __name__ == "__main__":
    main()
