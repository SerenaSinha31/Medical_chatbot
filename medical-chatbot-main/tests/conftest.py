"""Pytest configuration ensuring faiss loads before torch/plugins on Windows."""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import faiss  # noqa: E402,F401
