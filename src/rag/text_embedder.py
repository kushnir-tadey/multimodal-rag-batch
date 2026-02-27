import os
from typing import List, Literal

import faiss
import numpy as np

Backend = Literal["openai", "sentence_transformers"]


def get_text_embeddings(
    backend: Backend,
    model_name: str,
    texts: List[str],
    batch_size: int = 100,
) -> np.ndarray:
    """Return L2-normalized embeddings (float32) for FAISS IndexFlatIP."""
    if not texts:
        return np.array([], dtype="float32").reshape(0, 0)

    if backend == "openai":
        return _embed_openai(model_name, texts, batch_size)
    if backend == "sentence_transformers":
        return _embed_sentence_transformers(model_name, texts, batch_size)
    raise ValueError(f"Unknown text embedding backend: {backend}")


def _embed_openai(model_name: str, texts: List[str], batch_size: int) -> np.ndarray:
    from openai import OpenAI

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = client.embeddings.create(input=batch, model=model_name)
        batch_embs = [d.embedding for d in response.data]
        all_embeddings.extend(batch_embs)
    out = np.array(all_embeddings, dtype="float32")
    faiss_normalize_l2(out)
    return out


def _embed_sentence_transformers(
    model_name: str, texts: List[str], batch_size: int
) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    out = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=len(texts) > 500,
    )
    if not isinstance(out, np.ndarray):
        out = np.asarray(out, dtype="float32")
    if out.dtype != np.float32:
        out = out.astype("float32")
    faiss_normalize_l2(out)
    return out


def faiss_normalize_l2(x: np.ndarray) -> None:
    faiss.normalize_L2(x)
