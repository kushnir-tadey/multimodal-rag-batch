import json
import os
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
import open_clip
import torch
from dotenv import load_dotenv

from src.config import (
    EFFECTIVE_INDEX_DIR,
    IMAGE_EMBEDDING_MODEL,
    IMAGE_EMBEDDING_PRETRAINED,
    TEXT_EMBEDDING_BACKEND,
    TEXT_EMBEDDING_MODEL,
)
from src.rag.text_embedder import Backend, get_text_embeddings

load_dotenv()


class MultimodalRetriever:
    def __init__(
        self,
        index_dir: Optional[Path] = None,
        text_model: Optional[str] = None,
        text_backend: Optional[Backend] = None,
        image_model: Optional[str] = None,
        image_pretrained: Optional[str] = None,
    ):
        self.index_dir = Path(index_dir) if index_dir else EFFECTIVE_INDEX_DIR
        self._text_model = text_model or os.getenv("TEXT_EMBEDDING_MODEL", TEXT_EMBEDDING_MODEL)
        self._text_backend: Backend = text_backend if text_backend is not None else (TEXT_EMBEDDING_BACKEND or "openai")  # type: ignore
        self._image_model = image_model or os.getenv("IMAGE_EMBEDDING_MODEL", IMAGE_EMBEDDING_MODEL)
        self._image_pretrained = image_pretrained or os.getenv(
            "IMAGE_EMBEDDING_PRETRAINED", IMAGE_EMBEDDING_PRETRAINED
        )
        self._load_resources()

    def _load_resources(self):
        text_index_path = self.index_dir / "text.index"
        text_metadata_path = self.index_dir / "text_metadata.json"
        image_index_path = self.index_dir / "image.index"
        image_metadata_path = self.index_dir / "image_metadata.json"

        if text_index_path.exists():
            self.text_index = faiss.read_index(str(text_index_path))
            with open(text_metadata_path, "r", encoding="utf-8") as f:
                self.text_metadata = json.load(f)
        else:
            self.text_index = None

        if image_index_path.exists():
            self.image_index = faiss.read_index(str(image_index_path))
            with open(image_metadata_path, "r", encoding="utf-8") as f:
                self.image_metadata = json.load(f)
            self.siglip_model, _, _ = open_clip.create_model_and_transforms(
                self._image_model,
                pretrained=self._image_pretrained,
            )
            self.siglip_tokenizer = open_clip.get_tokenizer(self._image_model)
        else:
            self.image_index = None

    @property
    def total_items(self) -> int:
        t = self.text_index.ntotal if self.text_index else 0
        i = self.image_index.ntotal if self.image_index else 0
        return t + i

    def search(self, query: str, k: int = 5):
        results = []

        if self.text_index:
            try:
                query_vec_text = get_text_embeddings(
                    self._text_backend, self._text_model, [query], batch_size=1
                )
                if query_vec_text.size == 0:
                    query_vec_text = np.zeros((1, self.text_index.d), dtype="float32")
                else:
                    query_vec_text = query_vec_text.reshape(1, -1).astype("float32")
                D, I = self.text_index.search(query_vec_text, k)
                for rank, idx in enumerate(I[0]):
                    if idx != -1 and idx < len(self.text_metadata):
                        meta = self.text_metadata[idx]
                        meta["score"] = float(D[0][rank])
                        results.append(meta)
            except Exception as e:
                print(f"Error searching text: {e}")

        if self.image_index:
            try:
                with torch.no_grad():
                    ht = self.siglip_tokenizer.tokenizer
                    enc = ht([query], return_tensors="pt", padding=True, truncation=True)
                    input_ids = enc["input_ids"].to(next(self.siglip_model.parameters()).device)
                    query_vec_img = self.siglip_model.encode_text(input_ids)
                    
                query_vec_img_np = query_vec_img.cpu().numpy().astype('float32')
                faiss.normalize_L2(query_vec_img_np)
                
                D, I = self.image_index.search(query_vec_img_np, k=3)
                for rank, idx in enumerate(I[0]):
                    if idx != -1 and idx < len(self.image_metadata):
                        meta = self.image_metadata[idx]
                        meta["score"] = float(D[0][rank])
                        results.append(meta)
            except Exception as e:
                print(f"Error searching images: {e}")

        return results