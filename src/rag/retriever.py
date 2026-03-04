import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Set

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
                        meta = dict(self.text_metadata[idx])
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
                        meta = dict(self.image_metadata[idx])
                        meta["score"] = float(D[0][rank])
                        results.append(meta)
            except Exception as e:
                print(f"Error searching images: {e}")

        return results

    def get_article_images(self, article_urls: Set[str], *, skip_hero: bool = True) -> List[Dict]:
        if not self.image_index or not article_urls:
            return []
        results = []
        for m in self.image_metadata:
            if m.get("url") not in article_urls:
                continue
            if skip_hero and m.get("is_hero", False):
                continue
            results.append(dict(m))
        return results

    @staticmethod
    def _filename_keyword_overlap(query: str, image_path: str) -> float:
        import re as _re
        fname = image_path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        fname = _re.sub(r"^art\d+_", "", fname)
        fname_tokens = set(_re.split(r"[\s_\-]+", fname.lower())) - {""}
        query_tokens = set(_re.split(r"\W+", query.lower())) - {
            "", "what", "is", "the", "a", "an", "in", "of", "how", "does",
            "new", "about", "are", "do", "did", "was", "were", "can", "could",
            "and", "or", "to", "with", "for", "that", "this", "it", "its",
            "by", "from", "on", "at", "as", "be", "been", "has", "have",
            "had", "not", "but", "which", "their", "they", "we", "our",
            "especially", "particularly",
        }
        if not query_tokens or not fname_tokens:
            return 0.0
        overlap = len(query_tokens & fname_tokens)
        return max(overlap / len(query_tokens), overlap / len(fname_tokens))

    def score_images(
        self,
        query: str,
        images: List[Dict],
        *,
        keyword_weight: float = 0.5,
        position_weight: float = 0.03,
    ) -> List[Dict]:
        if not images or not self.image_index:
            return []
        idx_map = {}
        for i, meta in enumerate(self.image_metadata):
            path = meta.get("image_path")
            if path:
                idx_map[path] = i

        target_indices = []
        matched_images = []
        for img in images:
            idx = idx_map.get(img.get("image_path"))
            if idx is not None:
                target_indices.append(idx)
                matched_images.append(img)
        if not target_indices:
            return []

        with torch.no_grad():
            ht = self.siglip_tokenizer.tokenizer
            enc = ht([query], return_tensors="pt", padding=True, truncation=True)
            input_ids = enc["input_ids"].to(next(self.siglip_model.parameters()).device)
            query_vec = self.siglip_model.encode_text(input_ids)
        query_np = query_vec.cpu().numpy().astype("float32")
        faiss.normalize_L2(query_np)

        all_vecs = np.array(
            [self.image_index.reconstruct(int(idx)) for idx in target_indices],
            dtype="float32",
        )
        scores = (all_vecs @ query_np.T).flatten()

        max_pos = max((img.get("image_position", 0) for img in matched_images), default=1) or 1

        scored = []
        for img, s in zip(matched_images, scores):
            copy = dict(img)
            raw = float(s)
            pos = copy.get("image_position", 0)
            norm_pos = pos / max_pos
            kw = self._filename_keyword_overlap(query, copy.get("image_path", ""))
            copy["siglip_score"] = raw
            copy["keyword_score"] = kw
            copy["combined_score"] = raw + keyword_weight * kw + position_weight * norm_pos
            scored.append(copy)
        scored.sort(key=lambda x: x["combined_score"], reverse=True)
        return scored