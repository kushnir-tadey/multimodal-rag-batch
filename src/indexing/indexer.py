import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional

import faiss
import numpy as np
import open_clip
import torch
from dotenv import load_dotenv
from PIL import Image

from src.config import (
    DATA_DIR,
    INDEX_DIR,
    PROCESSED_DIR,
    RAW_DIR,
    IMAGE_EMBEDDING_MODEL,
    IMAGE_EMBEDDING_PRETRAINED,
    TEXT_EMBEDDING_MODEL,
)
from src.indexing.chunker import Chunker
from src.rag.text_embedder import Backend, get_text_embeddings

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

RAW_DATA_PATH = RAW_DIR / "articles.json"
PROCESSED_DATA_PATH = PROCESSED_DIR / "articles_clean.json"


def load_data(file_path: Path) -> List[Dict]:
    if not file_path.exists():
        return []
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def clean_text(text: str) -> str:
    if not text:
        return ""
    return text.strip()


def build_multimodal_index(
    output_subdir: Optional[str] = None,
    text_model: Optional[str] = None,
    text_backend: Optional[Backend] = None,
    image_model: Optional[str] = None,
    image_pretrained: Optional[str] = None,
):
    output_dir = INDEX_DIR / output_subdir if output_subdir else INDEX_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    text_index_path = output_dir / "text.index"
    text_metadata_path = output_dir / "text_metadata.json"
    image_index_path = output_dir / "image.index"
    image_metadata_path = output_dir / "image_metadata.json"

    _text_model = text_model or os.getenv("TEXT_EMBEDDING_MODEL", TEXT_EMBEDDING_MODEL)
    _text_backend: Backend = (
        text_backend
        if text_backend is not None
        else os.getenv("TEXT_EMBEDDING_BACKEND", "openai")
    )
    _image_model = image_model or os.getenv("IMAGE_EMBEDDING_MODEL", IMAGE_EMBEDDING_MODEL)
    _image_pretrained = image_pretrained or os.getenv(
        "IMAGE_EMBEDDING_PRETRAINED", IMAGE_EMBEDDING_PRETRAINED
    )

    logger.info(
        "Text backend %s, model %s; image %s (%s)",
        _text_backend,
        _text_model,
        _image_model,
        _image_pretrained,
    )
    siglip_model, _, siglip_preprocess = open_clip.create_model_and_transforms(
        _image_model,
        pretrained=_image_pretrained,
    )

    chunker = Chunker(chunk_size=1000, chunk_overlap=200)

    raw_articles = load_data(RAW_DATA_PATH)
    logger.info("Processing %d articles", len(raw_articles))

    text_chunks = []
    text_metadata = []
    image_tensors = []
    image_metadata = []
    processed_articles = []
    doc_id_counter = 0

    for art in raw_articles:
        cleaned_text = clean_text(art.get("text", ""))
        chunks = chunker.chunk_text(cleaned_text)

        all_local_images: List[str] = []
        for p in (art.get("local_image_paths") or []):
            if p:
                all_local_images.append(p)
        legacy_path = art.get("image_path") or art.get("local_image_path")
        if legacy_path and legacy_path not in all_local_images:
            all_local_images.append(legacy_path)

        processed_articles.append(
            {
                "url": art.get("url", ""),
                "title": art.get("title", ""),
                "text": cleaned_text,
                "chunks": chunks,
                "image_url": art.get("top_image_url") or art.get("image_url"),
                "local_image_path": art.get("local_image_path") or art.get("image_path"),
                "local_image_paths": all_local_images,
            }
        )

        for chunk in chunks:
            text_chunks.append(chunk) 
            text_metadata.append({
                "id": doc_id_counter,
                "type": "text",
                "title": art.get("title", ""),
                "url": art.get("url", ""),
                "content": chunk
            })
            doc_id_counter += 1

        for img_idx, raw_img_path in enumerate(all_local_images):
            clean_filename = str(raw_img_path).replace("\\", "/").split("/")[-1]
            clean_image_path = DATA_DIR / "images" / clean_filename

            if clean_image_path.exists():
                try:
                    img = Image.open(clean_image_path).convert("RGB")
                    img_tensor = siglip_preprocess(img)
                    image_tensors.append(img_tensor)

                    image_metadata.append({
                        "id": doc_id_counter,
                        "type": "image",
                        "title": art.get("title", ""),
                        "url": art.get("url", ""),
                        "image_path": str(clean_image_path),
                        "content": "[Visual Content]",
                        "is_hero": img_idx == 0,
                        "image_position": img_idx,
                    })
                    doc_id_counter += 1
                except Exception as e:
                    logger.warning("Image error %s: %s", clean_filename, e)

    if text_chunks:
        logger.info("Embedding %d text chunks", len(text_chunks))
        text_emb_np = get_text_embeddings(_text_backend, _text_model, text_chunks, batch_size=100)
        
        d_text = text_emb_np.shape[1]
        text_index = faiss.IndexFlatIP(d_text)
        text_index.add(text_emb_np)
        
        faiss.write_index(text_index, str(text_index_path))
        with open(text_metadata_path, "w", encoding="utf-8") as f:
            json.dump(text_metadata, f, indent=2)

    if image_tensors:
        logger.info("Embedding %d images", len(image_tensors))
        image_batch = torch.stack(image_tensors)
        with torch.no_grad(), torch.cuda.amp.autocast():
            image_emb_torch = siglip_model.encode_image(image_batch)

        image_emb_np = image_emb_torch.cpu().numpy().astype('float32')
        faiss.normalize_L2(image_emb_np)

        d_img = image_emb_np.shape[1]
        image_index = faiss.IndexFlatIP(d_img)
        image_index.add(image_emb_np)

        faiss.write_index(image_index, str(image_index_path))
        with open(image_metadata_path, "w", encoding="utf-8") as f:
            json.dump(image_metadata, f, indent=2)

    try:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        with open(PROCESSED_DATA_PATH, "w", encoding="utf-8") as f:
            json.dump(processed_articles, f, ensure_ascii=False, indent=2)
        logger.info("Saved processed articles to %s", PROCESSED_DATA_PATH)
    except Exception as e:
        logger.warning("Failed to write processed dataset: %s", e)

    logger.info("Indexing complete")

if __name__ == "__main__":
    output_subdir = (os.getenv("FAISS_INDEX_SUBDIR") or "").strip() or None
    build_multimodal_index(output_subdir=output_subdir)