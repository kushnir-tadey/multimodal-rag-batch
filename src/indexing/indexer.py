import json
import logging
import os
import numpy as np
import faiss
import torch
import open_clip
from pathlib import Path
from typing import List, Dict, Optional
from PIL import Image
from openai import OpenAI
from dotenv import load_dotenv

# --- IMPORTS FROM CONFIG ---
from src.indexing.chunker import Chunker
from src.config import (
    RAW_DIR,
    DATA_DIR,
    INDEX_DIR,
    PROCESSED_DIR,
    TEXT_EMBEDDING_MODEL,
    IMAGE_EMBEDDING_MODEL,
    IMAGE_EMBEDDING_PRETRAINED,
)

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
    if not text: return ""
    return text.strip()

def build_multimodal_index(
    output_subdir: Optional[str] = None,
    text_model: Optional[str] = None,
    image_model: Optional[str] = None,
    image_pretrained: Optional[str] = None,
):
    """
    Build multimodal FAISS index. If output_subdir is provided, indices are written
    to INDEX_DIR / output_subdir (e.g. for per-model experiment storage).
    """
    output_dir = INDEX_DIR / output_subdir if output_subdir else INDEX_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    text_index_path = output_dir / "text.index"
    text_metadata_path = output_dir / "text_metadata.json"
    image_index_path = output_dir / "image.index"
    image_metadata_path = output_dir / "image_metadata.json"

    _text_model = text_model or os.getenv("TEXT_EMBEDDING_MODEL", TEXT_EMBEDDING_MODEL)
    _image_model = image_model or os.getenv("IMAGE_EMBEDDING_MODEL", IMAGE_EMBEDDING_MODEL)
    _image_pretrained = image_pretrained or os.getenv(
        "IMAGE_EMBEDDING_PRETRAINED", IMAGE_EMBEDDING_PRETRAINED
    )

    logger.info("Initializing Hybrid Models...")
    # Text
    openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    logger.info(f"   - Text Model: {_text_model}")
    # Image
    logger.info(f"   - Image Model: {_image_model} ({_image_pretrained})")
    siglip_model, _, siglip_preprocess = open_clip.create_model_and_transforms(
        _image_model,
        pretrained=_image_pretrained,
    )
    siglip_tokenizer = open_clip.get_tokenizer(_image_model)
    
    chunker = Chunker(chunk_size=1000, chunk_overlap=200)

    # 2. Load Data
    raw_articles = load_data(RAW_DATA_PATH)
    logger.info(f"📚 Processing {len(raw_articles)} articles...")

    text_chunks = []
    text_metadata = []
    image_tensors = []
    image_metadata = []
    processed_articles = []
    doc_id_counter = 0

    # 3. Processing Loop
    for art in raw_articles:
        # A. Process Text
        cleaned_text = clean_text(art.get("text", ""))
        chunks = chunker.chunk_text(cleaned_text)

        # Persist a "processed" view for analytics + dataset generation.
        processed_articles.append(
            {
                "url": art.get("url", ""),
                "title": art.get("title", ""),
                "text": cleaned_text,
                "chunks": chunks,
                # Keep both remote and local image refs if available.
                "image_url": art.get("top_image_url") or art.get("image_url"),
                "local_image_path": art.get("local_image_path") or art.get("image_path"),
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

        # B. Process Images
        raw_img_path = art.get("image_path") or art.get("local_image_path")
        if raw_img_path:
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
                        "content": "[Visual Content]"
                    })
                    doc_id_counter += 1
                except Exception as e:
                    logger.warning(f"Image error {clean_filename}: {e}")

    # 4. Indexing (Text)
    if text_chunks:
        logger.info(f"Embedding {len(text_chunks)} text chunks...")
        text_embeddings = []
        batch_size = 100
        for i in range(0, len(text_chunks), batch_size):
            batch = text_chunks[i : i + batch_size]
            response = openai_client.embeddings.create(input=batch, model=_text_model)
            batch_embs = [d.embedding for d in response.data]
            text_embeddings.extend(batch_embs)
            
        text_emb_np = np.array(text_embeddings, dtype='float32')
        faiss.normalize_L2(text_emb_np)
        
        d_text = text_emb_np.shape[1]
        text_index = faiss.IndexFlatIP(d_text)
        text_index.add(text_emb_np)
        
        faiss.write_index(text_index, str(text_index_path))
        with open(text_metadata_path, "w", encoding="utf-8") as f:
            json.dump(text_metadata, f, indent=2)

    # 5. Indexing (Images)
    if image_tensors:
        logger.info(f"Embedding {len(image_tensors)} images...")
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

    # 6. Save processed data for Analytics + evaluation dataset generation
    try:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        with open(PROCESSED_DATA_PATH, "w", encoding="utf-8") as f:
            json.dump(processed_articles, f, ensure_ascii=False, indent=2)
        logger.info(f"Saved processed articles to {PROCESSED_DATA_PATH}")
    except Exception as e:
        logger.warning(f"Failed to write processed dataset: {e}")

    logger.info("Hybrid Indexing Complete")

if __name__ == "__main__":
    build_multimodal_index()