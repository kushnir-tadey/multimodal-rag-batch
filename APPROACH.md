# Approach & Design Report -- Multimodal RAG

Design choices, tools, and trade-offs for the Multimodal AI News RAG system.

---

## 1. Goals

* Scrape and persist AI news (The Batch) with text and images.
* Index text and images for vector similarity search (FAISS).
* Natural-language search with LLM-generated, cited answers.
* Evaluate retrieval and generation quality (RAGAS).
* Streamlit UI for search, analytics, and evaluation.

---

## 2. Architecture

1. **Scraper** -- fetches articles and all inline images, saves to `data/raw/` and `data/images/`.
2. **Indexer** -- cleans text, recursive chunking, embeds text (OpenAI or BGE-M3) and images (SigLIP), builds FAISS indexes.
3. **Retriever** -- vector search for text and images; text chunks are reranked (cross-encoder), then fused with images via RRF.
4. **Generator** -- builds context from text + optional images; GPT-4o-mini produces a cited answer.
5. **UI** -- query page, relevant images, analytics dashboard, evaluation dashboard.

---

## 3. Key Design Decisions

### 3.1 Retrieval & Reranking

* **Two-stage retrieval:** FAISS top-k for both text and images, then a cross-encoder (`ms-marco-MiniLM-L-6-v2`) reranks text chunks.
* **Score fusion:** Text and image embeddings live in different spaces. Reciprocal Rank Fusion (RRF, k=60) merges them into a single sorted list.

### 3.2 Image Selection

* After text reranking the system identifies cited articles and collects their images (skipping the decorative hero banner at position 0).
* Each candidate is scored by a weighted combination of **SigLIP visual similarity**, **filename-to-query keyword overlap**, and a weak **position-in-article** tie-breaker.
* A quality gate (score >= 50% of the top image) drops irrelevant padding so only genuinely relevant visuals are displayed and sent to the LLM.

### 3.3 LLM Context

* **Text:** aggregated by URL as numbered chunks; system prompt enforces strict `[ID]` citations.
* **Images (optional):** up to 5 quality-gated images sent as base64 vision input.

### 3.4 Embeddings & Indexing

* **Text:** configurable -- OpenAI `text-embedding-3-small` or SentenceTransformers `BAAI/bge-m3` via `.env`.
* **Images:** SigLIP `ViT-B-16-SigLIP` (webli). macOS can segfault; Docker recommended.

### 3.5 Evaluation

* RAGAS on a golden Q&A dataset (generated via GPT-4o): Faithfulness, Answer Relevancy, Context Precision, Context Recall.
* Evaluation UI loads `data/evaluation_results.csv` and shows per-row details with retrieval context.

---

## 4. Technologies

| Component        | Choice                                       |
|------------------|----------------------------------------------|
| Vector DB        | FAISS (CPU)                                  |
| Text embeddings  | OpenAI API or BGE-M3 (SentenceTransformers)  |
| Image embeddings | SigLIP (open_clip)                           |
| Reranker         | Cross-encoder (SentenceTransformers)         |
| LLM              | GPT-4o-mini (configurable)                   |
| UI               | Streamlit                                    |
| Eval             | RAGAS                                        |

---

