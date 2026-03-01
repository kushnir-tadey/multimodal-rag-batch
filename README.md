# Multimodal AI News RAG

A production-ready **Retrieval-Augmented Generation (RAG)** system that aggregates AI news, processes it with smart recursive chunking, and enables users to search across both text and images using natural language.

## Key Features

* **Multimodal Search:** Retrieves both relevant text paragraphs and associated images for a query.
* **Recursive Chunking:** Uses advanced text splitting (NLTK/LangChain) to preserve semantic context.
* **Analytics Dashboard:**
    * **N-Gram Analysis:** Visualizes top keywords, bi-grams, and tri-grams.
    * **Health Metrics:** Monitors chunk sizes and distribution.
* **Automated Pipeline:** Single-command processing from raw scraping to vector indexing.
* **GPT-4o-mini Integration:** Generates grounded, accurate answers citing specific news sources.

---

##  Quick Start (Docker) 

The easiest way to run the app. No Python installation required.

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/kushnir-tadey/multimodal-rag-batch.git
    cd multimodal-rag-batch
    ```

2.  **Configure Environment:**
    Create a `.env` file in the project root. You can choose which embedding models and LLM to use; the app and indexer read these at runtime.

    **Required:**
    ```ini
    OPENAI_API_KEY="sk-..."
    ```
    (Needed for answer generation; also for text embeddings if you use the OpenAI backend.)

    **Optional — pick models and index location:**

    | Variable | Description | Example values |
    |----------|--------------|----------------|
    | `TEXT_EMBEDDING_MODEL` | Text embedding model name | `text-embedding-3-small` (OpenAI), `BAAI/bge-m3` (SentenceTransformers) |
    | `TEXT_EMBEDDING_BACKEND` | Backend for text embeddings | `openai` or `sentence_transformers` (must match the model) |
    | `IMAGE_EMBEDDING_MODEL` | Image encoder name | `ViT-B-16-SigLIP` |
    | `IMAGE_EMBEDDING_PRETRAINED` | Pretrained weights for image model | `webli` |
    | `LLM_MODEL` | Model for generating answers | `gpt-4o-mini` |
    | `FAISS_INDEX_SUBDIR` | Subfolder under `data/faiss_index/` for this config | e.g. `bge-m3_siglip-b16`, or leave empty for default index |
    | `RUN_EVALUATION` | (Docker only) Run RAG evaluation before starting the app | `1`, `true`, or `yes` to run; unset to skip |

    **Example — OpenAI text embeddings (default):**
    ```ini
    OPENAI_API_KEY="sk-..."
    TEXT_EMBEDDING_MODEL="text-embedding-3-small"
    TEXT_EMBEDDING_BACKEND="openai"
    IMAGE_EMBEDDING_MODEL="ViT-B-16-SigLIP"
    IMAGE_EMBEDDING_PRETRAINED="webli"
    LLM_MODEL="gpt-4o-mini"
    ```

    **Example — SentenceTransformers text embeddings:**
    ```ini
    OPENAI_API_KEY="sk-..."
    TEXT_EMBEDDING_MODEL="BAAI/bge-m3"
    TEXT_EMBEDDING_BACKEND="sentence_transformers"
    FAISS_INDEX_SUBDIR="bge-m3_siglip-b16"
    IMAGE_EMBEDDING_MODEL="ViT-B-16-SigLIP"
    IMAGE_EMBEDDING_PRETRAINED="webli"
    LLM_MODEL="gpt-4o-mini"
    ```

    If you change the embedding model or backend, set `FAISS_INDEX_SUBDIR` (or leave it blank to use the default index path) and **re-run the indexer** so the FAISS index matches the chosen model.

3.  **Open Docker and run:**
    ```bash
    docker compose up --build
    ```
    *The app will automatically index the data and launch.*

    **Optional — run evaluation on startup:**  
    To run RAG evaluation (golden dataset generation + RAGAS metrics) before Streamlit starts, add to your `.env` in the **same folder as `docker-compose.yml`**:
    ```ini
    RUN_EVALUATION=1
    ```
    Accepted values: `1`, `true`, or `yes` (case-insensitive). Evaluation runs only if `data/processed/articles_clean.json` exists (i.e. after the indexer has run at least once). Results are written to `data/evaluation_results.csv` and appear on the **Evaluation** page after you click "Reload results from disk."  
    Leave `RUN_EVALUATION` unset or remove it to skip evaluation and start the app as soon as indexing is done.

4.  **Open:** [http://localhost:8501](http://localhost:8501)

##  Architecture

1.  **Data Collection (Scraper):**
    * Fetches the latest AI news articles and associated images.
    * Saves raw data to `data/raw/` for auditing.

2.  **Indexing Engine:**
    * **Preprocessing:** Cleans raw HTML text and normalizes content.
    * **Recursive Chunking:** Uses `RecursiveCharacterTextSplitter` to break text into semantic units (preserving paragraphs and sentences) rather than arbitrary character counts.
    * **Embedding:** Converts text into vectors using OpenAI embeddings API, and images using SigLIP (via `open-clip-torch`).
    * **Storage:** Saves vectors into a local **FAISS** index for millisecond-latency search.

3.  **RAG Engine:**
    * **Retrieval:** Finds the top-k most relevant chunks based on vector similarity to the user's query.
    * **Generation:** Feeds the retrieved context to **GPT-4o-mini**, which generates a grounded, accurate answer citing specific sources.

4.  **User Interface:**
    * A Streamlit-based web app for interactive search.
    * Dedicated Analytics Dashboard for system monitoring.

---

##  Analytics & Evaluation

The system includes a production-grade **Analytics Dashboard** to monitor data health and content trends, plus a dedicated **Evaluation Dashboard** that presents RAG quality metrics using RAGAS (Retrieval-Augmented Generation Assessment).

### 1. Content Analysis (NLP)
* **N-Gram Extraction:** Visualizes top **Bi-grams** (2-word pairs) and **Tri-grams** (3-word phrases) to understand trending topics.
* **Lemmatization:** Uses NLTK to normalize words for accurate frequency counts.

### 2. Structural Health Metrics
* **Words per Chunk:** Monitors the distribution of chunk sizes.
* **Chunks per Article:** Visualizes the depth of indexed content (short news vs. long-form analysis).

### 3. RAG Quality Evaluation
* **RAGAS Metrics:** Comprehensive evaluation using industry-standard metrics:
  * **Faithfulness:** Measures if answers are grounded in retrieved context (lower = more hallucination)
  * **Answer Relevancy:** Measures how relevant generated answers are to questions
  * **Context Precision:** Measures how many retrieved chunks are relevant to the question
  * **Context Recall:** Measures how much of the ground truth is covered by retrieved context
* **Qualitative Examples:** View best and worst performing examples with side-by-side comparisons
* **Interactive Filtering:** Filter results by metric thresholds to identify failure patterns

### 4. Experimentation (Best Config Selection)

Jupyter notebooks document how the best prompt and embedding models were selected:

* **`notebooks/01_prompt_experiment.ipynb`** – Compare 5 prompt variants, select best by RAGAS scores (~$0.12–0.15, 12–20 min)
* **`notebooks/02_embedding_experiment.ipynb`** – Compare embedding model combinations, select best (~$0.10–0.12, 15–25 min)

Results are saved to `data/experiments/`. Run notebooks to reproduce config selection.

---

## Local Development (Manual Setup)

If you prefer to run components individually without Docker, follow these steps:

### 1. Environment Setup

Create and activate a virtual environment, then install dependencies:

```bash
# Create and activate virtual environment
python -m venv venv
# For Windows:
venv\Scripts\activate
# For Mac/Linux:
source venv/bin/activate
```

```bash
pip install -r requirements.txt
```

Create a `.env` file in the project root with the same variables as in **Quick Start** (see the table and examples above). At minimum set `OPENAI_API_KEY`; optionally set `TEXT_EMBEDDING_MODEL`, `TEXT_EMBEDDING_BACKEND`, `FAISS_INDEX_SUBDIR`, and the image/LLM options. If you change embedding config, re-run the indexer after scraping.

### 2. Usage Pipeline

**Step 1 — Scrape data:** Fetches articles and downloads images to `data/images/`.

```bash
python -m src.scraping.batch_scraper
```

**Step 2 — Index data:** Cleans text, embeds content, and builds the FAISS vector database.

```bash
python -m src.indexing.indexer
```

**Step 3 — Run the app:** Launches the web interface.

```bash
streamlit run src/ui/app.py
```

---

##  Project Structure

```text
multimodal-rag-batch/
├── notebooks/               # Experiment notebooks
│   ├── 01_prompt_experiment.ipynb
│   └── 02_embedding_experiment.ipynb
├── data/                    # Storage for data artifacts
│   ├── experiments/        # Prompt & embedding experiment results
│   ├── faiss_index/        # Vector database files
│   ├── images/             # Scraped images
│   ├── processed/          # Cleaned JSON data for Analytics
│   └── raw/                # Raw scraped data
├── src/
│   ├── indexing/           # ETL & Indexing logic
│   │   ├── chunker.py      # Recursive text splitting
│   │   └── indexer.py      # Main indexing pipeline
│   ├── rag/                # RAG Core Modules
│   │   ├── generator.py    # OpenAI generation logic
│   │   └── retriever.py    # FAISS search logic
│   ├── scraping/           # Data collection
│   │   └── batch_scraper.py
│   ├── ui/                 # Frontend application
│   │   ├── pages/
│   │   │   └── Analytics.py # Dashboard
│   │   └── app.py          # Main entry point
│   └── config.py           # Global settings
├── venv/                   # Virtual Environment
├── .env                    # API Keys (Git-ignored)
├── .gitignore              # Git ignore rules
└── requirements.txt        # Python dependencies
```

##  Technologies Used

* **Core Language:** Python 3.10+
* **LLM & AI:** OpenAI GPT-4o-mini
* **Vector Database:** FAISS (Facebook AI Similarity Search)
* **Embeddings:** 
    * **Text:** OpenAI `text-embedding-3-small` (via OpenAI API)
    * **Images:** SigLIP `ViT-B-16-SigLIP` (via `open-clip-torch`)
* **Web Framework:** Streamlit
* **Data Processing:**
    * **LangChain:** Recursive Text Splitting
    * **NLTK:** Stopword removal & Lemmatization
    * **Scikit-Learn:** N-gram analysis (Bi-grams/Tri-grams)
    * **Pandas:** Data manipulation
    * **BeautifulSoup4:** HTML parsing & scraping
* **Containerization:** Docker & Docker Compose
