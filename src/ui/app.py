import math
import re
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from src.rag.retriever import MultimodalRetriever
from src.rag.generator import generate_answer
from src.rag.context import process_results_for_llm
from src.rag.reranker import rerank

st.set_page_config(page_title="The Batch RAG", layout="wide")

st.title("🤖 The Batch Multimodal RAG")
st.markdown("Ask questions about **AI news**, and I'll find answers from *The Batch* articles and images.")


def make_citations_clickable(text, unique_docs):
    def replace_match(match):
        try:
            doc_id = int(match.group(1))
            doc = next((d for d in unique_docs if d['id'] == doc_id), None)
            if doc:
                return f"[[{doc_id}]]({doc['url']})"
        except:
            pass
        return match.group(0)
    return re.sub(r'\[(\d+)\]', replace_match, text)


if "search_results" not in st.session_state:
    st.session_state.search_results = []
if 'current_page' not in st.session_state:
    st.session_state.current_page = 1
if 'generated_answer' not in st.session_state:
    st.session_state.generated_answer = ""
if 'unique_docs' not in st.session_state: 
    st.session_state.unique_docs = []
if 'article_images' not in st.session_state:
    st.session_state.article_images = []

@st.cache_resource
def load_retriever():
    try:
        return MultimodalRetriever()
    except Exception as e:
        return None

retriever = load_retriever()
max_items = retriever.total_items if retriever else 10

with st.sidebar:
    st.header("Settings")
    slider_max = min(max_items, 100) if max_items > 0 else 10
    top_k = st.slider("Retrieval Context (Top K)", 1, slider_max, min(20, slider_max))
    
    if retriever:
        st.info(f"📚 Database contains {max_items} searchable items.")
    else:
        st.error("⚠️ Index not found.")
        
    st.divider()
    temperature = st.slider("Creativity", 0.0, 1.0, 0.0, 0.1)
    include_images_in_llm = st.checkbox("Include images in answer generation", value=True, help="Send retrieved images to the LLM (vision) for richer answers.")
    items_per_page = st.number_input("Grid items per page", 3, 12, 6)

with st.form("search_form"):
    query = st.text_input("Enter your question:", placeholder="e.g., What is new in robotics?")
    submit_button = st.form_submit_button("Search & Answer")

def _rrf_score(rank_1based: int, k: int = 60) -> float:
    return 1.0 / (k + rank_1based)


if submit_button and query:
    if not retriever:
        st.error("Retriever not ready.")
        st.stop()

    with st.spinner("Retrieving & generating..."):
        raw_results = retriever.search(query, k=top_k)
        text_results = [r for r in raw_results if r.get("type") == "text"]
        image_results = [r for r in raw_results if r.get("type") == "image"]

        if text_results:
            text_reranked = rerank(query, text_results, top_k=min(top_k, len(text_results)), content_key="content", title_key="title")
        else:
            text_reranked = []

        for rank, item in enumerate(text_reranked, start=1):
            item["score"] = _rrf_score(rank)
        image_with_rrf = []
        for rank, item in enumerate(image_results, start=1):
            copy = dict(item)
            copy["score"] = _rrf_score(rank)
            image_with_rrf.append(copy)
        results = text_reranked + image_with_rrf
        results.sort(key=lambda x: x["score"], reverse=True)

        unique_docs, text_context_for_llm = process_results_for_llm(results)

        url_counts = Counter(r.get("url") for r in text_reranked if r.get("url"))
        primary_url = url_counts.most_common(1)[0][0] if url_counts else None

        cited_urls = {d["url"] for d in unique_docs if d.get("url")}
        max_display = 3
        max_llm = 5

        relevant_imgs = []
        if primary_url:
            primary_imgs = retriever.get_article_images({primary_url})
            scored_primary = retriever.score_images(query, primary_imgs) if primary_imgs else []
            relevant_imgs.extend(scored_primary)

        secondary_urls = cited_urls - ({primary_url} if primary_url else set())
        if secondary_urls and len(relevant_imgs) < max_llm:
            secondary_imgs = retriever.get_article_images(secondary_urls)
            scored_secondary = retriever.score_images(query, secondary_imgs) if secondary_imgs else []
            remaining = max_llm - len(relevant_imgs)
            relevant_imgs.extend(scored_secondary[:remaining])

        if relevant_imgs:
            best = relevant_imgs[0].get("combined_score", 0)
            threshold = best * 0.5 if best > 0 else best * 1.5
            relevant_imgs = [img for img in relevant_imgs if img.get("combined_score", 0) >= threshold]

        next_id = len(unique_docs) + 1
        for img_item in relevant_imgs[:max_llm]:
            unique_docs.append({"id": next_id, "title": img_item.get("title", "Image"), "url": img_item.get("url", "")})
            text_context_for_llm.append({
                "type": "image",
                "id": next_id,
                "title": img_item.get("title", ""),
                "image_path": img_item["image_path"],
            })
            next_id += 1

        ans = generate_answer(query, text_context_for_llm, temperature=temperature, include_images=include_images_in_llm)
        st.session_state.search_results = results
        st.session_state.generated_answer = ans
        st.session_state.unique_docs = unique_docs
        st.session_state.article_images = relevant_imgs[:max_display]
        st.session_state.current_page = 1

if st.session_state.search_results:
    st.markdown("### Answer")
    if st.session_state.generated_answer:
        final_ans = make_citations_clickable(st.session_state.generated_answer, st.session_state.unique_docs)
        st.markdown(final_ans)

        if st.session_state.unique_docs:
            with st.expander("Sources / References", expanded=False):
                st.caption("Articles used:")
                for doc in st.session_state.unique_docs:
                    st.markdown(f"**[{doc['id']}]** [{doc['title']}]({doc['url']})")

    article_images = st.session_state.get("article_images", [])
    if article_images:
        seen_paths = set()
        unique_images = []
        for img in article_images:
            img_path = img.get("image_path")
            if img_path and img_path not in seen_paths:
                seen_paths.add(img_path)
                unique_images.append(img)
        if unique_images:
            st.divider()
            st.markdown("### Relevant Images")
            if len(unique_images) == 1:
                left, center, right = st.columns([1, 2, 1])
                with center:
                    st.image(unique_images[0]["image_path"], use_container_width=True)
                    st.caption(f"From: {unique_images[0].get('title', '')[:60]}")
            else:
                cols = st.columns(min(len(unique_images), 3))
                for i, img in enumerate(unique_images[:3]):
                    with cols[i]:
                        st.image(img["image_path"], use_container_width=True)
                        st.caption(f"From: {img.get('title', '')[:60]}")
    else:
        st.divider()
        st.caption("No relevant images found for this question.")

    st.divider()
    results = st.session_state.search_results
    seen_image_paths = set()
    deduplicated_results = []
    for item in results:
        if item["type"] == "image":
            img_path = item.get("image_path")
            if img_path in seen_image_paths:
                continue
            seen_image_paths.add(img_path)
        deduplicated_results.append(item)
    
    total_items = len(deduplicated_results)
    total_pages = math.ceil(total_items / items_per_page)
    
    if st.session_state.current_page > total_pages: 
        st.session_state.current_page = total_pages
    start = (st.session_state.current_page - 1) * items_per_page
    batch = deduplicated_results[start : start + items_per_page]

    with st.expander(f"View all retrieved context ({len(deduplicated_results)} items)", expanded=False):
        cols = st.columns(3)
        for idx, item in enumerate(batch):
            with cols[idx % 3]:
                with st.container(border=True):
                    st.markdown(f"**{item.get('title', '')[:50]}**")
                    st.caption(f"Score: {item.get('score', 0):.4f}")
                    if item["type"] == "image":
                        st.image(item["image_path"], use_container_width=True)
                        if item.get("url"):
                            st.caption(f"From: {item.get('url', '')[:60]}...")
                    else:
                        truncated_content = item["content"][:100] + "..." if len(item["content"]) > 100 else item["content"]
                        st.text(truncated_content)
                        if len(item["content"]) > 100:
                            with st.expander("View full chunk", expanded=False):
                                st.text_area("", item["content"], height=200, disabled=True, label_visibility="collapsed", key=f"full_chunk_{idx}_{st.session_state.current_page}")
                        
        if total_pages > 1:
            c1, _, c2 = st.columns([1, 8, 1])
            if c1.button("Prev") and st.session_state.current_page > 1:
                st.session_state.current_page -= 1
                st.rerun()
            if c2.button("Next") and st.session_state.current_page < total_pages:
                st.session_state.current_page += 1
                st.rerun()