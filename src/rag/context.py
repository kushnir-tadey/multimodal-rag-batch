from __future__ import annotations

from typing import Any, Dict, List, Tuple


def process_results_for_llm(results: List[Dict[str, Any]], *, max_text_chunks: int = 75) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Convert raw retriever results into:
      1) `unique_docs_list`: [{id, title, url}] for UI citations
      2) `llm_context`: one aggregated text item per unique URL

    Notes:
    - Only text items are used for LLM grounding (images are displayed in the UI separately).
    - Aggregation reduces repeated citations and keeps the prompt smaller.
    """
    unique_docs_map: Dict[str, Dict[str, Any]] = {}  # url -> {id, title, url, content_parts}
    unique_docs_list: List[Dict[str, Any]] = []

    text_results = [item for item in results if item.get("type") == "text"]

    for item in text_results[:max_text_chunks]:
        url = item.get("url", "#")
        title = item.get("title", "Unknown Title")
        content = item.get("content", "")

        if url not in unique_docs_map:
            new_id = len(unique_docs_list) + 1
            unique_docs_map[url] = {
                "id": new_id,
                "title": title,
                "url": url,
                "content_parts": [],
            }
            unique_docs_list.append({"id": new_id, "title": title, "url": url})

        unique_docs_map[url]["content_parts"].append(content)

    llm_context: List[Dict[str, Any]] = []
    for url, data in unique_docs_map.items():
        full_text = "\n...\n".join(data["content_parts"])
        llm_context.append(
            {
                "type": "text",
                "id": data["id"],
                "title": data["title"],
                "content": full_text,
                "url": data["url"],
            }
        )

    return unique_docs_list, llm_context

