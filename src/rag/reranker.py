from __future__ import annotations

from typing import Any, Dict, List, Optional

_cross_encoder = None
_CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def _get_model():
    global _cross_encoder
    if _cross_encoder is None:
        from sentence_transformers import CrossEncoder
        _cross_encoder = CrossEncoder(_CROSS_ENCODER_MODEL)
    return _cross_encoder


def _score_at(scores, i: int) -> float:
    try:
        s = scores[i]
        if hasattr(s, "item"):
            return float(s.item())
        return float(s)
    except (IndexError, TypeError):
        return 0.0


def rerank(
    query: str,
    chunks: List[Dict[str, Any]],
    top_k: int = 4,
    *,
    content_key: str = "content",
    title_key: str = "title",
    min_score_ratio: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Return up to top_k chunks sorted by cross-encoder relevance. Optional min_score_ratio filters by score vs max."""
    if not chunks or top_k <= 0:
        return []
    pairs = []
    for c in chunks:
        text = c.get(content_key, "")
        title = c.get(title_key, "")
        if title:
            text = f"{title} {text}".strip()
        pairs.append([query, text or " "])
    model = _get_model()
    scores = model.predict(pairs)
    indexed = [(_score_at(scores, i), i) for i in range(len(chunks))]
    indexed.sort(key=lambda x: x[0], reverse=True)
    if min_score_ratio is not None and min_score_ratio > 0 and indexed:
        max_s = indexed[0][0]
        threshold = max_s * min_score_ratio
        filtered = [(s, i) for s, i in indexed if s >= threshold]
        if filtered:
            indexed = filtered
    return [chunks[i] for _, i in indexed[:top_k]]
