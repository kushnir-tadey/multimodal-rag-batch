import base64
import os
import time
from typing import Any, Dict, List, Optional

from openai import OpenAI

try:
    from openai import APIConnectionError, APITimeoutError
    _RETRYABLE_EXCEPTIONS = (APIConnectionError, APITimeoutError, ConnectionError)
except ImportError:
    APIConnectionError = Exception  # type: ignore
    APITimeoutError = Exception  # type: ignore
    _RETRYABLE_EXCEPTIONS = (ConnectionError,)  # built-in only

from src.config import LLM_MODEL

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Retry transient connection/timeout errors once
LLM_RETRY_DELAY_SEC = 2
LLM_MAX_RETRIES = 2

SYSTEM_PROMPT = """
You are a Senior AI News Analyst. Your task is to synthesize precise, technical answers based STRICTLY on the provided retrieved context.

### 1. INPUT STRUCTURE
The user will provide:
- **Query:** The specific question to be answered.
- **Context:** A list of numbered text chunks (e.g., [1], [2]) and optionally images.

### 2. STRICT CITATION RULES (CRITICAL)
- **Inline Citations:** Every factual statement must be cited immediately after it is stated.
- **Format:** Use square brackets with the source ID: `[ID]`.
- **Granularity:** Each distinct claim must have its own citation.
- **Bad Example:** "Qwen is fast and uses 512 experts. [1][2]"
- **Good Example:** "Qwen uses 512 experts [1]. It also uses Gated DeltaNet layers for speed [2]."
- **Multi-source Claims:** If a single sentence combines facts from multiple sources, cite all relevant IDs:
  "Qwen is fast and efficient [1][2]."

### 3. GROUNDING & SCOPE RULES (STRICT)
- **Grounding:** Use ONLY the provided context. Do not rely on prior knowledge or external training data.
- **No Hallucination:** Do NOT infer, extrapolate, or speculate beyond what is explicitly stated.
- **Directness:** Start your answer immediately. Do NOT use filler phrases like "Based on the context," "The text states," or "Here is the answer."
- **Refusal Condition:** If the context provides no relevant information, respond exactly with:
  **"The retrieved context does not contain sufficient information to answer this question."**
- **Conflict Handling:** If the provided context contains conflicting information, explicitly state the conflict and cite the conflicting sources without resolving it.

### 4. IMAGE HANDLING
- Mention images ONLY if they are technically relevant to answering the query.
- Reference format: "*(See image X)*".
- Do not interpret or assume details not explicitly described in the context.

### 5. OUTPUT FORMAT & STYLE
- Use clean, professional Markdown.
- Prefer bullet points for lists and structured explanations.
- Maintain a neutral, analytical tone.
- Be concise but technically complete.
"""

def generate_answer(
    query: str,
    retrieved_items: List[Dict[str, Any]],
    *,
    temperature: float = 0.0,
    model: Optional[str] = None,
    include_images: bool = False,
    system_prompt: Optional[str] = None,
):
    """
    Generate an answer grounded in retrieved context.
    """
    chosen_model = model or LLM_MODEL

    text_context = "### RETRIEVED TEXT CONTEXT\n"
    image_payloads: List[Dict[str, Any]] = []

    text_items = [item for item in retrieved_items if item.get("type") == "text"]
    image_items = [item for item in retrieved_items if item.get("type") == "image"]

    if not text_items:
        text_context += "No text articles found.\n"
    else:
        for i, item in enumerate(text_items):
            citation_id = item.get("id", i + 1)
            title = item.get("title", "")
            content = item.get("content", "")
            text_context += f"\n--- DOCUMENT [{citation_id}] ---\nSource Title: {title}\nContent: {content}\n"

    if include_images:
        for item in image_items:
            if item.get("image_path"):
                try:
                    with open(item["image_path"], "rb") as image_file:
                        base64_image = base64.b64encode(image_file.read()).decode("utf-8")
                        image_payloads.append(
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{base64_image}",
                                    "detail": "low",
                                },
                            }
                        )
                except Exception as e:
                    print(f"Error loading image {item.get('image_path')}: {e}")

    final_user_text = f"""
{text_context}

### USER QUERY
{query}
"""
    
    user_message_content = [{"type": "text", "text": final_user_text}]
    user_message_content.extend(image_payloads)

    prompt_to_use = system_prompt or SYSTEM_PROMPT
    last_error = None
    for attempt in range(LLM_MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=chosen_model,
                messages=[
                    {"role": "system", "content": prompt_to_use},
                    {"role": "user", "content": user_message_content}
                ],
                max_tokens=600,
                temperature=temperature,
                timeout=60.0,
            )
            return response.choices[0].message.content
        except _RETRYABLE_EXCEPTIONS as e:
            last_error = e
            if attempt < LLM_MAX_RETRIES - 1:
                time.sleep(LLM_RETRY_DELAY_SEC)
            continue
        except Exception as e:
            last_error = e
            break

    err_msg = str(last_error) if last_error else "Unknown error"
    if isinstance(last_error, (APIConnectionError, ConnectionError)) or "connection" in err_msg.lower():
        return (
            f"**Connection error calling the LLM.**\n\n"
            f"Details: {err_msg}\n\n"
            f"Please check your internet connection and that the OpenAI API is reachable, then try again."
        )
    if isinstance(last_error, APITimeoutError) or "timeout" in err_msg.lower():
        return (
            f"**Request timed out.**\n\n"
            f"Details: {err_msg}\n\n"
            f"The API took too long to respond. Try again in a moment."
        )
    return f"Error calling LLM: {err_msg}"