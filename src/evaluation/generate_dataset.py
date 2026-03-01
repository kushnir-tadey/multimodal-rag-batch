import json
import os
import random
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

PROCESSED_DATA_PATH = Path("data/processed/articles_clean.json")
OUTPUT_PATH = Path("data/golden_dataset.json")


def generate_qa_pairs(text, title, num_questions=3):
    text_sample = text[:10000] if len(text) > 10000 else text
    truncated_note = " (text truncated for length)" if len(text) > 10000 else ""

    prompt = f"""You are an expert examiner who creates evaluation datasets for Retrieval-Augmented Generation (RAG) systems. Your goal is to produce question–answer pairs that can be used to measure how well a RAG system retrieves and grounds answers in the given article.

## Context

**Article title:** {title}
**Article text:**{truncated_note}

{text_sample}

## Task

Generate exactly {num_questions} question–answer pairs. For each pair:
- **Question:** Write a question that can be answered only using the article above. Use specific questions about facts, numbers, names, comparisons, or technical details. Cover different aspects of the article (e.g., technical specs, comparisons, implications, or concrete examples).
- **Ground truth:** Write a factual answer in 2–5 sentences, using only information from the article. Be precise and cite key details (numbers, names, dates) so an evaluator can check whether a RAG answer is grounded.

## Example

Input: An article about a new AI model that uses 512 experts and Gated DeltaNet layers.

Good output:
{{
  "questions": [
    {{
      "question": "How many experts does the model use and what architecture does it use for speed?",
      "ground_truth": "The model uses 512 experts. It uses Gated DeltaNet layers for speed."
    }}
  ]
}}

## Output

Return valid JSON only, with this exact structure. No other text before or after the JSON.
{{
  "questions": [
    {{ "question": "<your question>", "ground_truth": "<your answer>" }},
    {{ "question": "<your question>", "ground_truth": "<your answer>" }}
  ]
}}"""

    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0.7
        )
        result = json.loads(response.choices[0].message.content)
        if "questions" in result:
            return result["questions"]
        elif "question" in result:
            return [{"question": result["question"], "ground_truth": result["ground_truth"]}]
        else:
            return None
    except Exception as e:
        print(f"Error generating QA for {title}: {e}")
        return None

def main():
    if not PROCESSED_DATA_PATH.exists():
        print("Error: Processed data not found. Run the indexer first!")
        return

    print("Loading articles...")
    with open(PROCESSED_DATA_PATH, "r", encoding="utf-8") as f:
        articles = json.load(f)

    target_count = 50
    questions_per_article = 3
    selected_articles = articles if len(articles) <= 20 else random.sample(articles, 20)
    
    dataset = []

    print(f"Generating Golden Dataset from {len(selected_articles)} articles...")
    print(f"Target: {target_count} questions ({questions_per_article} per article)")

    for i, art in enumerate(selected_articles):
        article_text = art.get('text', '')
        if len(article_text) < 500:
            print(f"   [{i+1}/{len(selected_articles)}] Skipping: {art.get('title', 'Unknown')[:40]}... (too short)")
            continue
            
        print(f"   [{i+1}/{len(selected_articles)}] Processing: {art.get('title', 'Unknown')[:40]}...")
        
        qa_pairs = generate_qa_pairs(article_text, art.get('title', ''), num_questions=questions_per_article)
        
        if qa_pairs:
            for qa in qa_pairs:
                entry = {
                    "index": len(dataset),  
                    "question": qa['question'],
                    "ground_truth": qa['ground_truth'],
                    "source_title": art.get('title'),
                    "source_url": art.get('url')
                }
                dataset.append(entry)
                if len(dataset) >= target_count:
                    break
        
        if len(dataset) >= target_count:
            print(f"   Reached target of {target_count} questions!")
            break

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)

    print(f"\nSuccessfully generated {len(dataset)} question-answer pairs (target: {target_count}).")
    if len(dataset) < target_count:
        print(f"Note: Generated {len(dataset)} pairs from {len(selected_articles)} articles (target was {target_count}).")
        print(f"Consider increasing questions_per_article or adding more articles.")
    print(f"Saved to: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()