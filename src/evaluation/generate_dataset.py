import json
import random
import os
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv

# Load Environment
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Paths
PROCESSED_DATA_PATH = Path("data/processed/articles_clean.json")
OUTPUT_PATH = Path("data/golden_dataset.json")

def generate_qa_pairs(text, title, num_questions=3):
    """
    Uses GPT-4o to generate specific, high-quality questions and answers
    based strictly on the provided text.
    """
    text_sample = text[:10000] if len(text) > 10000 else text
    
    prompt = f"""
    You are an expert examiner creating a test dataset for a RAG system.
    
    Article Title: {title}
    Article Text: {text_sample}{" (truncated)" if len(text) > 10000 else ""}

    Task:
    1. Create {num_questions} different, difficult, specific questions that can be answered using this text.
    2. For each question, write a detailed and factual Ground Truth answer.
    3. Ignore generic questions like "What is this article about?". Ask about specific specs, numbers, names, comparisons, or technical details.
    4. Ensure questions cover different aspects of the article (e.g., technical specs, comparisons, implications, specific examples).

    Output format (JSON only):
    {{
        "questions": [
            {{
                "question": "...",
                "ground_truth": "..."
            }},
            {{
                "question": "...",
                "ground_truth": "..."
            }}
        ]
    }}
    """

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
                    "index": len(dataset),  # 0-based; matches --indices in evaluate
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

    # Save
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)

    print(f"\nSuccessfully generated {len(dataset)} question-answer pairs (target: {target_count}).")
    if len(dataset) < target_count:
        print(f"Note: Generated {len(dataset)} pairs from {len(selected_articles)} articles (target was {target_count}).")
        print(f"Consider increasing questions_per_article or adding more articles.")
    print(f"Saved to: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()