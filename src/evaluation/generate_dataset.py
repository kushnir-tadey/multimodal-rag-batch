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

def generate_qa_pair(text, title):
    """
    Uses GPT-4o to generate a specific, high-quality question and answer
    based strictly on the provided text.
    """
    prompt = f"""
    You are an expert examiner creating a test dataset for a RAG system.
    
    Article Title: {title}
    Article Text: {text[:4000]} (truncated)

    Task:
    1. Create ONE difficult, specific question that can be answered using this text.
    2. Write the Ground Truth answer. The answer must be detailed and factual.
    3. Ignore generic questions like "What is this article about?". Ask about specific specs, numbers, or names.

    Output format (JSON only):
    {{
        "question": "...",
        "ground_truth": "..."
    }}
    """

    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0.7
        )
        return json.loads(response.choices[0].message.content)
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

    selected_articles = random.sample(articles, min(len(articles), 10))
    
    dataset = []

    print(f"Generating Golden Dataset from {len(selected_articles)} articles...")

    for i, art in enumerate(selected_articles):
        print(f"   [{i+1}/{len(selected_articles)}] Processing: {art.get('title', 'Unknown')[:40]}...")
        
        qa = generate_qa_pair(art.get('text', ''), art.get('title', ''))
        
        if qa:
            entry = {
                "question": qa['question'],
                "ground_truth": qa['ground_truth'],
                "source_title": art.get('title'),
                "source_url": art.get('url')
            }
            dataset.append(entry)

    # Save
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)

    print(f"\nAutomatically generated {len(dataset)} pairs.")
    print(f"Saved to: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()