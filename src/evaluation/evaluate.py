import json
import os
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
from datasets import Dataset 
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)

from src.rag.retriever import MultimodalRetriever
from src.rag.generator import generate_answer
from src.rag.context import process_results_for_llm

load_dotenv()

# Paths
DATASET_PATH = Path("data/golden_dataset.json")
RESULTS_PATH = Path("data/evaluation_results.csv")

def run_evaluation():
    print("Starting RAG Evaluation...")

    # 1. Load Golden Dataset
    if not DATASET_PATH.exists():
        print(f"Error: {DATASET_PATH} not found. Run generate_dataset.py first")
        return

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        golden_data = json.load(f)

    # 2. Initialize Retriever
    print("Initializing Retriever...")
    retriever = MultimodalRetriever()
    
    # Buffers for Ragas
    questions = []
    answers = []
    contexts = []
    ground_truths = []

    print(f"Evaluating {len(golden_data)} test cases...")

    # 3. Generate Answers for each Test Case
    for i, entry in enumerate(golden_data):
        query = entry['question']
        ground_truth = entry['ground_truth']
        
        print(f"   [{i+1}/{len(golden_data)}] Q: {query[:50]}...")

        # A. Retrieve
        retrieval_results = retriever.search(query, k=10)
        
        # B. Process Context
        _, llm_context_items = process_results_for_llm(retrieval_results)
        
        # Extract plain text list for Ragas
        retrieved_text_list = [item['content'] for item in llm_context_items]
        
        # C. Generate Answer
        generated_answer = generate_answer(query, llm_context_items)

        # D. Store Data
        questions.append(query)
        answers.append(generated_answer)
        contexts.append(retrieved_text_list)
        ground_truths.append(ground_truth)

    # 4. Create HuggingFace Dataset
    data_dict = {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths
    }
    dataset = Dataset.from_dict(data_dict)

    # 5. Run Ragas Evaluation
    print("Judge GPT is evaluating...")
    
    # Define Metrics
    metrics = [
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
    ]

    results = evaluate(
        dataset=dataset, 
        metrics=metrics,
    )

    # 6. Output Results
    print("\nEvaluation Complete")
    print(results)
    
    # Convert to Pandas for easy reading and saving
    df = results.to_pandas()
    
    # Calculate Hallucination Rate
    if 'faithfulness' in df.columns:
        df['hallucination_rate'] = 1.0 - df['faithfulness']
        
    df.to_csv(RESULTS_PATH, index=False)
    print(f"Results saved to: {RESULTS_PATH}")

if __name__ == "__main__":
    run_evaluation()