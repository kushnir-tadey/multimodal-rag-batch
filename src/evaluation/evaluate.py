import json
import os
import sys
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
from src.evaluation.analyze_faithfulness import analyze_faithfulness

load_dotenv()

# Paths
DATASET_PATH = Path("data/golden_dataset.json")
RESULTS_PATH = Path("data/evaluation_results.csv")
FAITHFULNESS_BREAKDOWN_PATH = Path("data/faithfulness_breakdowns.json")

def run_evaluation(question_indices=None, all_questions=False):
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
    
    # Store detailed faithfulness breakdowns
    faithfulness_breakdowns = []

    # Determine which questions to evaluate
    if all_questions:
        indices_to_evaluate = list(range(len(golden_data)))
        print(f"Evaluating ALL {len(golden_data)} test cases...")
    elif question_indices:
        indices_to_evaluate = question_indices
        print(f"Evaluating {len(indices_to_evaluate)} specific question(s): {indices_to_evaluate}")
    else:
        # Default: evaluate only the first question
        indices_to_evaluate = [0]
        print(f"Evaluating 1 question (default: first question only)")
        print("  Use --all to evaluate all questions, or --indices 0,1,2 to specify which ones")

    # 3. Generate Answers for each Test Case
    for idx in indices_to_evaluate:
        if idx < 0 or idx >= len(golden_data):
            print(f"   ⚠ Warning: Index {idx} is out of range (0-{len(golden_data)-1}), skipping...")
            continue
            
        entry = golden_data[idx]
        query = entry['question']
        ground_truth = entry['ground_truth']
        
        print(f"\n   [{idx+1}/{len(golden_data)}] Q: {query[:60]}...")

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
        
        # E. Generate detailed faithfulness breakdown (always for single-question mode)
        print(f"      Generating detailed faithfulness breakdown...")
        try:
            breakdown = analyze_faithfulness(query, generated_answer, retrieved_text_list)
            faithfulness_breakdowns.append(breakdown)
            print(f"      ✓ Breakdown generated ({breakdown['supported_claims']}/{breakdown['total_claims']} claims supported)")
        except Exception as e:
            print(f"      ⚠ Warning: Could not generate breakdown: {e}")
            # Continue evaluation even if breakdown fails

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
    
    # Save detailed faithfulness breakdowns
    if faithfulness_breakdowns:
        with open(FAITHFULNESS_BREAKDOWN_PATH, "w", encoding="utf-8") as f:
            json.dump(faithfulness_breakdowns, f, indent=2, ensure_ascii=False)
        print(f"Detailed faithfulness breakdowns saved to: {FAITHFULNESS_BREAKDOWN_PATH}")

if __name__ == "__main__":
    # Parse command-line arguments
    question_indices = None
    all_questions = False
    
    if len(sys.argv) > 1:
        if "--all" in sys.argv or "-a" in sys.argv:
            all_questions = True
        elif "--indices" in sys.argv or "-i" in sys.argv:
            try:
                idx_arg = sys.argv[sys.argv.index("--indices") + 1] if "--indices" in sys.argv else sys.argv[sys.argv.index("-i") + 1]
                question_indices = [int(x.strip()) for x in idx_arg.split(",")]
            except (ValueError, IndexError):
                print("Error: --indices requires comma-separated numbers (e.g., --indices 0,1,2)")
                sys.exit(1)
        elif sys.argv[1].isdigit():
            # Simple case: just provide a single index
            question_indices = [int(sys.argv[1])]
        else:
            print("Usage:")
            print("  python -m src.evaluation.evaluate           # Evaluate first question only (default)")
            print("  python -m src.evaluation.evaluate --all    # Evaluate all questions")
            print("  python -m src.evaluation.evaluate --indices 0,1,2  # Evaluate specific questions")
            print("  python -m src.evaluation.evaluate 0         # Evaluate question at index 0")
            sys.exit(1)
    
    run_evaluation(question_indices=question_indices, all_questions=all_questions)