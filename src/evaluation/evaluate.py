import json
import os
import sys
import pandas as pd
from pathlib import Path
from typing import List, Optional, Tuple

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


def run_ragas_evaluation(
    golden_data: List[dict],
    indices: List[int],
    *,
    system_prompt: Optional[str] = None,
    retriever: Optional[MultimodalRetriever] = None,
    include_breakdown: bool = False,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, List[dict]]:
    """
    Run RAG evaluation for the given golden dataset indices.
    Returns (RAGAS DataFrame, faithfulness_breakdowns list).
    """
    if retriever is None:
        retriever = MultimodalRetriever()

    questions = []
    answers = []
    contexts = []
    ground_truths = []
    faithfulness_breakdowns = []

    for idx in indices:
        if idx < 0 or idx >= len(golden_data):
            if verbose:
                print(f"   Warning: Index {idx} out of range, skipping...")
            continue

        entry = golden_data[idx]
        query = entry["question"]
        ground_truth = entry["ground_truth"]

        if verbose:
            print(f"\n   [{idx + 1}/{len(golden_data)}] Q: {query[:60]}...")

        retrieval_results = retriever.search(query, k=10)
        _, llm_context_items = process_results_for_llm(retrieval_results)
        retrieved_text_list = [item["content"] for item in llm_context_items]
        generated_answer = generate_answer(
            query, llm_context_items, system_prompt=system_prompt
        )

        questions.append(query)
        answers.append(generated_answer)
        contexts.append(retrieved_text_list)
        ground_truths.append(ground_truth)

        if include_breakdown:
            try:
                breakdown = analyze_faithfulness(
                    query, generated_answer, retrieved_text_list
                )
                faithfulness_breakdowns.append(breakdown)
                if verbose:
                    print(
                        f"      Breakdown: {breakdown['supported_claims']}/{breakdown['total_claims']} claims supported"
                    )
            except Exception as e:
                if verbose:
                    print(f"      Warning: Could not generate breakdown: {e}")

    data_dict = {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    }
    dataset = Dataset.from_dict(data_dict)

    if verbose:
        print("Judge GPT is evaluating...")
    metrics = [faithfulness, answer_relevancy, context_precision, context_recall]
    results = evaluate(dataset=dataset, metrics=metrics)
    df = results.to_pandas()
    if "faithfulness" in df.columns:
        df["hallucination_rate"] = 1.0 - df["faithfulness"]
    return df, faithfulness_breakdowns


def run_evaluation(question_indices=None, all_questions=False):
    print("Starting RAG Evaluation...")

    if not DATASET_PATH.exists():
        print(f"Error: {DATASET_PATH} not found. Run generate_dataset.py first")
        return

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        golden_data = json.load(f)

    print("Initializing Retriever...")
    retriever = MultimodalRetriever()

    if all_questions:
        indices_to_evaluate = list(range(len(golden_data)))
        print(f"Evaluating ALL {len(golden_data)} test cases...")
    elif question_indices:
        indices_to_evaluate = question_indices
        print(f"Evaluating {len(indices_to_evaluate)} specific question(s): {indices_to_evaluate}")
    else:
        indices_to_evaluate = [0]
        print("Evaluating 1 question (default)")
        print("  Use --all to evaluate all questions, or --indices 0,1,2")

    df, faithfulness_breakdowns = run_ragas_evaluation(
        golden_data,
        indices_to_evaluate,
        include_breakdown=True,
        verbose=True,
    )

    print("\nEvaluation Complete")
    print(df)
    df.to_csv(RESULTS_PATH, index=False)
    print(f"Results saved to: {RESULTS_PATH}")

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