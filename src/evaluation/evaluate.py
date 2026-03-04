import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import List, Optional

import pandas as pd
from datasets import Dataset
from dotenv import load_dotenv
from ragas import evaluate
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

from src.rag.context import process_results_for_llm
from src.rag.generator import generate_answer
from src.rag.reranker import rerank
from src.rag.retriever import MultimodalRetriever

load_dotenv()

DATASET_PATH = Path("data/golden_dataset.json")
RESULTS_PATH = Path("data/evaluation_results.csv")


def run_ragas_evaluation(
    golden_data: List[dict],
    indices: List[int],
    *,
    system_prompt: Optional[str] = None,
    retriever: Optional[MultimodalRetriever] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    if retriever is None:
        retriever = MultimodalRetriever()

    questions = []
    answers = []
    contexts = []
    ground_truths = []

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

        raw_results = retriever.search(query, k=10)
        text_results = [r for r in raw_results if r.get("type") == "text"]
        image_results = [r for r in raw_results if r.get("type") == "image"]
        if text_results:
            text_reranked = rerank(query, text_results, top_k=min(10, len(text_results)), content_key="content", title_key="title")
        else:
            text_reranked = []
        k_rrf = 60
        for rank, item in enumerate(text_reranked, start=1):
            item["score"] = 1.0 / (k_rrf + rank)
        image_with_rrf = [dict(r) for r in image_results]
        for rank, item in enumerate(image_with_rrf, start=1):
            item["score"] = 1.0 / (k_rrf + rank)
        retrieval_results = text_reranked + image_with_rrf
        retrieval_results.sort(key=lambda x: x["score"], reverse=True)

        unique_docs, llm_context_items = process_results_for_llm(retrieval_results)

        url_counts = Counter(r.get("url") for r in text_reranked if r.get("url"))
        primary_url = url_counts.most_common(1)[0][0] if url_counts else None
        cited_urls = {d["url"] for d in unique_docs if d.get("url")}

        relevant_imgs = []
        if primary_url:
            primary_imgs = retriever.get_article_images({primary_url})
            scored_primary = retriever.score_images(query, primary_imgs) if primary_imgs else []
            relevant_imgs.extend(scored_primary)
        secondary_urls = cited_urls - ({primary_url} if primary_url else set())
        if secondary_urls and len(relevant_imgs) < 5:
            secondary_imgs = retriever.get_article_images(secondary_urls)
            scored_secondary = retriever.score_images(query, secondary_imgs) if secondary_imgs else []
            relevant_imgs.extend(scored_secondary[:5 - len(relevant_imgs)])

        if relevant_imgs:
            best = relevant_imgs[0].get("combined_score", 0)
            threshold = best * 0.5 if best > 0 else best * 1.5
            relevant_imgs = [img for img in relevant_imgs if img.get("combined_score", 0) >= threshold]

        next_id = len(unique_docs) + 1
        for img_item in relevant_imgs[:5]:
            llm_context_items.append({
                "type": "image",
                "id": next_id,
                "title": img_item.get("title", ""),
                "image_path": img_item["image_path"],
            })
            next_id += 1

        retrieved_text_list = [item["content"] for item in llm_context_items if item.get("type") == "text"]
        generated_answer = generate_answer(
            query, llm_context_items, system_prompt=system_prompt, include_images=True
        )

        questions.append(query)
        answers.append(generated_answer)
        contexts.append(retrieved_text_list)
        ground_truths.append(ground_truth)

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
    df["contexts"] = [json.dumps(c) for c in contexts]
    if "faithfulness" in df.columns:
        df["hallucination_rate"] = 1.0 - df["faithfulness"]
    return df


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

    df = run_ragas_evaluation(
        golden_data,
        indices_to_evaluate,
        verbose=True,
    )

    print("\nEvaluation Complete")
    print(df)
    df.to_csv(RESULTS_PATH, index=False)
    print(f"Results saved to: {RESULTS_PATH}")

if __name__ == "__main__":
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
            question_indices = [int(sys.argv[1])]
        else:
            print("Usage:")
            print("  python -m src.evaluation.evaluate           # Evaluate first question only (default)")
            print("  python -m src.evaluation.evaluate --all    # Evaluate all questions")
            print("  python -m src.evaluation.evaluate --indices 0,1,2  # Evaluate specific questions")
            print("  python -m src.evaluation.evaluate 0         # Evaluate question at index 0")
            sys.exit(1)
    
    run_evaluation(question_indices=question_indices, all_questions=all_questions)