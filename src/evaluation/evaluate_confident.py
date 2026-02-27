import json
import os
import sys
from pathlib import Path
from typing import List, Optional

import pandas as pd
from dotenv import load_dotenv

os.environ.setdefault("DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE", "300")
os.environ.setdefault("DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE", "120")
os.environ.setdefault("DEEPEVAL_RETRY_MAX_ATTEMPTS", "3")

from deepeval import evaluate
from deepeval.evaluate import AsyncConfig
from deepeval.evaluate.types import EvaluationResult
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
)
from deepeval.test_case import LLMTestCase

from src.rag.context import process_results_for_llm
from src.rag.generator import generate_answer
from src.rag.retriever import MultimodalRetriever

load_dotenv()

DATASET_PATH = Path("data/golden_dataset.json")
RESULTS_PATH = Path("data/confident_evaluation_results.csv")


def create_test_cases(
    golden_data: List[dict],
    indices: List[int],
    *,
    system_prompt: Optional[str] = None,
    retriever: Optional[MultimodalRetriever] = None,
    verbose: bool = True,
) -> List[LLMTestCase]:
    if retriever is None:
        retriever = MultimodalRetriever()

    test_cases = []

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

        retrieval_context = [
            f"[{item.get('id', '?')}] {item.get('title', '')}\n{item.get('content', '')}"
            for item in llm_context_items
        ]

        generated_answer = generate_answer(
            query, llm_context_items, system_prompt=system_prompt
        )

        if verbose:
            print(f"      Generated answer length: {len(generated_answer)} chars")

        test_case = LLMTestCase(
            input=query,
            actual_output=generated_answer,
            expected_output=ground_truth,
            retrieval_context=retrieval_context,
        )
        test_cases.append(test_case)

    return test_cases


def run_confident_evaluation(
    golden_data: List[dict],
    indices: List[int],
    *,
    system_prompt: Optional[str] = None,
    retriever: Optional[MultimodalRetriever] = None,
    verbose: bool = True,
    test_name: str = "RAG Evaluation",
    use_async: bool = False,
    include_reason: bool = True,
    judge_model: Optional[str] = "gpt-4o-mini",
    throttle_seconds: float = 2.0,
) -> pd.DataFrame:
    """
    Run Confident AI evaluation using DeepEval.
    Metrics: Answer Relevancy, Faithfulness, Contextual Precision, Contextual Recall.
    Returns a pandas DataFrame with evaluation results.
    """
    test_cases = create_test_cases(
        golden_data,
        indices,
        system_prompt=system_prompt,
        retriever=retriever,
        verbose=verbose,
    )

    if not test_cases:
        print("No test cases created. Exiting.")
        return pd.DataFrame()

    if verbose:
        print(f"\n{'='*60}")
        print(f"Running Confident AI Evaluation on {len(test_cases)} test cases...")
        print(f"{'='*60}\n")

    judge = judge_model or "gpt-4o-mini"
    metric_kw = dict(
        threshold=0.7,
        include_reason=include_reason,
        async_mode=use_async,
        model=judge,
    )
    metrics = [
        AnswerRelevancyMetric(**metric_kw),
        FaithfulnessMetric(**metric_kw),
        ContextualPrecisionMetric(**metric_kw),
        ContextualRecallMetric(**metric_kw),
    ]

    async_config = AsyncConfig(
        max_concurrent=1,
        throttle_value=throttle_seconds,
        run_async=False,
    )
    
    if verbose:
        print(f"Starting evaluation (one metric at a time, {throttle_seconds}s delay), judge model: {judge}...")
        print(f"Evaluating {len(test_cases)} questions × {len(metrics)} metrics = {len(test_cases) * len(metrics)} total evaluations")
        est_minutes = len(test_cases) * len(metrics) * (3 + throttle_seconds) // 60
        print(f"Estimated time: ~{est_minutes} minutes")
    
    try:
        eval_result: EvaluationResult = evaluate(
            test_cases=test_cases,
            metrics=metrics,
            async_config=async_config,
        )
    except TimeoutError as e:
        print("Timeout:", e)
        print("Try fewer questions or include_reason=False.")
        raise
    except Exception as e:
        err_str = str(e).lower()
        if "ratelimit" in err_str or "rate_limit" in err_str or "429" in err_str:
            print("Rate limit (429). Use --throttle or --indices for smaller batches.")
        else:
            print("Evaluation error:", e)
        raise

    metric_name_map = {
        "Answer Relevancy": "answerrelevancy",
        "Faithfulness": "faithfulness",
        "Contextual Precision": "contextualprecision",
        "Contextual Recall": "contextualrecall",
    }
    results = []
    for i, test_result in enumerate(eval_result.test_results):
        retrieval_context = getattr(test_result, "retrieval_context", None) or []
        result_row = {
            "question_index": indices[i] if i < len(indices) else i,
            "question": getattr(test_result, "input", None) or "",
            "expected_output": getattr(test_result, "expected_output", None) or "",
            "actual_output": getattr(test_result, "actual_output", None) or "",
            "retrieval_context_length": len(retrieval_context),
            "retrieval_contexts": json.dumps(retrieval_context) if retrieval_context else "[]",
        }
        if test_result.metrics_data:
            for m in test_result.metrics_data:
                col = metric_name_map.get(m.name, m.name.lower().replace(" ", ""))
                result_row[col] = m.score
                result_row[f"{col}_success"] = m.success
                if m.reason:
                    result_row[f"{col}_reason"] = (m.reason[:500] if len(m.reason) > 500 else m.reason)
        results.append(result_row)

    df = pd.DataFrame(results)
    return df


def run_evaluation(
    question_indices=None,
    all_questions=False,
    test_name: str = "RAG Evaluation",
    use_async: bool = False,
    judge_model: Optional[str] = "gpt-4o-mini",
    throttle_seconds: float = 2.0,
):
    print("Starting Confident AI RAG Evaluation...")
    print("Test name:", test_name)

    api_key = os.getenv("CONFIDENT_API_KEY") or os.getenv("DEEPEVAL_API_KEY")
    if not api_key:
        print("Warning: CONFIDENT_API_KEY / DEEPEVAL_API_KEY not set. Results stay local.")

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

    df = run_confident_evaluation(
        golden_data,
        indices_to_evaluate,
        retriever=retriever,
        verbose=True,
        test_name=test_name,
        use_async=use_async,
        judge_model=judge_model,
        throttle_seconds=throttle_seconds,
    )

    if df.empty:
        print("\nNo results to save.")
        return

    print("Evaluation complete.")
    print(df.describe())
    df.to_csv(RESULTS_PATH, index=False)
    print("Results saved to:", RESULTS_PATH)
    if api_key:
        print("Uploaded to Confident AI. Dashboard: https://app.confident-ai.com/")


if __name__ == "__main__":
    # Parse command-line arguments
    question_indices = None
    all_questions = False
    test_name = "RAG Evaluation"
    use_async = False
    judge_model = "gpt-4o-mini"
    throttle_seconds = 2.0

    args = sys.argv[1:]
    while args:
        arg = args[0]
        if arg in ("--all", "-a"):
            all_questions = True
            args = args[1:]
        elif arg in ("--indices", "-i"):
            try:
                idx_arg = args[1]
                question_indices = [int(x.strip()) for x in idx_arg.split(",")]
                args = args[2:]
            except (ValueError, IndexError):
                print("Error: --indices requires comma-separated numbers (e.g., --indices 0,1,2)")
                sys.exit(1)
        elif arg in ("--test-name", "-n"):
            try:
                test_name = args[1]
                args = args[2:]
            except IndexError:
                print("Error: --test-name requires a name")
                sys.exit(1)
        elif arg == "--async":
            use_async = True
            args = args[1:]
        elif arg == "--judge-model":
            try:
                judge_model = args[1]
                args = args[2:]
            except IndexError:
                print("Error: --judge-model requires a model name (e.g. gpt-4o-mini)")
                sys.exit(1)
        elif arg == "--throttle":
            try:
                throttle_seconds = float(args[1])
                args = args[2:]
            except (IndexError, ValueError):
                print("Error: --throttle requires a number (e.g. --throttle 5)")
                sys.exit(1)
        elif arg.isdigit():
            question_indices = [int(arg)]
            args = args[1:]
        else:
            print("Usage:")
            print("  python -m src.evaluation.evaluate_confident [options]")
            print("  python -m src.evaluation.evaluate_confident --all")
            print("  python -m src.evaluation.evaluate_confident --indices 0,1,2")
            print("  python -m src.evaluation.evaluate_confident 0")
            print("  --judge-model gpt-4.1       Use GPT-4.1 judge (better quality, needs higher TPM)")
            print("  --throttle SECONDS          Delay between evaluations (default: 2, increase if hitting rate limits)")
            print("  --async                     Enable parallel metrics (faster, may hit rate limit)")
            sys.exit(1)

    if not all_questions and question_indices is None:
        question_indices = [0]

    run_evaluation(
        question_indices=question_indices,
        all_questions=all_questions,
        test_name=test_name,
        use_async=use_async,
        judge_model=judge_model,
        throttle_seconds=throttle_seconds,
    )
