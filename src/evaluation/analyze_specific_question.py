import json
from pathlib import Path

from src.evaluation.analyze_faithfulness import analyze_faithfulness
from src.rag.context import process_results_for_llm
from src.rag.generator import generate_answer
from src.rag.retriever import MultimodalRetriever


def analyze_question(question_text: str, save_breakdown: bool = True):
    dataset_path = Path("data/golden_dataset.json")
    if not dataset_path.exists():
        print(f"Error: {dataset_path} not found")
        return None
    
    with open(dataset_path, "r", encoding="utf-8") as f:
        golden_data = json.load(f)
    
    entry = None
    for item in golden_data:
        if item['question'] == question_text:
            entry = item
            break
    
    if not entry:
        print(f"Question not found: {question_text}")
        return None
    
    print("Question:", entry["question"])
    print(f"Ground Truth: {entry['ground_truth'][:100]}...")
    
    print("\nFetching context...")
    retriever = MultimodalRetriever()
    retrieval_results = retriever.search(entry["question"], k=10)
    _, llm_context_items = process_results_for_llm(retrieval_results)
    retrieved_text_list = [item['content'] for item in llm_context_items]
    
    print(f"Retrieved {len(retrieved_text_list)} context chunks")
    for i, ctx in enumerate(retrieved_text_list[:3], 1):
        print(f"  Context {i}: {ctx[:100]}...")
    
    print("\nGenerating answer...")
    generated_answer = generate_answer(entry["question"], llm_context_items)
    print(f"\nGenerated Answer:\n{generated_answer}\n")
    
    print("\nAnalyzing faithfulness...")
    analysis = analyze_faithfulness(
        entry['question'],
        generated_answer,
        retrieved_text_list
    )
    
    print("\nResults:")
    print("Total claims:", analysis["total_claims"])
    print("Supported:", analysis["supported_claims"], "Unsupported:", analysis["unsupported_claims"])
    print("Faithfulness:", f"{analysis['faithfulness_score']:.3f}")

    if save_breakdown:
        breakdown_path = Path("data/faithfulness_breakdowns.json")
        breakdowns = []
        
        if breakdown_path.exists():
            with open(breakdown_path, "r", encoding="utf-8") as f:
                breakdowns = json.load(f)
        
        breakdowns = [b for b in breakdowns if b.get("question") != entry["question"]]
        breakdowns.append(analysis)
        with open(breakdown_path, "w", encoding="utf-8") as f:
            json.dump(breakdowns, f, indent=2, ensure_ascii=False)
        print("Breakdown saved to:", breakdown_path)
    
    return analysis


if __name__ == "__main__":
    question = "How does Claude Sonnet 4.5 perform on coding challenges compared to its predecessors and other models?"
    analyze_question(question)
