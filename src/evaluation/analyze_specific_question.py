"""
Standalone script to analyze faithfulness for a specific question.
Useful for debugging and understanding individual cases.
"""

import json
from pathlib import Path
from src.rag.retriever import MultimodalRetriever
from src.rag.generator import generate_answer
from src.rag.context import process_results_for_llm
from src.evaluation.analyze_faithfulness import analyze_faithfulness


def analyze_question(question_text: str, save_breakdown: bool = True):
    """
    Analyze faithfulness for a specific question.
    
    Args:
        question_text: The exact question text to analyze
        save_breakdown: Whether to save the breakdown to the main breakdowns file
    """
    # Load golden dataset
    dataset_path = Path("data/golden_dataset.json")
    if not dataset_path.exists():
        print(f"Error: {dataset_path} not found")
        return None
    
    with open(dataset_path, "r", encoding="utf-8") as f:
        golden_data = json.load(f)
    
    # Find the question
    entry = None
    for item in golden_data:
        if item['question'] == question_text:
            entry = item
            break
    
    if not entry:
        print(f"Question not found: {question_text}")
        return None
    
    print(f"\n{'='*80}")
    print(f"ANALYZING QUESTION")
    print(f"{'='*80}")
    print(f"\nQuestion: {entry['question']}")
    print(f"Ground Truth: {entry['ground_truth'][:100]}...")
    
    # Initialize retriever
    print("\n[RETRIEVAL] Fetching relevant context...")
    retriever = MultimodalRetriever()
    
    # Retrieve
    retrieval_results = retriever.search(entry['question'], k=10)
    _, llm_context_items = process_results_for_llm(retrieval_results)
    retrieved_text_list = [item['content'] for item in llm_context_items]
    
    print(f"Retrieved {len(retrieved_text_list)} context chunks")
    for i, ctx in enumerate(retrieved_text_list[:3], 1):
        print(f"  Context {i}: {ctx[:100]}...")
    
    # Generate answer
    print("\n[GENERATION] Generating answer...")
    generated_answer = generate_answer(entry['question'], llm_context_items)
    print(f"\nGenerated Answer:\n{generated_answer}\n")
    
    # Analyze faithfulness
    print("\n[ANALYSIS] Analyzing faithfulness...")
    analysis = analyze_faithfulness(
        entry['question'],
        generated_answer,
        retrieved_text_list
    )
    
    # Print summary
    print(f"\n{'='*80}")
    print(f"RESULTS")
    print(f"{'='*80}")
    print(f"Total Claims: {analysis['total_claims']}")
    print(f"Supported Claims: {analysis['supported_claims']}")
    print(f"Unsupported Claims: {analysis['unsupported_claims']}")
    print(f"Faithfulness Score: {analysis['faithfulness_score']:.3f}")
    
    # Save to main breakdowns file if requested
    if save_breakdown:
        breakdown_path = Path("data/faithfulness_breakdowns.json")
        breakdowns = []
        
        if breakdown_path.exists():
            with open(breakdown_path, "r", encoding="utf-8") as f:
                breakdowns = json.load(f)
        
        # Remove existing entry for this question if present
        breakdowns = [b for b in breakdowns if b.get('question') != entry['question']]
        
        # Add new breakdown
        breakdowns.append(analysis)
        
        with open(breakdown_path, "w", encoding="utf-8") as f:
            json.dump(breakdowns, f, indent=2, ensure_ascii=False)
        
        print(f"\n[SAVED] Breakdown saved to: {breakdown_path}")
    
    return analysis


if __name__ == "__main__":
    # Example: Analyze the Claude Sonnet 4.5 question
    question = "How does Claude Sonnet 4.5 perform on coding challenges compared to its predecessors and other models?"
    
    analyze_question(question)
