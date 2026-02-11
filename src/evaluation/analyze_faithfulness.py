"""
Detailed Faithfulness Analysis Tool
Shows claim-by-claim verification to help users understand and verify RAGAS faithfulness scores.
"""

import json
import os
from pathlib import Path
from typing import List, Dict, Any, Tuple
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def extract_claims(answer: str) -> List[str]:
    """
    Extract individual factual claims from the answer.
    Similar to what RAGAS does internally.
    """
    prompt = f"""
    Extract all individual factual claims from the following answer.
    Each claim should be a single, verifiable statement.
    Return ONLY a JSON object with a "claims" array of strings, one claim per string.
    
    Answer:
    {answer}
    
    Example format:
    {{"claims": ["Claim 1", "Claim 2", "Claim 3"]}}
    """
    
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0.0
        )
        result = json.loads(response.choices[0].message.content)
        # Handle different response formats
        if "claims" in result:
            return result["claims"]
        elif isinstance(result, list):
            return result
        else:
            # Fallback: simple sentence splitting
            sentences = [s.strip() for s in answer.split('.') if s.strip() and len(s.strip()) > 10]
            return sentences[:10]  # Limit to avoid too many claims
    except Exception as e:
        print(f"Error extracting claims: {e}")
        # Fallback: simple sentence splitting
        sentences = [s.strip() for s in answer.split('.') if s.strip() and len(s.strip()) > 10]
        return sentences[:10]


def verify_claim_against_context(claim: str, contexts: List[str]) -> Tuple[bool, str, int]:
    """
    Verify if a claim is supported by the context.
    Returns: (is_supported, supporting_evidence, context_index)
    """
    # Truncate contexts to avoid token limits
    truncated_contexts = [ctx[:800] for ctx in contexts[:10]]  # Limit to first 10 contexts, 800 chars each
    
    prompt = f"""
    Determine if the following claim can be inferred or directly supported by the provided context.
    
    Claim: {claim}
    
    Context:
    {chr(10).join([f"[Context {i+1}]: {ctx}" for i, ctx in enumerate(truncated_contexts)])}
    
    Respond with JSON:
    {{
        "supported": true or false,
        "evidence": "quote the exact text from context that supports this claim, or 'None' if not supported",
        "context_index": 0-based index of which context chunk contains the evidence (or -1 if not found)
    }}
    """
    
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0.0
        )
        result = json.loads(response.choices[0].message.content)
        return (
            result.get("supported", False),
            result.get("evidence", "None"),
            result.get("context_index", -1)
        )
    except Exception as e:
        print(f"Error verifying claim '{claim[:50]}...': {e}")
        return (False, f"Error during verification: {str(e)}", -1)


def analyze_faithfulness(question: str, answer: str, contexts: List[str]) -> Dict[str, Any]:
    """
    Complete faithfulness analysis: extract claims, verify each, calculate score.
    """
    # Step 1: Extract Claims
    claims = extract_claims(answer)
    
    # Step 2: Verify Each Claim
    verified_claims = []
    unsupported_claims = []
    
    for i, claim in enumerate(claims):
        is_supported, evidence, ctx_idx = verify_claim_against_context(claim, contexts)
        
        claim_result = {
            "claim": claim,
            "supported": is_supported,
            "evidence": evidence,
            "context_index": ctx_idx
        }
        
        if is_supported:
            verified_claims.append(claim_result)
        else:
            unsupported_claims.append(claim_result)
    
    # Step 3: Calculate Faithfulness
    total_claims = len(claims)
    supported_count = len(verified_claims)
    faithfulness_score = supported_count / total_claims if total_claims > 0 else 0.0
    
    return {
        "question": question,
        "answer": answer,
        "total_claims": total_claims,
        "supported_claims": supported_count,
        "unsupported_claims": len(unsupported_claims),
        "faithfulness_score": faithfulness_score,
        "claims_breakdown": {
            "verified": verified_claims,
            "unsupported": unsupported_claims
        },
        "contexts": contexts[:5]  # Store first 5 contexts for reference
    }
