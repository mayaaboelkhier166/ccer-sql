# ===========================================
# Ranking Node (Execution-Aware Self-Consistency)
# ===========================================
"""
Ranks SQL candidates using execution signals + LLM verification.
Novel approach: combines execution success with semantic reasoning.
"""

import re
from typing import Dict, Any, List, Tuple

from langchain_groq import ChatGroq

from sql_generation.state import SQLAgentState, CandidateResult
from sql_generation.client_pool import get_groq_pool
from sql_generation.config import DEFAULT_CONFIG


VERIFICATION_PROMPT = """Evaluate which SQL query best answers the question.

## Question
{question}
{evidence_block}

## SQL Candidates
{candidates}

## Evaluation Criteria
For each query, check:
1. ✓ Uses correct tables mentioned in question/evidence?
2. ✓ JOIN conditions match foreign key relationships?
3. ✓ WHERE clause correctly filters as question asks?
4. ✓ SELECT returns only the requested columns?
5. ✓ Aggregations (COUNT, SUM, etc.) applied correctly?
6. ✓ ORDER BY and LIMIT match "top/highest/lowest" requirements?

Which query (1, 2, 3, or 4) best satisfies ALL criteria?
Answer with just the number:"""


def ranking_node(state: SQLAgentState) -> Dict[str, Any]:
    """
    Rank SQL candidates using execution signals + LLM.
    
    Ranking approach:
    1. Score by execution success
    2. Bonus for non-empty results
    3. Bonus for reasonable row counts
    4. Compliance bonus for candidates using only selected tables
       (penalises fan-out from spurious JOINs added from pretraining memory)
    5. LLM tiebreaker for multiple successes
    
    Args:
        state: Current agent state with execution results
        
    Returns:
        State updates with best SQL and scores
    """
    config = DEFAULT_CONFIG
    results = state.get("candidate_results", [])
    selected_tables = state.get("selected_tables", [])

    if not results:
        return {
            "error_type": "other",
            "error_message": "No candidates to rank",
            "current_stage": "refinement",
        }
    
    # Score each candidate
    scores = []
    for r in results:
        score = _compute_execution_score(r, config, selected_tables=selected_tables)
        scores.append(score)
    
    # Find successful candidates
    successful = [(i, r) for i, r in enumerate(results) if r["success"]]
    
    # SELF-CONSISTENCY VOTING: Pick SQL whose result appears most often
    if len(successful) >= 2:
        voted_idx, vote_confidence = self_consistency_vote(results, verbose=config.verbose)
        if vote_confidence > 0:
            scores[voted_idx] += config.llm_verification_weight * vote_confidence
            if config.verbose:
                print(f"  [Ranking] Self-consistency vote: candidate {voted_idx} ({vote_confidence*100:.0f}% agreement)")
    
    # LLM verification as additional signal (for top candidates)
    if successful:
        evidence = state.get("evidence", "")
        llm_best_idx = _llm_rank_candidates(
            state["question"], 
            [r for _, r in successful],
            evidence
        )
        if llm_best_idx is not None:
            # Map back to original index
            original_idx = successful[llm_best_idx][0]
            scores[original_idx] += config.llm_verification_weight * 0.5  # LLM gets 50% weight
    
    # Select best
    if scores:
        best_idx = max(range(len(scores)), key=lambda i: scores[i])
        best = results[best_idx]
        
        if best["success"]:
            return {
                "best_sql": best["sql"],
                "best_result": best["rows"],
                "candidate_scores": scores,
                "final_status": "success",
                "current_stage": "done",
            }
    
    # All failed or no good candidate
    return {
        "candidate_scores": scores,
        "current_stage": "refinement",
    }


def _compute_execution_score(
    result: CandidateResult,
    config,
    selected_tables: List[str] = None,
) -> float:
    """
    Compute score based on execution signals.

    Scoring components:
    - execution_success_weight   : base score for a query that runs without error
    - non_empty_result_weight    : bonus when the result set is non-empty
    - reasonable_row_count_weight: bonus when row count is within expected bounds
    - compliance bonus           : 50% of execution_success_weight added when the
                                   candidate uses ONLY the selected tables.
                                   This penalises spurious JOIN fan-out from
                                   pretraining memory (e.g. legalities/rulings on
                                   card_games) which inflates row counts and can
                                   land in the "reasonable" band by coincidence,
                                   causing the ranker to prefer a wrong query over
                                   a correctly stripped single-table candidate.
    """
    score = 0.0

    if not result["success"]:
        return score

    score += config.execution_success_weight

    if result["row_count"] > 0:
        score += config.non_empty_result_weight

    if config.min_reasonable_rows <= result["row_count"] <= config.max_reasonable_rows:
        score += config.reasonable_row_count_weight

    # Table compliance bonus — rewards candidates that use only selected tables.
    # Without this, a non-stripped candidate with extra JOINs can outscore a
    # correctly stripped candidate if both return rows in the "reasonable" band.
    if selected_tables:
        sql_lower = result["sql"].lower()
        allowed_lower = {t.lower() for t in selected_tables}

        # Extract FROM/JOIN table references (reuses same logic as compliance filter)
        table_refs = re.findall(r"\b(?:from|join)\s+([a-z_][a-z0-9_]*)", sql_lower)

        # Exclude CTE alias names to avoid false non-compliance flags
        cte_names = set(re.findall(r"\bwith\s+([a-z_][a-z0-9_]*)\s+as\b", sql_lower))
        cte_names |= set(re.findall(r",\s*([a-z_][a-z0-9_]*)\s+as\s*\(", sql_lower))

        used_tables = {t for t in table_refs if t not in cte_names}

        if used_tables.issubset(allowed_lower):
            score += config.execution_success_weight * 0.5

    return score


def _llm_rank_candidates(
    question: str,
    candidates: List[CandidateResult],
    evidence: str = "",
) -> int:
    """Use LLM to rank successful candidates."""
    pool = get_groq_pool()
    config = DEFAULT_CONFIG
    
    try:
        llm = pool.get_client(
            model=config.models.verification_model,
            temperature=0,
        )
        
        # Format candidates
        candidates_str = ""
        for i, r in enumerate(candidates, 1):
            candidates_str += f"{i}. {r['sql']}\n"
            candidates_str += f"   Result: {r['row_count']} rows\n\n"
        
        evidence_block = ""
        if evidence:
            evidence_block = f"\n## Evidence/Hint\n{evidence}\n"
        
        prompt = VERIFICATION_PROMPT.format(
            question=question,
            evidence_block=evidence_block,
            candidates=candidates_str,
        )
        
        response = llm.invoke(prompt)
        content = response.content.strip()
        
        # Extract number from response
        for char in content:
            if char.isdigit():
                idx = int(char) - 1
                if 0 <= idx < len(candidates):
                    return idx
        
        return 0  # Default to first
        
    except Exception:
        return 0  # Default to first on error


def self_consistency_vote(
    results: List[CandidateResult],
    verbose: bool = False,
) -> Tuple[int, float]:
    """
    Self-consistency voting: Pick SQL whose result appears most often.
    
    Inspired by DAIL-SQL and PET-SQL papers which show that voting on
    execution results improves accuracy by 3-5%.
    
    Args:
        results: List of candidate execution results
        verbose: Whether to print voting debug info
        
    Returns:
        (best_idx, confidence): Index of best candidate and vote confidence
    """
    result_groups: Dict[tuple, List[int]] = {}

    for idx, r in enumerate(results):
        if not r["success"]:
            continue

        rows = r.get("rows", []) or []

        try:
            result_key = tuple(
                sorted(
                    tuple(row) if hasattr(row, "__iter__") and not isinstance(row, str)
                    else (row,)
                    for row in rows
                )
            )
        except TypeError:
            result_key = (r["row_count"],)

        if result_key not in result_groups:
            result_groups[result_key] = []
        result_groups[result_key].append(idx)

    if not result_groups:
        return 0, 0.0

    best_group = max(result_groups.values(), key=len)
    best_idx = best_group[0]

    total_successful = sum(len(g) for g in result_groups.values())
    confidence = len(best_group) / total_successful if total_successful > 0 else 0.0

    if verbose:
        print(
            f"  [Self-Consistency] {len(best_group)}/{total_successful} "
            f"candidates agree ({confidence*100:.0f}%)"
        )

    return best_idx, confidence