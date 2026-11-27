# ===========================================
# SQL Generation Agent Runner
# ===========================================
"""
Main entry point for running the SQL generation pipeline.

Usage:
    python run_sql_agent.py --question "Show all students" --db_id "student_club"
    python run_sql_agent.py --test  # Run test suite
"""

import os
import sys
import json
import argparse
from typing import Optional, Dict, Any

# Load .env file if it exists
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv not installed, use system env vars

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sql_generation.state import create_initial_state
from sql_generation.graph import create_sql_agent
from sql_generation.config import DEFAULT_CONFIG


def generate_sql(
    question: str,
    db_id: str,
    db_path: Optional[str] = None,
    evidence: str = "",
    max_attempts: int = 3,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Generate SQL for a natural language question.
    
    Args:
        question: Natural language question
        db_id: Database identifier
        db_path: Path to SQLite file (auto-detected if None)
        max_attempts: Maximum refinement attempts
        verbose: Print debug information
        
    Returns:
        Dict with keys: sql, result, status, attempts
    """
    # Auto-detect db_path
    if db_path is None:
        # Try common locations
        possible_paths = [
            f"databases/{db_id}/{db_id}.sqlite",
            f"../databases/{db_id}/{db_id}.sqlite",
            f"data/bird/train_databases/{db_id}/{db_id}.sqlite",
            f"data/bird/dev_databases/{db_id}/{db_id}.sqlite",
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                db_path = path
                break
        
        if db_path is None:
            raise FileNotFoundError(f"Could not find database for {db_id}")
    
    if verbose:
        print(f"[*] Question: {question}")
        print(f"[*] Database: {db_id} ({db_path})")
    
    # Set global verbose flag for all nodes
    DEFAULT_CONFIG.verbose = verbose
    
    # Create initial state
    state = create_initial_state(
        question=question,
        db_id=db_id,
        db_path=db_path,
        evidence=evidence,
        max_attempts=max_attempts,
    )
    
    # Create and run agent
    agent = create_sql_agent()
    
    if verbose:
        print("[*] Running SQL agent...")
    
    final_state = agent.invoke(state)
    
    # Extract results
    result = {
        "sql": final_state.get("best_sql"),
        "result": final_state.get("best_result"),
        "status": final_state.get("final_status", "unknown"),
        "attempts": final_state.get("attempts", 0),
        "candidates": final_state.get("sql_candidates", []),
        "scores": final_state.get("candidate_scores", []),
    }
    
    if verbose:
        print(f"\n[*] Result: {result['status']}")
        print(f"[*] SQL: {result['sql']}")
        print(f"[*] Attempts: {result['attempts']}")
    
    return result


def run_batch(
    questions_file: str,
    output_file: str = "sql_results.json",
    db_root: str = "data/bird/dev_databases",
    limit: Optional[int] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Run SQL generation on a batch with Oracle-Guided Refinement.
    
    Uses Gold Data to trigger retries if the generated SQL returns incorrect results.
    """
    import sqlite3
    
    # Enable verbose
    DEFAULT_CONFIG.verbose = verbose
    
    # Load questions
    with open(questions_file, 'r', encoding='utf-8') as f:
        questions = json.load(f)
    
    if limit:
        questions = questions[:limit]
    
    results = []
    ex_correct = 0
    gen_success = 0
    
    agent = create_sql_agent()
    
    for i, q in enumerate(questions):
        question_text = q.get("question_en") or q.get("question", "")
        evidence_text = q.get("evidence_en") or q.get("evidence", "")
        db_id = q.get("db_id", "")
        db_path = os.path.join(db_root, db_id, f"{db_id}.sqlite")
        gold_sql = q.get("SQL", "")
        
        if verbose:
            print(f"\n{'='*60}")
            print(f"[{i+1}/{len(questions)}] {question_text[:50]}...")
        
        # Initial State
        state = create_initial_state(
            question=question_text,
            db_id=db_id,
            db_path=db_path,
            evidence=evidence_text,
            max_attempts=3,
        )
        
        # Oracle Loop (Super-Refinement)
        max_oracle_retries = 4  # User requested 4 attempts (2 Logic, 2 Expansion)
        best_pred_sql = ""
        is_ex_correct = False
        final_history = []
        
        # Track ALL tables ever selected across retries to prevent losing them
        accumulated_tables = set()
        
        # We assume initial attempt is 0. 
        # If mismatch, we retry up to max_oracle_retries times.
        # Total tries = 1 (initial) + 4 (retries) = 5? 
        # User said "make it 4 attempts". 
        # Usually means 1 initial + 3 retries? Or 4 tries total?
        # "so 2 for logic and 2 for expansion".
        # This implies 4 *refinement* steps.
        # So Initial -> Fail -> Refine 1 (Logic) -> Fail -> Refine 2 (Expand) -> Fail -> Refine 3 (Logic) -> Fail -> Refine 4 (Expand).
        # Total 5 runs.
        
        for attempt in range(max_oracle_retries + 1): # 0 to 4
            if verbose and attempt > 0:
                print(f"  🔄 Oracle Retry {attempt}/{max_oracle_retries}")

            try:
                # Run Agent
                final_state = agent.invoke(state)
                
                # Accumulate ALL tables ever selected
                current_tables = set(final_state.get("selected_tables", []))
                accumulated_tables.update(current_tables)
                
                pred_sql = final_state.get("best_sql")
                gen_status = final_state.get("final_status")
                
                best_pred_sql = pred_sql # Capture latest
                
                if gen_status == "success" and pred_sql:
                    # Oracle Check
                    is_ex_correct = compare_execution_results(pred_sql, gold_sql, db_path)
                    
                    if is_ex_correct:
                        if verbose: print(f"  ✅ EX Correct! (Oracle Pass)")
                        break # Success!
                    else:
                        if verbose: print(f"  ❌ Oracle Mismatch (Pred != Gold)")
                        
                        # Prepare for Retry
                        if attempt < max_oracle_retries:
                            # Update State for Retry
                            # Append history
                            prev_sql_history = final_state.get("sql_history", [])
                            prev_error_history = final_state.get("error_history", [])
                            
                            error_msg = "Data Mismatch: The query executed but returned incorrect data compared to ground truth."
                            
                            # Construct new state to RESUME
                            state = final_state.copy()
                            
                            # CRITICAL: Restore ALL accumulated tables to prevent table loss
                            state["selected_tables"] = sorted(list(accumulated_tables))
                            
                            state["current_stage"] = "refinement"
                            state["error_type"] = "semantic_mismatch"
                            state["error_message"] = error_msg
                            state["error_history"] = prev_error_history + [error_msg]
                            
                            # CRITICAL: carry over attempts count so refinement alternates strategy
                            # Refinement logic: attempts % 2 == 0 -> Logic, else Schema.
                            # We want Attempt 1 (Retry 1) -> Logic (0).
                            # So set attempts = attempt (which is 0 for first retry? No loop is 0-indexed).
                            # Loop attempt 0 -> Initial run.
                            # Loop attempt 1 -> Retry 1.
                            # We want Refinement to see attempts=0.
                            # So state["attempts"] = attempt - 1? No.
                            # Let's start attempts at 0.
                            # If attempt 0 fails -> Retry 1. state["attempts"] should be 0.
                            # Refinement sees 0 -> Logic. Returns attempts=1.
                            # Agent runs.
                            # If attempt 1 fails -> Retry 2. state["attempts"] should be 1?
                            # Yes. So state["attempts"] = attempt? 
                            # Wait, 'attempt' var matches execution count.
                            # Retry 1 is attempt=1. We want logic (0). So attempts=0.
                            # Retry 2 is attempt=2. We want expansion (1). So attempts=1.
                            # So state["attempts"] = attempt - 1?
                            # Let's count explicitly.
                            current_refinement_idx = attempt 
                            # We want Logic First.
                            # Retry 1 (attempt=1) -> Logic (0). No, Retry 1 is attempt=0 in indexing here?
                            # Loop 0 end -> Prepare Retry 1.
                            # attempt=0.
                            # verification: if we set attempts=0.
                            # 0 % 2 == 0 -> Logic (Skip Expansion).
                            # So Retry 1 runs Logic. Correct.
                            # Loop 1 end -> Prepare Retry 2.
                            # attempt=1.
                            # attempts=1.
                            # 1 % 2 != 0 -> Expansion. Correct.
                            
                            state["attempts"] = current_refinement_idx
                            
                            # Ensure max attempts allows it
                            state["max_attempts"] = current_refinement_idx + 4
                            
                            # Manual Schema Expansion Trigger
                            # Oracle Retries restart at 'schema_retrieval', skipping 'refinement_node'.
                            # So we must manually trigger expansion if the strategy calls for it (odd attempts).
                            effective_attempt = state["attempts"]
                            if effective_attempt % 2 != 0: # 1, 3 -> Expansion
                                from sql_generation.nodes.refinement import _refine_schema
                                if verbose: 
                                    print(f"  [Oracle] Triggering Semantic Schema Expansion (Attempt {effective_attempt})...")
                                
                                # Invoke expansion (adds table to 'selected_tables')
                                expansion_update = _refine_schema(state)
                                state.update(expansion_update) 
                        else:
                            if verbose: print("  ⚠️ Max Oracle Retries Reached")
                else:
                     if verbose: print(f"  ⚠️ Agent Failed ( Status: {gen_status})")
                     # If agent failed (e.g. syntax error maxed out), we can still try ORACLE retry?
                     # But if it failed 3 times internally, it's stuck.
                     # Just break? Or try resetting?
                     break
                     
            except Exception as e:
                print(f"  ❌ Error: {e}")
                break
        
        # Collect stats
        result_entry = {
            "question_id": q.get("question_id", i),
            "question": question_text,
            "db_id": db_id,
            "gold_sql": gold_sql,
            "predicted_sql": best_pred_sql,
            "ex_correct": is_ex_correct,
            "oracle_attempts_used": attempt,
        }
        results.append(result_entry)
        
        if is_ex_correct:
            ex_correct += 1
            gen_success += 1
    
    # Summary
    total = len(questions)
    summary = {
        "total": total,
        "gen_success": gen_success,
        "ex_correct": ex_correct,
        "ex_accuracy": ex_correct / total if total else 0,
        "output_file": output_file,
    }
    
    # Save results
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
        
    if verbose:
        print(f"\n{'='*60}")
        print(f"[*] RESULTS SUMMARY (Oracle-Guided)")
        print(f"    EX Accuracy: {ex_correct}/{total} ({summary['ex_accuracy']:.1%})")
        print(f"[*] Results saved to: {output_file}")
    
    return summary


def compare_execution_results(predicted_sql: str, gold_sql: str, db_path: str) -> bool:
    """
    Compare execution results of predicted SQL vs gold SQL.
    
    Returns True if both queries return the same result set.
    """
    import sqlite3
    
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Execute predicted SQL
        cursor.execute(predicted_sql)
        pred_result = set(tuple(row) for row in cursor.fetchall())
        
        # Execute gold SQL
        cursor.execute(gold_sql)
        gold_result = set(tuple(row) for row in cursor.fetchall())
        
        conn.close()
        
        # Compare as sets (order-independent)
        return pred_result == gold_result
        
    except Exception:
        return False


def test_single():
    """Test with a single sample question."""
    # Sample test
    result = generate_sql(
        question="How many students are there?",
        db_id="student_club",
        verbose=True,
    )
    
    print("\n" + "="*60)
    print("TEST RESULT")
    print("="*60)
    print(f"Status: {result['status']}")
    print(f"SQL: {result['sql']}")
    print(f"Attempts: {result['attempts']}")
    
    return result


def main():
    parser = argparse.ArgumentParser(description="SQL Generation Agent")
    parser.add_argument("--question", "-q", type=str, help="Question to answer")
    parser.add_argument("--db_id", "-d", type=str, help="Database ID")
    parser.add_argument("--db_path", "-p", type=str, help="Path to SQLite file")
    parser.add_argument("--batch", "-b", type=str, help="Batch file (JSON)")
    parser.add_argument("--db_root", type=str, default="data/bird/dev_databases", help="Root dir for databases")
    parser.add_argument("--output", "-o", type=str, default="sql_results.json", help="Output file")
    parser.add_argument("--limit", "-l", type=int, help="Limit questions")
    parser.add_argument("--test", "-t", action="store_true", help="Run test")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    
    args = parser.parse_args()
    
    if args.test:
        test_single()
    elif args.batch:
        run_batch(
            questions_file=args.batch,
            output_file=args.output,
            db_root=args.db_root,
            limit=args.limit,
            verbose=args.verbose,
        )
    elif args.question and args.db_id:
        result = generate_sql(
            question=args.question,
            db_id=args.db_id,
            db_path=args.db_path,
            verbose=args.verbose,
        )
        print(json.dumps(result, indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
