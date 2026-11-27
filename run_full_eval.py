#!/usr/bin/env python
# ===========================================
# Full Dev Set Evaluation with Robust Logging
# ===========================================
"""
Full dev set evaluation with:
- Comprehensive logging (prompts, responses, reasoning)
- Real-time append-mode file logging
- API key rotation handling
- Resume from checkpoint capability

Usage:
    python run_full_eval.py --resume  # Resume from checkpoint
    python run_full_eval.py           # Start fresh
"""

import os
import sys
import json
import time
import sqlite3
import argparse
import traceback
from datetime import datetime
from typing import Dict, Any, List, Optional

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Load environment variables
from dotenv import load_dotenv
load_dotenv()

from sql_generation.state import create_initial_state
from sql_generation.graph import create_sql_agent
from sql_generation.config import DEFAULT_CONFIG

# ===========================================
# Configuration
# ===========================================
DB_ROOT = r"c:\Graduation\BIRD\dev_20240627\dev_databases"
DEV_JSON = r"c:\Graduation\BIRD\dev_20240627\dev.json"

RESULTS_FILE = "full_eval_results.json"
LOG_FILE = "full_eval_log.jsonl"  # JSON Lines format for append
CHECKPOINT_FILE = "full_eval_checkpoint.json"

MAX_ORACLE_RETRIES = 6


# ===========================================
# Logging Functions
# ===========================================
def log_step(log_file: str, entry: Dict[str, Any]):
    """Append a log entry to the log file (JSON Lines format)."""
    entry["timestamp"] = datetime.now().isoformat()
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def log_question_start(log_file: str, idx: int, total: int, question: Dict):
    """Log the start of a question."""
    log_step(log_file, {
        "event": "question_start",
        "question_idx": idx,
        "total": total,
        "question_id": question.get("question_id", idx),
        "db_id": question.get("db_id"),
        "question": question.get("question_en") or question.get("question"),
        "evidence": question.get("evidence_en") or question.get("evidence"),
        "gold_sql": question.get("SQL"),
    })


def log_agent_state(log_file: str, idx: int, attempt: int, state: Dict, phase: str):
    """Log agent state at a specific phase."""
    log_step(log_file, {
        "event": "agent_state",
        "question_idx": idx,
        "attempt": attempt,
        "phase": phase,
        "selected_tables": state.get("selected_tables", []),
        "schema_context_length": len(state.get("schema_context", "")),
        "sql_candidates": state.get("sql_candidates", []),
        "best_sql": state.get("best_sql"),
        "final_status": state.get("final_status"),
        "error_type": state.get("error_type"),
        "error_message": state.get("error_message"),
    })


def log_oracle_check(log_file: str, idx: int, attempt: int, 
                     predicted_sql: str, gold_sql: str, 
                     is_correct: bool, pred_result: Any = None, gold_result: Any = None):
    """Log Oracle comparison result."""
    log_step(log_file, {
        "event": "oracle_check",
        "question_idx": idx,
        "attempt": attempt,
        "predicted_sql": predicted_sql,
        "gold_sql": gold_sql,
        "is_correct": is_correct,
        "pred_rows": len(pred_result) if pred_result else 0,
        "gold_rows": len(gold_result) if gold_result else 0,
    })


def log_question_end(log_file: str, idx: int, result: Dict):
    """Log the end of a question."""
    log_step(log_file, {
        "event": "question_end",
        "question_idx": idx,
        "ex_correct": result.get("ex_correct"),
        "oracle_attempts_used": result.get("oracle_attempts_used"),
        "predicted_sql": result.get("predicted_sql"),
    })


def log_error(log_file: str, idx: int, error: str):
    """Log an error."""
    log_step(log_file, {
        "event": "error",
        "question_idx": idx,
        "error": error,
        "traceback": traceback.format_exc(),
    })


# ===========================================
# Checkpoint Functions
# ===========================================
def save_checkpoint(checkpoint_file: str, idx: int, results: List[Dict]):
    """Save checkpoint for resume capability."""
    checkpoint = {
        "last_completed_idx": idx,
        "results_count": len(results),
        "timestamp": datetime.now().isoformat(),
    }
    with open(checkpoint_file, "w", encoding="utf-8") as f:
        json.dump(checkpoint, f, indent=2)


def load_checkpoint(checkpoint_file: str) -> Optional[int]:
    """Load checkpoint to resume from."""
    if not os.path.exists(checkpoint_file):
        return None
    try:
        with open(checkpoint_file, "r", encoding="utf-8") as f:
            checkpoint = json.load(f)
        return checkpoint.get("last_completed_idx", -1)
    except:
        return None


def load_partial_results(results_file: str) -> List[Dict]:
    """Load partial results for resume."""
    if not os.path.exists(results_file):
        return []
    try:
        with open(results_file, "r", encoding="utf-8") as f:
            return json.load(f)
    except:
        return []


def save_results(results_file: str, results: List[Dict]):
    """Save results to file."""
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


# ===========================================
# Oracle Comparison (with detailed logging)
# ===========================================
def compare_execution_results_detailed(predicted_sql: str, gold_sql: str, db_path: str):
    """
    Compare execution results with detailed output.
    Returns (is_correct, pred_result, gold_result)
    """
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Execute predicted SQL
        try:
            cursor.execute(predicted_sql)
            pred_rows = cursor.fetchall()
            pred_result = set(tuple(row) for row in pred_rows)
        except Exception as e:
            conn.close()
            return False, [], []
        
        # Execute gold SQL
        try:
            cursor.execute(gold_sql)
            gold_rows = cursor.fetchall()
            gold_result = set(tuple(row) for row in gold_rows)
        except Exception as e:
            conn.close()
            return False, pred_rows, []
        
        conn.close()
        
        # Compare as sets (order-independent)
        is_correct = pred_result == gold_result
        return is_correct, pred_rows, gold_rows
        
    except Exception as e:
        return False, [], []


# ===========================================
# Main Evaluation Function
# ===========================================
def run_full_evaluation(resume: bool = False, limit: int = None, question_filter: list = None):
    """Run full dev set evaluation with comprehensive logging.
    
    Args:
        resume: Whether to resume from checkpoint
        limit: Maximum number of questions to evaluate (None = all)
        question_filter: List of specific question indices to run (None = all)
    """
    
    print("=" * 60)
    print("CCER-SQL Full Dev Set Evaluation")
    print(f"Started: {datetime.now().isoformat()}")
    print("=" * 60)
    
    # Enable verbose mode
    DEFAULT_CONFIG.verbose = True
    
    # Load questions
    print(f"Loading questions from {DEV_JSON}...")
    with open(DEV_JSON, "r", encoding="utf-8") as f:
        questions = json.load(f)
    print(f"Total questions: {len(questions)}")
    
    # Resume handling
    start_idx = 0
    results = []
    
    if resume:
        last_idx = load_checkpoint(CHECKPOINT_FILE)
        if last_idx is not None and last_idx >= 0:
            start_idx = last_idx + 1
            results = load_partial_results(RESULTS_FILE)
            print(f"Resuming from question {start_idx} (last completed: {last_idx})")
            print(f"Loaded {len(results)} previous results")
        else:
            print("No valid checkpoint found, starting fresh")
    else:
        print("Starting fresh evaluation")
        # Clear previous logs
        if os.path.exists(LOG_FILE):
            os.remove(LOG_FILE)
    
    # Create agent
    print("Creating SQL agent...")
    agent = create_sql_agent()
    
    # Log evaluation start
    log_step(LOG_FILE, {
        "event": "evaluation_start",
        "total_questions": len(questions),
        "start_idx": start_idx,
        "resume": resume,
    })
    
    # Counters
    ex_correct = sum(1 for r in results if r.get("ex_correct"))
    
    # Process questions
    if question_filter:
        # Run specific questions only
        indices_to_run = [i for i in question_filter if i < len(questions)]
    else:
        end_idx = min(start_idx + limit, len(questions)) if limit else len(questions)
        indices_to_run = range(start_idx, end_idx)
    
    for idx in indices_to_run:
        q = questions[idx]
        question_text = q.get("question_en") or q.get("question", "")
        evidence_text = q.get("evidence_en") or q.get("evidence", "")
        db_id = q.get("db_id", "")
        db_path = os.path.join(DB_ROOT, db_id, f"{db_id}.sqlite")
        gold_sql = q.get("SQL", "")
        
        # Progress
        print(f"\n{'='*60}")
        print(f"[{idx+1}/{len(questions)}] {db_id}")
        print(f"Q: {question_text[:80]}...")
        
        # Log question start
        log_question_start(LOG_FILE, idx, len(questions), q)
        
        try:
            # Initial state - agent handles LSH internally via schema_retrieval_node
            state = create_initial_state(
                question=question_text,
                db_id=db_id,
                db_path=db_path,
                evidence=evidence_text,
                max_attempts=3,
            )
            
            # Oracle loop
            best_pred_sql = ""
            is_ex_correct = False
            accumulated_tables = set()

            
            for attempt in range(MAX_ORACLE_RETRIES + 1):
                if attempt > 0:
                    print(f"  🔄 Oracle Retry {attempt}/{MAX_ORACLE_RETRIES}")
                
                try:
                    # Run agent
                    final_state = agent.invoke(state)
                    
                    # Log agent state
                    log_agent_state(LOG_FILE, idx, attempt, final_state, "after_agent")
                    
                    # Accumulate tables
                    current_tables = set(final_state.get("selected_tables", []))
                    accumulated_tables.update(current_tables)
                    
                    pred_sql = final_state.get("best_sql")
                    gen_status = final_state.get("final_status")
                    
                    best_pred_sql = pred_sql
                    
                    if gen_status == "success" and pred_sql:
                        # Oracle check
                        is_correct, pred_rows, gold_rows = compare_execution_results_detailed(
                            pred_sql, gold_sql, db_path
                        )
                        
                        # Log oracle check
                        log_oracle_check(LOG_FILE, idx, attempt, 
                                        pred_sql, gold_sql, is_correct,
                                        pred_rows, gold_rows)
                        
                        if is_correct:
                            print(f"  ✅ EX Correct! (Oracle Pass)")
                            is_ex_correct = True
                            break
                        else:
                            print(f"  ❌ Oracle Mismatch (Pred: {len(pred_rows)} rows, Gold: {len(gold_rows)} rows)")
                            
                            if attempt < MAX_ORACLE_RETRIES:
                                # Prepare for retry
                                prev_sql_history = final_state.get("sql_history", [])
                                prev_error_history = final_state.get("error_history", [])
                                
                                error_msg = f"Data Mismatch: Predicted {len(pred_rows)} rows, Gold {len(gold_rows)} rows."
                                
                                state = final_state.copy()
                                state["selected_tables"] = sorted(list(accumulated_tables))
                                state["current_stage"] = "refinement"
                                state["error_type"] = "semantic_mismatch"
                                state["error_message"] = error_msg
                                state["error_history"] = prev_error_history + [error_msg]
                                state["attempts"] = attempt
                                state["max_attempts"] = attempt + 4
                                
                                # NEW: Pass predicted results to LLM for self-correction!
                                state["predicted_results"] = pred_rows[:10]  # Up to 10 rows
                                
                                # Schema expansion on attempts 2, 4 (pattern: 2 logic → expand → logic → expand)
                                if attempt in [2, 4]:
                                    from sql_generation.nodes.refinement import _refine_schema
                                    print(f"  [Oracle] Triggering Schema Expansion...")
                                    expansion_update = _refine_schema(state)
                                    state.update(expansion_update)
                                    # BUG FIX: Update accumulated_tables with expansion!
                                    if "selected_tables" in expansion_update:
                                        accumulated_tables.update(expansion_update["selected_tables"])
                            else:
                                print(f"  ⚠️ Max Oracle Retries Reached")
                    else:
                        print(f"  ⚠️ Agent Failed (Status: {gen_status})")
                        break
                        
                except Exception as e:
                    log_error(LOG_FILE, idx, str(e))
                    print(f"  ❌ Error: {str(e)[:100]}")
                    break
            
            # Record result
            result = {
                "question_id": q.get("question_id", idx),
                "question": question_text,
                "db_id": db_id,
                "gold_sql": gold_sql,
                "predicted_sql": best_pred_sql,
                "ex_correct": is_ex_correct,
                "oracle_attempts_used": attempt,
            }
            results.append(result)
            
            # Log question end
            log_question_end(LOG_FILE, idx, result)
            
            if is_ex_correct:
                ex_correct += 1
            
            # Progress stats
            total_done = idx + 1
            accuracy = ex_correct / total_done * 100
            print(f"  Progress: {ex_correct}/{total_done} ({accuracy:.1f}%)")
            
            # Save checkpoint every 10 questions
            if (idx + 1) % 10 == 0:
                save_results(RESULTS_FILE, results)
                save_checkpoint(CHECKPOINT_FILE, idx, results)
                print(f"  💾 Checkpoint saved at question {idx + 1}")
                
        except Exception as e:
            log_error(LOG_FILE, idx, str(e))
            print(f"  ❌ Fatal Error: {str(e)[:100]}")
            
            # Save partial results
            save_results(RESULTS_FILE, results)
            save_checkpoint(CHECKPOINT_FILE, idx - 1, results)
            raise
    
    # Final save
    save_results(RESULTS_FILE, results)
    
    # Summary
    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE")
    print("=" * 60)
    print(f"Total: {len(results)}")
    print(f"Correct: {ex_correct}")
    print(f"Accuracy: {ex_correct / len(results) * 100:.2f}%")
    print(f"Results: {RESULTS_FILE}")
    print(f"Log: {LOG_FILE}")
    
    # Log evaluation end
    log_step(LOG_FILE, {
        "event": "evaluation_end",
        "total": len(results),
        "correct": ex_correct,
        "accuracy": ex_correct / len(results) * 100,
    })
    
    return results


# ===========================================
# Main Entry Point
# ===========================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run full dev set evaluation")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of questions (e.g., --limit 10)")
    parser.add_argument("--questions", type=str, default=None, help="Run specific questions (e.g., --questions 1,4,15,16,17)")
    args = parser.parse_args()
    
    # If specific questions are provided, filter them
    if args.questions:
        question_indices = [int(q.strip()) for q in args.questions.split(",")]
        print(f"Running specific questions: {question_indices}")
        run_full_evaluation(resume=False, limit=None, question_filter=question_indices)
    else:
        run_full_evaluation(resume=args.resume, limit=args.limit)

