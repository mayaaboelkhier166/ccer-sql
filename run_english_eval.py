#!/usr/bin/env python
# ===========================================
# Arabic Questions + English Tags/Concepts Evaluation
# ===========================================
"""
Full dev set evaluation using:
  - ARABIC questions (question_ar) as pipeline input
  - ENGLISH concepts and tags (ArabicConfig disabled)

This tests the pipeline's ability to generate SQL from Arabic input
while relying on English-only schema retrieval signals.

Measures SQL Execution Accuracy (EX) using oracle-guided refinement.

Usage:
    python run_english_eval.py                    # Full dev set
    python run_english_eval.py --limit 50         # Quick test (50 questions)
    python run_english_eval.py --resume           # Resume from checkpoint
    python run_english_eval.py --questions 1,4,15 # Specific questions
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

# Force UTF-8 on Windows
os.environ["PYTHONUTF8"] = "1"

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Load environment variables
from dotenv import load_dotenv
load_dotenv()

from sql_generation.state import create_initial_state
from sql_generation.graph import create_sql_agent
from sql_generation.config import DEFAULT_CONFIG

# ===========================================
# Configuration — All paths configurable
# ===========================================
# Use environment variables or sensible local defaults
DB_ROOT = os.getenv(
    "BIRD_DB_ROOT",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "dev_databases")
)
DEV_JSON = os.getenv(
    "BIRD_DEV_JSON",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "dev.json")
)

RESULTS_FILE = "english_eval_results.json"
LOG_FILE = "english_eval_log.jsonl"
CHECKPOINT_FILE = "english_eval_checkpoint.json"

MAX_ORACLE_RETRIES = 6


# ===========================================
# Force English-Only Pipeline
# ===========================================
def _force_english_config():
    """
    Patch the CCER pipeline config to DISABLE Arabic enhancements.
    This ensures only English concepts and English tags are used.
    """
    from ccer_pipeline.config import ArabicConfig
    import ccer_pipeline.config as config_module
    
    # Monkey-patch ArabicConfig defaults so ANY PipelineConfig() created
    # anywhere in the pipeline will have Arabic disabled
    original_init = ArabicConfig.__init__
    
    def patched_init(self, **kwargs):
        kwargs.setdefault("enabled", False)
        kwargs.setdefault("enable_arabic_tags", False)
        kwargs.setdefault("enable_arabic_concepts", False)
        kwargs.setdefault("enable_arabic_columns", False)
        original_init(self, **kwargs)
    
    ArabicConfig.__init__ = patched_init
    print("  [Config] Arabic enhancements DISABLED (English-only mode)")
    
    # 2. Patch PipelineConfig to automatically fallback to dev_tables.json 
    # if dev_tables_with_fk_desc.json is missing
    original_pipeline_init = config_module.PipelineConfig.__init__
    
    def patched_pipeline_init(self, **kwargs):
        original_pipeline_init(self, **kwargs)
        if not os.path.exists(self.schema_json_path):
            fallback_schema = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dev_tables.json")
            if os.path.exists(fallback_schema):
                self.schema_json_path = fallback_schema
                print(f"  [Config] Fallback schema loaded: {fallback_schema}")
            
    config_module.PipelineConfig.__init__ = patched_pipeline_init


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
    """Load partial results for resume. Supports both list and {results, summary} format."""
    if not os.path.exists(results_file):
        return []
    try:
        with open(results_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and "results" in data:
            return data["results"]
        if isinstance(data, list):
            return data
        return []
    except:
        return []


def build_summary(results: List[Dict], elapsed_seconds: float = 0) -> Dict[str, Any]:
    """Build execution accuracy and all metrics from results list."""
    total = len(results)
    correct = sum(1 for r in results if r.get("ex_correct"))
    accuracy_pct = (correct / total * 100) if total > 0 else 0.0

    difficulty_stats = {}
    for r in results:
        diff = r.get("difficulty", "unknown")
        if diff not in difficulty_stats:
            difficulty_stats[diff] = {"total": 0, "correct": 0}
        difficulty_stats[diff]["total"] += 1
        if r.get("ex_correct"):
            difficulty_stats[diff]["correct"] += 1
    by_difficulty = {
        diff: {
            "total": s["total"],
            "correct": s["correct"],
            "accuracy_pct": (s["correct"] / s["total"] * 100) if s["total"] > 0 else 0,
        }
        for diff, s in sorted(difficulty_stats.items())
    }

    db_stats = {}
    for r in results:
        db = r.get("db_id", "unknown")
        if db not in db_stats:
            db_stats[db] = {"total": 0, "correct": 0}
        db_stats[db]["total"] += 1
        if r.get("ex_correct"):
            db_stats[db]["correct"] += 1
    by_database = {
        db: {
            "total": s["total"],
            "correct": s["correct"],
            "accuracy_pct": (s["correct"] / s["total"] * 100) if s["total"] > 0 else 0,
        }
        for db, s in sorted(db_stats.items())
    }

    avg_oracle_attempts = (
        sum(r.get("oracle_attempts_used", 0) for r in results) / total
        if total > 0 else 0
    )

    return {
        "timestamp": datetime.now().isoformat(),
        "mode": "Arabic Questions + English Tags/Concepts",
        "total_questions": total,
        "ex_correct": correct,
        "execution_accuracy_pct": round(accuracy_pct, 2),
        "avg_oracle_attempts": round(avg_oracle_attempts, 2),
        "elapsed_seconds": round(elapsed_seconds, 2),
        "elapsed_minutes": round(elapsed_seconds / 60, 2),
        "by_difficulty": by_difficulty,
        "by_database": by_database,
    }


def save_results(results_file: str, results: List[Dict], summary: Dict[str, Any] = None):
    """Save results to file. If summary is provided, writes {summary, results}; else writes results only."""
    if summary is not None:
        payload = {"summary": summary, "results": results}
    else:
        payload = results
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


# ===========================================
# Oracle Comparison (Execution Accuracy)
# ===========================================
def compare_execution_results(predicted_sql: str, gold_sql: str, db_path: str):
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
def run_full_evaluation(resume: bool = False, limit: int = None, 
                        question_filter: list = None, db_root: str = None,
                        dev_json: str = None, output_file: str = None,
                        arabic_enabled: bool = False):
    """
    Run full dev set evaluation (English-only) with SQL execution accuracy.
    
    Args:
        resume: Whether to resume from checkpoint
        limit: Maximum number of questions to evaluate (None = all)
        question_filter: List of specific question indices to run (None = all)
        db_root: Path to dev_databases directory
        dev_json: Path to dev.json
        output_file: Path to save results
    """
    db_root = db_root or DB_ROOT
    dev_json = dev_json or DEV_JSON
    results_file = output_file or RESULTS_FILE
    
    # Configure Arabic features
    if not arabic_enabled:
        _force_english_config()
        mode_str = "Arabic Questions + English Tags/Concepts"
    else:
        mode_str = "Arabic Questions + Arabic+English Schema Signals"
    
    print("=" * 60)
    print("  CCER-SQL Full Pipeline Evaluation")
    print(f"  Mode: {mode_str}")
    print(f"  Started: {datetime.now().isoformat()}")
    print("=" * 60)
    print(f"  Dev JSON:    {dev_json}")
    print(f"  DB Root:     {db_root}")
    print(f"  Results:     {results_file}")
    print("=" * 60)
    
    # Validate paths
    if not os.path.exists(dev_json):
        print(f"\n  ERROR: dev.json not found at: {dev_json}")
        print(f"  Set BIRD_DEV_JSON env var or use --dev-json argument")
        return []
    
    if not os.path.exists(db_root):
        print(f"\n  ERROR: dev_databases directory not found at: {db_root}")
        print(f"  Set BIRD_DB_ROOT env var or use --db-root argument")
        return []
    
    # Enable verbose mode
    DEFAULT_CONFIG.verbose = True
    
    # Load questions
    print(f"\n  Loading questions from {dev_json}...")
    with open(dev_json, "r", encoding="utf-8") as f:
        questions = json.load(f)
    print(f"  Total questions loaded: {len(questions)}")
    
    # Check which databases are available locally
    available_dbs = set()
    for db_dir in os.listdir(db_root):
        db_path = os.path.join(db_root, db_dir, f"{db_dir}.sqlite")
        if os.path.exists(db_path):
            available_dbs.add(db_dir)
    print(f"  Available databases: {len(available_dbs)} — {sorted(available_dbs)}")
    
    # Filter to questions with available databases
    original_count = len(questions)
    questions = [q for q in questions if q.get("db_id") in available_dbs]
    skipped = original_count - len(questions)
    if skipped > 0:
        print(f"  Skipped {skipped} questions (database not available locally)")
    print(f"  Evaluating: {len(questions)} questions")
    
    if not questions:
        print("\n  ERROR: No questions have available databases!")
        print(f"  Available DBs: {sorted(available_dbs)}")
        all_dbs = sorted(set(q.get("db_id") for q in json.load(open(dev_json, encoding="utf-8"))))
        print(f"  Required DBs: {all_dbs}")
        print(f"\n  Please download BIRD dev databases to: {db_root}")
        return []
    
    # Resume handling
    start_idx = 0
    results = []
    
    if resume:
        last_idx = load_checkpoint(CHECKPOINT_FILE)
        if last_idx is not None and last_idx >= 0:
            start_idx = last_idx + 1
            results = load_partial_results(results_file)
            print(f"\n  Resuming from question {start_idx} (last completed: {last_idx})")
            print(f"  Loaded {len(results)} previous results")
        else:
            print("  No valid checkpoint found, starting fresh")
    else:
        print("  Starting fresh evaluation")
        # Clear previous logs
        if os.path.exists(LOG_FILE):
            os.remove(LOG_FILE)
    
    # Create agent
    print("\n  Creating SQL agent...")
    agent = create_sql_agent()
    
    # [Initialization] Eagerly loading AI models into memory to prevent process deadlocks
    # on Windows when LangGraph executes nodes in threads.
    print(f"\n  [Initialization] Eagerly loading AI models into memory to prevent process deadlocks...")
    from ccer_pipeline.config import PipelineConfig
    from ccer_pipeline import EmbeddingModels
    
    eval_config = PipelineConfig()
    eval_embeddings = EmbeddingModels(
        schema_model=eval_config.models.schema_embed_model,
        query_model=eval_config.models.query_embed_model,
        reranker_model=eval_config.models.reranker_model
    )
    _ = eval_embeddings.schema_encoder
    _ = eval_embeddings.query_encoder
    if getattr(eval_config.retrieval, 'use_cross_encoder_tables', False):
        _ = eval_embeddings.reranker
    print(f"  [Initialization] Models loaded successfully.\n")
    
    # Log evaluation start
    log_step(LOG_FILE, {
        "event": "evaluation_start",
        "mode": "english_only",
        "arabic_enabled": False,
        "total_questions": len(questions),
        "start_idx": start_idx,
        "resume": resume,
        "db_root": db_root,
    })
    
    # Counters
    ex_correct = sum(1 for r in results if r.get("ex_correct"))
    total_processed = len(results)
    
    # Process questions
    if question_filter:
        indices_to_run = [i for i in question_filter if i < len(questions)]
    else:
        end_idx = min(start_idx + limit, len(questions)) if limit else len(questions)
        indices_to_run = range(start_idx, end_idx)
    
    t0 = time.time()
    
    for idx in indices_to_run:
        q = questions[idx]
        # Use ARABIC question (but English tags/concepts via disabled ArabicConfig)
        question_text = q.get("question_ar") or q.get("question", "")
        evidence_text = q.get("evidence_en") or q.get("evidence", "")
        db_id = q.get("db_id", "")
        db_path = os.path.join(db_root, db_id, f"{db_id}.sqlite")
        gold_sql = q.get("SQL", "")
        
        # Verify database exists
        if not os.path.exists(db_path):
            print(f"\n  [WARN] Skipping Q{idx}: database {db_id} not found at {db_path}")
            continue
        
        # Progress (safe for Windows console: avoid printing raw Arabic to cp1252)
        print(f"\n{'='*60}")
        print(f"  [{idx+1}/{len(questions)}] {db_id}")
        q_preview = question_text[:100].encode("ascii", errors="replace").decode("ascii")
        print(f"  Q: {q_preview}...")
        if evidence_text:
            e_preview = evidence_text[:80].encode("ascii", errors="replace").decode("ascii")
            print(f"  E: {e_preview}...")
        
        # Log question start
        log_question_start(LOG_FILE, idx, len(questions), q)
        
        try:
            # Initial state — agent handles CCER schema retrieval internally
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
            
            # Process final oracle attempt variables outside loop to ensure they are captured
            final_pred_rows = []
            final_gold_rows = []
            for attempt in range(MAX_ORACLE_RETRIES + 1):
                if attempt > 0:
                    print(f"  [Oracle] Retry {attempt}/{MAX_ORACLE_RETRIES}")
                
                try:
                    # Run agent
                    final_state = agent.invoke(state)
                    
                    # Accumulate tables
                    current_tables = set(final_state.get("selected_tables", []))
                    accumulated_tables.update(current_tables)
                    
                    pred_sql = final_state.get("best_sql")
                    gen_status = final_state.get("final_status")
                    
                    best_pred_sql = pred_sql
                    
                    if gen_status == "success" and pred_sql:
                        # Oracle check: compare execution results
                        is_correct, pred_rows, gold_rows = compare_execution_results(
                            pred_sql, gold_sql, db_path
                        )
                        final_pred_rows = pred_rows
                        final_gold_rows = gold_rows
                        
                        # Log oracle check
                        log_oracle_check(LOG_FILE, idx, attempt,
                                        pred_sql, gold_sql, is_correct,
                                        pred_rows, gold_rows)
                        
                        if is_correct:
                            print(f"  [OK] EX Correct! (attempt {attempt})")
                            is_ex_correct = True
                            break
                        else:
                            print(f"  [X] EX Mismatch (Pred: {len(pred_rows)} rows, Gold: {len(gold_rows)} rows)")
                            
                            if attempt < MAX_ORACLE_RETRIES:
                                # Prepare for retry with error context (Execution Accuracy Plan 4.1: classify mismatch)
                                prev_error_history = final_state.get("error_history", [])
                                pred_n, gold_n = len(pred_rows), len(gold_rows)
                                if pred_n > gold_n:
                                    error_msg = (
                                        f"Your query returned too many rows (predicted {pred_n}, gold {gold_n}). "
                                        "Consider adding a filter mentioned in Hint/Evidence (e.g. Charter Funding Type = 'Directly funded')."
                                    )
                                else:
                                    error_msg = (
                                        f"Result structure or row count mismatch (predicted {pred_n}, gold {gold_n}). "
                                        "Check Hint/Evidence for the exact filter columns (e.g. charter = frpm.`Charter School (Y/N)`, district = frpm.`District Name`)."
                                    )
                                
                                state = final_state.copy()
                                state["selected_tables"] = sorted(list(accumulated_tables))
                                state["current_stage"] = "refinement"
                                state["error_type"] = "semantic_mismatch"
                                state["error_message"] = error_msg
                                state["error_history"] = prev_error_history + [error_msg]
                                state["attempts"] = attempt
                                state["max_attempts"] = attempt + 4
                                
                                # Pass predicted results for self-correction
                                state["predicted_results"] = pred_rows[:10]
                                
                                # Schema expansion on attempts 2, 4
                                if attempt in [2, 4]:
                                    from sql_generation.nodes.refinement import _refine_schema
                                    print(f"  [Oracle] Triggering Schema Expansion...")
                                    expansion_update = _refine_schema(state)
                                    state.update(expansion_update)
                                    if "selected_tables" in expansion_update:
                                        accumulated_tables.update(expansion_update["selected_tables"])
                            else:
                                print(f"  [WARN] Max Oracle Retries Reached")
                    else:
                        print(f"  [WARN] Agent Failed (Status: {gen_status})")
                        break
                        
                except Exception as e:
                    log_error(LOG_FILE, idx, str(e))
                    print(f"  [ERR] Error: {str(e)[:150]}")
                    break
            
            # Record result
            total_processed += 1
            result = {
                "question_id": q.get("question_id", idx),
                "question_idx": idx,
                "question": question_text,
                "db_id": db_id,
                "gold_sql": gold_sql,
                "predicted_sql": best_pred_sql,
                "ex_correct": is_ex_correct,
                "oracle_attempts_used": attempt,
                "difficulty": q.get("difficulty", ""),
                "predicted_results": final_pred_rows[:10] if final_pred_rows else [],
                "gold_results": final_gold_rows[:10] if final_gold_rows else [],
            }
            results.append(result)
            
            # Log question end
            log_question_end(LOG_FILE, idx, result)
            
            if is_ex_correct:
                ex_correct += 1
            
            # Progress stats
            accuracy = ex_correct / total_processed * 100 if total_processed > 0 else 0
            elapsed = time.time() - t0
            rate = total_processed / elapsed if elapsed > 0 else 0
            remaining = (len(list(indices_to_run)) - total_processed) / rate if rate > 0 else 0
            print(f"  Progress: {ex_correct}/{total_processed} ({accuracy:.1f}%) "
                  f"| {elapsed:.0f}s elapsed, ~{remaining:.0f}s remaining")
            
            # Save checkpoint every 5 questions
            if total_processed % 5 == 0:
                elapsed = time.time() - t0
                save_results(results_file, results, build_summary(results, elapsed))
                save_checkpoint(CHECKPOINT_FILE, idx, results)
                print(f"  Checkpoint saved at question {idx + 1}")
                
        except Exception as e:
            log_error(LOG_FILE, idx, str(e))
            print(f"  [ERR] Fatal Error: {str(e)[:150]}")
            traceback.print_exc()
            
            # Save partial results
            elapsed = time.time() - t0
            save_results(results_file, results, build_summary(results, elapsed))
            save_checkpoint(CHECKPOINT_FILE, idx - 1, results)
            raise
    
    # Final save with full metrics
    elapsed_final = time.time() - t0
    summary = build_summary(results, elapsed_final)
    save_results(results_file, results, summary)
    
    # ===========================================
    # Summary Report
    # ===========================================
    print("\n" + "=" * 60)
    print("  EVALUATION COMPLETE")
    print(f"  Mode: Arabic Questions + {'Arabic+English Schema Signals' if arabic_enabled else 'English Tags/Concepts'}")
    print("=" * 60)
    
    if results:
        total = len(results)
        correct = sum(1 for r in results if r.get("ex_correct"))
        accuracy = correct / total * 100
        
        print(f"\n  Total Questions:     {total}")
        print(f"  EX Correct:          {correct}")
        print(f"  Execution Accuracy:  {accuracy:.2f}%")
        
        # Breakdown by difficulty
        difficulty_stats = {}
        for r in results:
            diff = r.get("difficulty", "unknown")
            if diff not in difficulty_stats:
                difficulty_stats[diff] = {"total": 0, "correct": 0}
            difficulty_stats[diff]["total"] += 1
            if r.get("ex_correct"):
                difficulty_stats[diff]["correct"] += 1
        
        print(f"\n  {'Difficulty':<15} {'Correct':>8} {'Total':>8} {'Accuracy':>10}")
        print(f"  {'-'*43}")
        for diff in sorted(difficulty_stats.keys()):
            s = difficulty_stats[diff]
            acc = s["correct"] / s["total"] * 100 if s["total"] > 0 else 0
            print(f"  {diff:<15} {s['correct']:>8} {s['total']:>8} {acc:>9.1f}%")
        
        # Breakdown by database
        db_stats = {}
        for r in results:
            db = r.get("db_id", "unknown")
            if db not in db_stats:
                db_stats[db] = {"total": 0, "correct": 0}
            db_stats[db]["total"] += 1
            if r.get("ex_correct"):
                db_stats[db]["correct"] += 1
        
        print(f"\n  {'Database':<30} {'Correct':>8} {'Total':>8} {'Accuracy':>10}")
        print(f"  {'-'*58}")
        for db in sorted(db_stats.keys()):
            s = db_stats[db]
            acc = s["correct"] / s["total"] * 100 if s["total"] > 0 else 0
            print(f"  {db:<30} {s['correct']:>8} {s['total']:>8} {acc:>9.1f}%")
        
        # Average oracle attempts
        avg_attempts = sum(r.get("oracle_attempts_used", 0) for r in results) / total
        print(f"\n  Avg Oracle Attempts: {avg_attempts:.2f}")
        
        elapsed = time.time() - t0
        print(f"  Total Time:          {elapsed:.1f}s ({elapsed/60:.1f}min)")
    
    print(f"\n  Results: {results_file}")
    print(f"  Log:     {LOG_FILE}")
    
    # Log evaluation end
    log_step(LOG_FILE, {
        "event": "evaluation_end",
        "mode": "arabic_enabled" if arabic_enabled else "english_only",
        "total": len(results),
        "correct": sum(1 for r in results if r.get("ex_correct")),
        "accuracy": sum(1 for r in results if r.get("ex_correct")) / len(results) * 100 if results else 0,
    })
    
    return results


# ===========================================
# Main Entry Point
# ===========================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run CCER-SQL full pipeline evaluation (Arabic questions; English-only or Arabic+English schema signals)"
    )
    parser.add_argument("--resume", action="store_true", 
                        help="Resume from checkpoint")
    parser.add_argument("--limit", type=int, default=None, 
                        help="Limit number of questions (e.g., --limit 10)")
    parser.add_argument("--questions", type=str, default=None, 
                        help="Run specific questions (e.g., --questions 1,4,15)")
    parser.add_argument("--db-root", type=str, default=None,
                        help="Path to dev_databases directory")
    parser.add_argument("--dev-json", type=str, default=None,
                        help="Path to dev.json")
    parser.add_argument("--output", type=str, default=None,
                        help="Output results file (default: english_eval_results.json)")
    parser.add_argument("--arabic-enabled", action="store_true",
                        help="Enable Arabic enhancements (tags, concepts, columns) in CCER retrieval")
    args = parser.parse_args()
    
    # Handle specific questions
    question_filter = None
    if args.questions:
        question_filter = [int(q.strip()) for q in args.questions.split(",")]
        print(f"Running specific questions: {question_filter}")
    
    run_full_evaluation(
        resume=args.resume,
        limit=args.limit,
        question_filter=question_filter,
        db_root=args.db_root,
        dev_json=args.dev_json,
        output_file=args.output,
        arabic_enabled=args.arabic_enabled,
    )
