# ===========================================
# SQL Execution Node
# ===========================================
"""
Executes SQL candidates against SQLite database.
Captures results and errors for each candidate.
"""

import sqlite3
import re
from typing import Dict, Any, List, Optional, Tuple

from sql_generation.state import SQLAgentState, CandidateResult


def execution_node(state: SQLAgentState) -> Dict[str, Any]:
    """
    Execute all SQL candidates and collect results.
    
    This node:
    1. Executes each SQL candidate against the database
    2. Captures success/failure, results, and errors
    3. Classifies errors for routing decisions
    
    Args:
        state: Current agent state with SQL candidates
        
    Returns:
        State updates with execution results
    """
    db_path = state["db_path"]
    candidates = state.get("sql_candidates", [])
    
    results: List[CandidateResult] = []
    
    for sql in candidates:
        result = _execute_single(sql, db_path)
        results.append(result)
    
    # Check if all failed
    all_failed = all(not r["success"] for r in results)
    
    if all_failed and results:
        # Analyze first error for routing
        first_error = results[0]["error"] or ""
        error_type, missing = _classify_error(first_error)
        
        # Append to error history
        prev_errors = state.get("error_history", [])
        new_errors = prev_errors + [f"Error Type: {error_type}, Message: {first_error}"]
        
        return {
            "candidate_results": results,
            "error_type": error_type,
            "error_message": first_error,
            "missing_element": missing,
            "current_stage": "refinement",
            "error_history": new_errors,
        }
    
    return {
        "candidate_results": results,
        "current_stage": "ranking",
    }


def _execute_single(sql: str, db_path: str, timeout_seconds: int = 30) -> CandidateResult:
    """Execute a single SQL query with timeout protection."""
    import time
    
    try:
        conn = sqlite3.connect(db_path)
        
        # Set a progress handler that checks elapsed time
        # The handler is called every N SQLite VM instructions
        start_time = time.monotonic()
        
        def _check_timeout():
            if time.monotonic() - start_time > timeout_seconds:
                return 1  # Non-zero to interrupt
            return 0
        
        conn.set_progress_handler(_check_timeout, 1000)
        
        cursor = conn.cursor()
        cursor.execute(sql)
        rows = cursor.fetchall()
        conn.close()
        
        return CandidateResult(
            sql=sql,
            success=True,
            rows=rows,
            row_count=len(rows),
            error=None,
        )
        
    except Exception as e:
        error_msg = str(e)
        if "interrupt" in error_msg.lower():
            error_msg = f"Query timed out after {timeout_seconds}s (likely cartesian product or full scan)"
        return CandidateResult(
            sql=sql,
            success=False,
            rows=None,
            row_count=0,
            error=error_msg,
        )


def _classify_error(error: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Classify SQL error and extract missing element.
    
    Returns:
        Tuple of (error_type, missing_element)
    """
    error_lower = error.lower()
    
    # Table missing
    if "no such table" in error_lower:
        match = re.search(r"no such table:\s*(\w+)", error_lower)
        if match:
            return "table_missing", match.group(1)
        return "table_missing", None
    
    # Column missing
    if "no such column" in error_lower:
        match = re.search(r"no such column:\s*(?:\w+\.)?(\w+)", error_lower)
        if match:
            return "column_missing", match.group(1)
        return "column_missing", None
    
    # Syntax error
    if "syntax error" in error_lower or "near" in error_lower:
        return "syntax_error", None
    
    # Ambiguous column
    if "ambiguous" in error_lower:
        return "syntax_error", None
    
    return "other", None
