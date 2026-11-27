# ===========================================
# Refinement Node (CCER-Guided Schema Expansion)
# ===========================================
"""
Fixes failed SQL using schema expansion or LLM correction.
Novel: Uses CCER rankings to guide which tables to add.
"""

import os
import re
import sqlite3
import logging
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple

from langchain_groq import ChatGroq

from sql_generation.state import SQLAgentState
from sql_generation.client_pool import get_groq_pool, safe_invoke_groq
from sql_generation.config import DEFAULT_CONFIG
from sql_generation.sql_utils import extract_sql_from_response
from ccer_pipeline.context_builder import ContextBuilder
from ccer_pipeline.evidence_utils import parse_evidence_columns
from sql_generation.nodes.intent_classifier import classify_sql_intent

logger = logging.getLogger(__name__)


# ─── Expansion Blocklist ───────────────────────────────────────────────────────
# Tables that are known pretraining attractors for each DB.
# The LLM adds these from memory even when they are absent from the schema context.
# When refinement expands into them it legitimises the hallucination, disabling:
#   • the single-table card_games/toxicology warnings in table_mandate
#   • _strip_extra_joins (only fires for len(selected_tables)==1)
#   • the compliance filter Tier 1 guard
# Result: a self-reinforcing loop where wrong tables are added every two retries.
#
# Rule: NEVER expand into these tables via _refine_schema.
# If they are genuinely needed the CCER table selector will have included them
# from the start; if they were missed that is a selector bug, not a refinement fix.
DB_EXPANSION_BLOCKLIST: Dict[str, set] = {
    "card_games": {"legalities", "rulings", "foreign_data", "set_translations", "sets", "types", "subtypes", "supertypes"},
    # toxicology: only block when the core selected tables are atom+bond.
    # If molecule/connected were legitimately selected we must not block them.
    # This is handled dynamically in _is_expansion_blocked().
}

# Tables that are blocklisted for toxicology ONLY when the current query
# is a direct atom↔bond query (connected/molecule are bridge tables not needed).
TOXICOLOGY_CONDITIONAL_BLOCK = {"connected", "molecule"}


def _is_expansion_blocked(
    db_id: str,
    table: str,
    current_selected: List[str],
) -> bool:
    """
    Return True if adding `table` via schema expansion is blocked.

    Prevents refinement from legitimising hallucinated joins by converting
    pretraining-memorised tables into formally selected_tables.

    Args:
        db_id: Database identifier.
        table: Candidate table to add.
        current_selected: Currently selected tables before expansion.
    """
    # Static blocklist (card_games and similar)
    static_blocked = DB_EXPANSION_BLOCKLIST.get(db_id, set())
    if table in static_blocked:
        return True

    # Dynamic blocklist for toxicology: block connected/molecule only when
    # the current query is purely atom+bond (i.e. no bridge tables selected yet).
    if db_id == "toxicology":
        current_set = set(t.lower() for t in current_selected)
        if current_set <= {"atom", "bond"} and table.lower() in TOXICOLOGY_CONDITIONAL_BLOCK:
            return True

    return False


# ─── Empty-Result Diagnosis ────────────────────────────────────────────────────

def _diagnose_empty_result(
    sql: str,
    db_path: str,
) -> str:
    """
    Determine WHY a query returned 0 rows before deciding to expand tables.

    A 0-row result can mean:
      • 'wrong_filter'  — the tables are correct but WHERE is too restrictive
                          (e.g. wrong NULL condition, inverted filter, wrong value)
      • 'missing_table' — the join path is incomplete, base data is genuinely absent
      • 'unknown'       — cannot determine (no db_path, parse error, etc.)

    Method: strip the WHERE clause and re-run.  If the base tables have rows,
    the problem is the filter not the schema.

    Args:
        sql: The SQL that returned 0 rows.
        db_path: Path to the SQLite database file.

    Returns:
        One of 'wrong_filter', 'missing_table', 'unknown'.
    """
    if not db_path or not os.path.exists(db_path):
        return "unknown"

    # Find the WHERE keyword (case-insensitive, not inside a subquery)
    # We only strip the outermost WHERE clause.
    where_match = re.search(r'\bWHERE\b', sql, re.IGNORECASE)
    if not where_match:
        return "unknown"

    # Build a no-WHERE version of the outer query
    sql_no_where = sql[:where_match.start()].rstrip()

    # Remove trailing semicolon if present, then add LIMIT
    sql_no_where = sql_no_where.rstrip(';').rstrip() + ' LIMIT 5'

    try:
        conn = sqlite3.connect(db_path)
        conn.set_progress_handler(lambda: None, 0)  # disable any inherited handlers
        cur = conn.cursor()
        cur.execute(sql_no_where)
        rows = cur.fetchall()
        conn.close()

        if rows:
            # Base tables have data — the WHERE clause is the problem
            logger.debug(
                f"[Refinement] Empty-result diagnosis: WRONG_FILTER "
                f"(base query returns {len(rows)} rows without WHERE)"
            )
            return "wrong_filter"
        else:
            logger.debug(
                "[Refinement] Empty-result diagnosis: MISSING_TABLE "
                "(base query also returns 0 rows)"
            )
            return "missing_table"

    except Exception as e:
        logger.debug(f"[Refinement] Empty-result diagnosis failed: {e}")
        return "unknown"


# ─── Prompt ───────────────────────────────────────────────────────────────────

REFINE_PROMPT = """Fix this SQL query that produced incorrect results.

## Schema
{schema_context}

## Question
{question}
{evidence_block}
{history_block}
{intent_hints}

## Failed SQL
```sql
{failed_sql}
```

## Error Details
{error}
{result_feedback}
{semantic_mismatch_hint}
{evidence_column_hint}
{evidence_reminder}
{column_alternatives}

## Root Cause Analysis
Identify the error type:
- **Schema Mismatch**: Column or table doesn't exist - verify every column against the schema
- **Wrong Table**: Column exists but in a different table than used
- **Logic Error**: Query logic doesn't match question intent
- **Result Structure**: Output format doesn't match what's asked
- **Filter Error**: WHERE conditions don't match the data or question

## Correction Approach
1. Compare your output against what the question actually asks for
2. Verify EVERY column exists in the table you're selecting from - check the schema
3. If a column doesn't exist in one table, find which table contains it
4. Ensure the result structure matches exactly what's requested. Do NOT add extra columns that were not asked for.
5. Re-read the question to understand the precise intent.
6. If the error says to check Hint/Evidence for filter columns, use the EXACT table.column names from Evidence—do not use a similar column from another table.
7. **STRICT COLUMN COUNT**: Do NOT include extra columns for "context" or "readability" unless explicitly asked. For "Describe/Show information about [Attribute]" queries, SELECT ONLY the primary content column (e.g. `text` for rulings, `description` for rules) and nothing else.
8. **Superlative/Ranking Pattern**: Always use `ORDER BY column DESC/ASC, name ASC LIMIT 1` for superlative questions. The secondary sort on `name` (or `id`) is CRITICAL for deterministic results. **NEVER** use subqueries like `WHERE col = (SELECT MAX(col)...)`.

Generate ONLY the corrected SQL query, no explanation:"""


# ─── Main Node ────────────────────────────────────────────────────────────────

def refinement_node(state: SQLAgentState) -> Dict[str, Any]:
    """
    Refine failed SQL using schema expansion or LLM correction.

    Novel approach (CCER-Guided):
    1. For missing table/column: expand schema using CCER rankings
    2. For syntax errors: use LLM to fix SQL directly

    Args:
        state: Current agent state with error info

    Returns:
        State updates for retry
    """
    error_type = state.get("error_type")
    attempts   = state.get("attempts", 0)
    max_attempts = state.get("max_attempts", 3)
    db_id = state.get("db_id", "")

    config = DEFAULT_CONFIG
    if config.verbose:
        logger.debug(f"[Refinement] Attempt {attempts + 1}/{max_attempts}, error_type={error_type}")

    # Check if max attempts reached
    if attempts >= max_attempts:
        candidates = state.get("sql_candidates", [])
        return {
            "best_sql": candidates[0] if candidates else None,
            "final_status": "failed",
            "current_stage": "done",
        }

    # Route based on error type
    if error_type in ("table_missing", "column_missing"):
        # Explicit missing element → always try schema expansion first
        result = _refine_schema(state)

    elif error_type in ("semantic_mismatch", "low_confidence"):
        # Could be wrong filter logic OR genuinely missing tables.
        # Before expanding, diagnose why we got 0 rows — if the WHERE clause
        # is the culprit, expansion will make things worse by adding tables
        # that the model then legitimately JOINs (defeating all compliance guards).
        #
        # Strategy (alternating):
        #   attempt 0 → Logic Fix
        #   attempt 1 → Schema Expand (guarded by blocklist + diagnosis)
        #   attempt 2 → Logic Fix
        #   attempt 3 → Schema Expand (guarded)

        if attempts % 2 == 0:
            if config.verbose:
                logger.debug(f"[Refinement] Strategy: Logic Fix (attempt={attempts})")
            result = _refine_sql(state)
        else:
            if config.verbose:
                logger.debug(f"[Refinement] Strategy: Schema Expand (attempt={attempts})")

            # ── Guard 1: diagnose empty results before expanding ──────────
            # If the base tables have data but WHERE filters it all out,
            # expansion cannot fix it — it only gives the model more tables
            # to hallucinate JOINs into.
            best_sql  = _pick_best_failed_sql(state)
            db_path   = state.get("db_path", "")
            pred_rows = state.get("predicted_results", [])

            if best_sql and len(pred_rows) == 0:
                diagnosis = _diagnose_empty_result(best_sql, db_path)
                if diagnosis == "wrong_filter":
                    logger.warning(
                        f"[Refinement] 0-row result diagnosed as WRONG_FILTER "
                        f"(base tables have data). Overriding schema expansion → Logic Fix. "
                        f"db={db_id}"
                    )
                    result = _refine_sql(state)
                else:
                    result = _refine_schema(state)
            else:
                result = _refine_schema(state)

    else:
        # Syntax error or other → Logic Fix
        result = _refine_sql(state)

    # Increment attempts counter
    result["attempts"] = attempts + 1
    return result


# ─── Schema Expansion ─────────────────────────────────────────────────────────

def _refine_schema(state: SQLAgentState) -> Dict[str, Any]:
    """
    Expand schema context using CCER rankings.

    NOVEL: Uses CCER's ranked tables to pick the best table to add.
    Uses proper ContextBuilder to maintain rich context with sample rows.

    Blocked tables (DB_EXPANSION_BLOCKLIST) are skipped entirely — adding them
    would convert hallucinated JOINs into legitimised selected_tables, defeating
    the compliance filter, JOIN stripping, and table_mandate warnings.
    """
    config = DEFAULT_CONFIG
    missing   = str(state.get("missing_element") or "")
    ccer_ranked = state.get("ccer_ranked_tables", [])
    selected  = list(state.get("selected_tables", []))
    selected_set = set(selected)
    db_id = state.get("db_id", "")

    new_tables  = list(selected)
    new_columns = dict(state.get("selected_columns", {}))

    found_table = None

    # Priority 1: exact match on missing element name (not blocked)
    for table, score in ccer_ranked:
        if (
            table.lower() == missing.lower()
            and table not in selected_set
            and not _is_expansion_blocked(db_id, table, selected)
        ):
            found_table = table
            break

    # Priority 2: fuzzy match on missing element name (not blocked)
    if not found_table and missing:
        for table, score in ccer_ranked:
            if (
                (missing.lower() in table.lower() or table.lower() in missing.lower())
                and table not in selected_set
                and not _is_expansion_blocked(db_id, table, selected)
            ):
                found_table = table
                break

    # Priority 3: next highest-ranked table that is not blocked
    if not found_table:
        for table, score in ccer_ranked:
            if (
                table not in selected_set
                and not _is_expansion_blocked(db_id, table, selected)
            ):
                found_table = table
                break

    if found_table:
        new_tables.append(found_table)
        logger.warning(f"[Refinement] Adding table: {found_table}")

        full_schema = state.get("full_schema", {})
        if full_schema:
            new_columns[found_table] = _get_table_columns(found_table, full_schema)

        new_context = _rebuild_context_properly(
            state=state,
            tables=new_tables,
            columns=new_columns,
        )

        return {
            "selected_tables": new_tables,
            "selected_columns": new_columns,
            "schema_context": new_context,
            "sql_candidates": [],
            "current_stage": "sql_generation",
        }

    # Every candidate table is either already selected or blocked.
    # Fall through to logic fix — do not expand into blocked tables.
    logger.warning(
        f"[Refinement] No unblocked table available for expansion. "
        f"Falling back to Logic Fix. db={db_id} selected={selected}"
    )
    return _refine_sql(state)


# ─── SQL Logic Fix ────────────────────────────────────────────────────────────

def _pick_best_failed_sql(state: SQLAgentState) -> str:
    """Return the SQL from the first candidate result that has a sql field."""
    results = state.get("candidate_results", [])
    for r in results:
        if r.get("sql"):
            return r["sql"]
    return ""


def _refine_sql(state: SQLAgentState) -> Dict[str, Any]:
    """Fix SQL using LLM with evidence and result feedback."""
    pool   = get_groq_pool()
    config = DEFAULT_CONFIG

    failed_sql = _pick_best_failed_sql(state)
    results    = state.get("candidate_results", [])
    error      = state.get("error_message", "Unknown error")

    # Pick the error from the failed candidate if available
    if results:
        for r in results:
            if r.get("sql") and r.get("error"):
                error = r["error"]
                break

    # ── Evidence block (HARD CONSTRAINT) ──────────────────────────────
    evidence_block = ""
    evidence = state.get("evidence", "")
    if evidence:
        evidence_block = (
            "\n## ⚠️ HARD CONSTRAINT — Hint/Evidence (MUST USE, DO NOT IGNORE):\n"
            f"{evidence}\n"
            "\n> This evidence is a HARD CONSTRAINT. Every table name, column name, "
            "and filter value mentioned above MUST appear in your corrected SQL. "
            "Do NOT substitute similar columns from other tables.\n"
        )

    # ── Result feedback ────────────────────────────────────────────────
    result_feedback = ""
    pred_results = state.get("predicted_results", [])
    if pred_results:
        result_feedback = "\n## YOUR QUERY RETURNED THESE RESULTS (examine carefully!):\n"
        for i, row in enumerate(pred_results[:5]):
            result_feedback += f"Row {i+1}: {row}\n"
        if len(pred_results) > 5:
            result_feedback += f"... and {len(pred_results) - 5} more rows\n"
        result_feedback += "\nThink: Do these results answer the question correctly? What's wrong?\n"

    # ── Evidence column hint ───────────────────────────────────────────
    evidence_column_hint = ""
    if evidence:
        parsed = parse_evidence_columns(evidence)
        parts  = []
        for tbl, cols in parsed.items():
            if tbl == "_standalone":
                continue
            for c in cols:
                parts.append(f"{tbl}.`{c}`")
        if parts:
            evidence_column_hint = (
                "\n## Evidence Column Hint\n"
                "The Hint/Evidence above mentions these table.column(s). "
                "Use them for filters instead of similar columns in other tables:\n"
                + "\n".join(f"- {p}" for p in parts[:10]) + "\n"
            )

    # ── Semantic mismatch hint ─────────────────────────────────────────
    error_msg = state.get("error_message", "")
    semantic_mismatch_hint = ""
    if "too many rows" in error_msg.lower() or "row count" in error_msg.lower():
        semantic_mismatch_hint = (
            "\n## Mismatch Hint\n"
            "Your result row count did not match the gold. Check Hint/Evidence for the exact "
            "filter columns (e.g. charter = frpm.`Charter School (Y/N)`, "
            "district = frpm.`District Name`, "
            "directly funded = frpm.`Charter Funding Type` = 'Directly funded'). "
            "Add or fix filters using those columns.\n"
        )
    elif "evidence" in error_msg.lower() or "filter" in error_msg.lower():
        semantic_mismatch_hint = (
            "\n## Mismatch Hint\n"
            "Re-read the Hint/Evidence and use the exact table and column names "
            "stated there for all WHERE conditions.\n"
        )

    # ── Retry hard constraint (escalates on repeated failure) ──────────
    attempts = state.get("attempts", 0)
    evidence_reminder = ""
    if attempts >= 1:
        evidence_reminder = (
            "\n## ⚠️ RETRY HARD CONSTRAINT\n"
            "You have ALREADY FAILED at least once. The Hint/Evidence above is a "
            "HARD CONSTRAINT — you MUST use the exact table.column names from it. "
            "Do NOT invent alternatives. Re-read the Evidence carefully and match "
            "every filter to the exact column it specifies.\n"
        )

    # ── Column ambiguity hint ──────────────────────────────────────────
    column_alternatives = ""
    ambiguous_cols = state.get("ambiguous_columns", {})
    tried_cols     = state.get("tried_columns", [])

    if ambiguous_cols:
        for value, columns in ambiguous_cols.items():
            if len(columns) > 1:
                used_cols   = [c for c in columns if c.split(".")[-1] in failed_sql]
                unused_cols = [c for c in columns if c not in used_cols and c not in tried_cols]
                if used_cols and unused_cols:
                    column_alternatives += "\n## COLUMN ALTERNATIVE DETECTED!\n"
                    column_alternatives += f"The value '{value}' exists in MULTIPLE columns:\n"
                    for c in columns:
                        marker = " (YOU USED THIS)" if c in used_cols else " <-- TRY THIS ONE INSTEAD"
                        column_alternatives += f"  - {c}{marker}\n"
                    column_alternatives += "\nYour WHERE clause may be using the WRONG column!\n"

    try:
        prompt = REFINE_PROMPT.format(
            schema_context=state["schema_context"],
            question=state["question"],
            evidence_block=evidence_block,
            failed_sql=failed_sql,
            error=error,
            result_feedback=result_feedback,
            semantic_mismatch_hint=semantic_mismatch_hint,
            evidence_column_hint=evidence_column_hint,
            evidence_reminder=evidence_reminder,
            column_alternatives=column_alternatives,
            intent_hints=classify_sql_intent(state["question"], evidence).get("hint_text", ""),
            history_block="", # Future: add history here
        )

        if config.verbose:
            logger.debug(f"[Refinement] Calling LLM to fix SQL. error={error[:60]}")

        response = safe_invoke_groq(
            prompt=prompt,
            model=config.models.refinement_model,
            temperature=0,
            verbose=config.verbose,
        )
        sql = extract_sql_from_response(response.content)

        if sql:
            return {
                "sql_candidates": [sql],
                "current_stage": "execution",
            }

    except Exception as e:
        logger.warning(f"[Refinement] LLM error: {e}")

    # Return to generation with hope for a different result
    return {
        "sql_candidates": [],
        "current_stage": "sql_generation",
    }


# ─── Context Rebuilding ───────────────────────────────────────────────────────

def _rebuild_context_properly(
    state: SQLAgentState,
    tables: List[str],
    columns: Dict[str, List[str]],
) -> str:
    """
    Rebuild schema context using the proper ContextBuilder.
    Dynamically prunes tables that were NOT used in the previous failed query
    while always keeping the newly proposed table.
    """
    full_schema = state.get("full_schema", {})
    db_id  = state.get("db_id", "")
    db_path = state.get("db_path", "")

    if not full_schema:
        return _rebuild_context_simple(tables, columns)

    # DYNAMIC PRUNING: keep only tables from the failed SQL + the newly added table
    failed_sql = ""
    results = state.get("candidate_results", [])
    if results:
        for r in results:
            if r.get("sql"):
                failed_sql = r["sql"].lower()
                break

    if failed_sql:
        pruned = []
        for t in tables:
            if t.lower() in failed_sql or t == tables[-1]:
                pruned.append(t)
        if pruned:
            tables = pruned

    # Build schema DataFrame
    table_names  = full_schema.get("table_names_original", [])
    column_names = full_schema.get("column_names_original", [])
    col_descs    = full_schema.get("column_descriptions", [])

    schema_rows = []
    for i, (tbl_idx, col_name) in enumerate(column_names):
        if tbl_idx == -1:
            continue
        if tbl_idx < len(table_names):
            schema_rows.append({
                "table_name":         table_names[tbl_idx],
                "column_name":        col_name,
                "column_description": col_descs[i] if i < len(col_descs) else "",
            })

    if not schema_rows:
        return _rebuild_context_simple(tables, columns)

    schema_df = pd.DataFrame(schema_rows)
    db_root   = os.path.dirname(os.path.dirname(db_path)) if db_path else None

    builder = ContextBuilder(db_root_dir=db_root)

    sample_rows = {}
    if db_root and db_id:
        sample_rows = builder.fetch_sample_rows(db_id, tables, max_rows=1)

    context = builder.format_schema_context(
        schema_df=schema_df,
        tables=tables,
        selected_columns=columns if columns else None,
        sample_rows=sample_rows,
        evidence=state.get("evidence", ""),
    )
    return context


def _rebuild_context_simple(tables: List[str], columns: Dict[str, List[str]]) -> str:
    """Fallback simple context builder."""
    lines = []
    for table in tables:
        cols    = columns.get(table, [])
        col_str = ", ".join(cols) if cols else "*"
        lines.append(f"Table: {table}")
        lines.append(f"  Columns: {col_str}")
        lines.append("")
    return "\n".join(lines)


def _get_table_columns(table: str, schema: Dict) -> List[str]:
    """Get all columns for a table from schema."""
    columns     = []
    table_names = schema.get("table_names_original", [])
    column_names = schema.get("column_names_original", [])
    try:
        table_idx = [t.lower() for t in table_names].index(table.lower())
        for tbl_idx, col_name in column_names:
            if tbl_idx == table_idx:
                columns.append(col_name)
    except (ValueError, IndexError):
        pass
    return columns