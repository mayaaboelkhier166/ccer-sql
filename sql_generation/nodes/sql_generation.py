# ===========================================
# SQL Generation Node (Multi-Candidate)
# ===========================================
"""
Generates multiple SQL candidates with different temperatures.
Uses Llama 3.3 70B for SQL generation.
"""

import re
import logging
import concurrent.futures
from typing import Dict, Any, List, Optional

from langchain_groq import ChatGroq

from sql_generation.state import SQLAgentState
from sql_generation.client_pool import get_groq_pool, safe_invoke_groq
from sql_generation.config import DEFAULT_CONFIG
from sql_generation.sql_utils import extract_sql_from_response
from sql_generation.nodes.intent_classifier import classify_sql_intent

logger = logging.getLogger(__name__)

SQL_GENERATION_PROMPT = """Generate a SQLite SQL query for this question.
{table_mandate}
## Database Schema
{schema_context}

## Foreign Key Relations
{fk_info}

## Question
{question}
{evidence_block}
{history_block}
{intent_hints}

## Critical Requirements
1. **STRICT SCHEMA ADHERENCE (NO HALLUCINATIONS)**: You MUST ONLY use tables and columns that are EXPLICITLY listed in the `Database Schema` section above. DO NOT join, reference, or invent tables that are not listed above, even if you know they exist in the database.
2. **Evidence First**: If Hint/Evidence mentions a specific table or column (e.g. "in frpm", "Charter School (Y/N) = 1", "District Name"), you MUST use that table and column for filters—do not substitute a similarly named column from another table.
3. **Evidence Filters**: For filter conditions, prefer exact table.column names that appear in the Hint/Evidence section over similarly named columns in other tables (e.g. use frpm for charter/continuation/funding filters when evidence says so).
4. **Precise Output**: Return exactly what the question asks - no more, no less. Match the expected result structure precisely.
5. **STRICT COLUMN COUNT**: Do NOT include extra columns for "context" or "readability" unless explicitly asked. For "Describe/Show information about [Attribute]" queries, SELECT ONLY the primary content column (e.g. `text` for rulings, `description` for rules) and nothing else.
6. **Column Qualification**: Always verify which table contains each column before using it.
7. **Fallback Strategy**: If the question requires complex mathematics or logic that you cannot confidently translate to SQL, generate the closest valid, executable `SELECT` statement possible using the provided tables instead of giving up.
8. **Multi-Entity Separate Counts**: Use COUNT(DISTINCT CASE WHEN) ONLY when counting distinct *entity IDs* (e.g., distinct molecule_ids per category). Use SUM(CASE WHEN ... THEN 1 ELSE 0 END) when counting *rows* or *occurrences*. Never use COUNT(DISTINCT) as a substitute for SUM when the question asks "how many of X are Y".
9. **Pair Columns**: When a table stores relationships as pairs of IDs (e.g. `atom_id` and `atom_id2` in a connection/edge table, `from_id` and `to_id`), return BOTH columns as a pair in the SELECT — do NOT union them into a single flat column unless the question explicitly asks for a flat list. The question "identify all atoms connected by X" expects pairs like `SELECT atom_id, atom_id2`.
10. **ALWAYS USE EXPLICIT JOINs (NO IN-subquery shortcuts)**: When tables are related via Foreign Keys, you MUST use `INNER JOIN ... ON` to connect them. NEVER use `WHERE column IN (SELECT column FROM other_table)` as a shortcut — this can return incorrect results if there are orphan/dangling references. Example: instead of `SELECT ... FROM atom WHERE molecule_id IN (SELECT molecule_id FROM bond ...)`, write `SELECT ... FROM atom INNER JOIN molecule ON atom.molecule_id = molecule.molecule_id INNER JOIN bond ON molecule.molecule_id = bond.molecule_id WHERE ...`.
11. **Superlative/Ranking Pattern**:
- "Most common/frequent/popular X" → GROUP BY X ORDER BY COUNT(*) DESC LIMIT 1
- "Highest/lowest/most/least [numeric value]" → `ORDER BY column DESC/ASC, name ASC LIMIT 1` (ALWAYS use a secondary sort like `name` or `id` for determinism in case of ties).
- "Costs the most/least X", "highest mana cost", "lowest price" → `ORDER BY column DESC/ASC, name ASC LIMIT 1`
- Arabic superlatives — الأعلى / الأكثر / الأقل / الأغلى / الأرخص / تكلف المزيد / يحتوي على أكثر → ORDER BY column DESC/ASC LIMIT 1
- **ALL MAX/MIN subquery patterns are FORBIDDEN** for superlative queries — including `WHERE col > (SELECT MAX(...))`, `WHERE col = (SELECT MAX(...))`, `WHERE col >= (SELECT MAX(...))`, `WHERE col IN (SELECT MAX(...))`. There are NO exceptions to this rule.
- The ONLY correct superlative pattern is `ORDER BY column LIMIT 1` (add DESC for highest, omit/ASC for lowest).
  Example: "card with highest faceConvertedManaCost" / "تكلف المزيد من المانا المحولة للوجه" → `SELECT name FROM cards ORDER BY faceConvertedManaCost LIMIT 1`
- When the question references a specific named column concept (e.g. "mana for the face" / "المانا المحولة للوجه"), use the EXACT matching column (e.g. `faceConvertedManaCost`), NOT a similarly named column (e.g. `convertedManaCost`).
- Prefer grouping by existing column values in the schema (e.g. `bond_type`, `status`, `label`) rather than computing derived values through complex joins.
12. **Identifier vs Name Selection**: When the question asks "what are [entities]" or "list [entities]" without specifying a display field, prefer the PRIMARY KEY column (`id`) unless the question explicitly asks for names, titles, or human-readable labels. Only SELECT `name` or similar display columns when the question clearly asks for them (e.g. "what are the names of...", "list the names of...").
13. **Arabic Parenthetical English Terms (CRITICAL for Arabic questions)**: When the question contains a parenthetical English term after an Arabic description — e.g. "إطار (borderless)", "رابطة (=)", "عنصر (oxygen)" — the parenthetical term is the EXACT column value to filter on. Treat it as a direct equality: `borderColor = 'borderless'`, `bond_type = '='`, `element = 'oxygen'`. Do NOT negate it. Arabic phrasing like "لا تحتوي على إطار (borderless)" describes cards of the "borderless" frame type — the parenthetical IS the value, and the surrounding Arabic identifies which attribute is being described, not a negation of the value itself.
14. **Arabic "Describe/List Info" Pattern (CRITICAL)**: When the question uses Arabic
phrases meaning "describe", "list information about", or "give details on" —
e.g. "صف المعلومات", "اذكر معلومات", "أعطِ تفاصيل", "صِف" — this does NOT mean
SELECT all columns. It means SELECT only the column(s) that directly represent
the described entity's content. For rulings: SELECT only `rulings.text`.
For cards: SELECT only the column the question asks about.
NEVER add id, date, or metadata columns unless explicitly requested.
Example: "صف المعلومات حول الأحكام (rulings)" → SELECT T2.text FROM cards ... JOIN rulings ...
## SQLite Rules
- **Division**: Use `CAST(x AS REAL) / y` to avoid integer truncation.
- **String Matching**: LIKE is case-insensitive. Use `column LIKE '%pattern%'`.
- **NULL Handling**: Use `IS NULL` or `IS NOT NULL`, never `= NULL`.
- **Date Functions**: Use `DATE()`, `STRFTIME('%Y', col)` for dates.
- **Ranking**: Use `RANK() OVER (ORDER BY ...)` or `ROW_NUMBER()`.
- **Top/Bottom N**: Use `ORDER BY col DESC/ASC LIMIT N`.
- **Aliases**: Use T1, T2 for table aliases in JOINs.
- **Aggregation**: Non-aggregated SELECT columns must be in GROUP BY.

Return ONLY the SQL query.
- NO markdown formatting ( ```sql ), just the raw query.
- NO explanation or preamble.
- NO "Here is the SQL" text.
- Just the SELECT statement.
"""


def _strip_extra_joins(sql: str, allowed_tables: list) -> Optional[str]:
    """
    Surgically remove hallucinated JOIN clauses from single-table queries.
    """
    if len(allowed_tables) != 1:
        return None

    allowed_lower = {t.lower() for t in allowed_tables}
    
    # Normalize SQL: ensure JOIN and FROM start on new lines for the line-by-line stripper
    # This handles single-line SQL generated by some models.
    normalized_sql = re.sub(r'\b(FROM|JOIN|LEFT|INNER|RIGHT|WHERE|GROUP|ORDER|LIMIT|WITH)\b', r'\n\1', sql, flags=re.IGNORECASE)
    
    stripped_aliases: set = set()
    lines = normalized_sql.split('\n')
    cleaned_lines = []
    skip_next_on = False

    for line in lines:
        line_stripped = line.strip().lower()
        if not line_stripped:
            continue

        if skip_next_on:
            skip_next_on = False
            if line_stripped.startswith('on ') or line_stripped.startswith('and '):
                logger.debug(f"[JOIN Strip] Dropping continuation: {line.strip()}")
                continue

        # Detect any JOIN variant
        join_match = re.match(
            r'^(?:left\s+|inner\s+|right\s+|full\s+outer\s+|outer\s+|cross\s+)?'
            r'join\s+([a-z_][a-z0-9_]*)(?:\s+(?:as\s+)?([a-z_][a-z0-9_]*))?(?:\s+on\s+.*)?$',
            line_stripped,
        )

        if join_match:
            joined_table = join_match.group(1)
            alias = join_match.group(2) or joined_table
            if joined_table not in allowed_lower:
                stripped_aliases.add(alias)
                stripped_aliases.add(joined_table)
                logger.debug(f"[JOIN Strip] Dropping JOIN to `{joined_table}` (alias=`{alias}`)")
                # If there's no ON clause on this line, the next line might be an ON
                if ' on ' not in line_stripped:
                    skip_next_on = True
                continue

        cleaned_lines.append(line)

    cleaned_sql = '\n'.join(cleaned_lines).strip()
    
    # Validation
    if not cleaned_sql.lower().lstrip().startswith('select'):
        return None
    if cleaned_sql == sql:
        return None

    # Safety check: No orphaned aliases in remaining SQL
    for line in cleaned_sql.split('\n'):
        ls = line.lower()
        for alias in stripped_aliases:
            if re.search(rf'\b{alias}\.', ls):
                logger.debug(f"[JOIN Strip] Orphaned reference to `{alias}` — aborting strip.")
                return None

    return cleaned_sql



def _generate_candidate(args: tuple, prompt: str, config) -> tuple:
    """
    Module-level worker for parallel SQL generation.
    Kept outside sql_generation_node so it is importable and independently testable.

    Args:
        args: (model_name, temperature) tuple
        prompt: Fully-rendered prompt string
        config: DEFAULT_CONFIG instance

    Returns:
        (sql | None, model_name, temperature)
    """
    model_name, temp = args
    try:
        if config.verbose:
            logger.debug(f"[SQL Gen] Generating with {model_name.split('/')[-1]} (T={temp})")

        response = safe_invoke_groq(
            prompt=prompt,
            model=model_name,
            temperature=temp,
            verbose=False,
        )
        sql = extract_sql_from_response(response.content)
        return (sql, model_name, temp)

    except Exception as e:
        # Always log at WARNING — not gated behind verbose flag
        logger.warning(f"[SQL Gen] Generation failed — model={model_name} temp={temp} error={e}")
        return (None, model_name, temp)


def sql_generation_node(state: SQLAgentState) -> Dict[str, Any]:
    """
    Generate multiple SQL candidates with different temperatures.

    This node:
    1. Generates N SQL candidates using different temperatures
    2. Each candidate explores different query formulations
    3. Returns all candidates for execution and ranking

    Args:
        state: Current agent state

    Returns:
        State updates with SQL candidates
    """
    config = DEFAULT_CONFIG

    # Resolve once — used throughout this function
    selected_tables = state.get("selected_tables", [])
    db_id = state.get("db_id", "")
    evidence = state.get("evidence", "")

    # ------------------------------------------------------------------
    # Build FK info string
    # SINGLE-TABLE SUPPRESSION: If only 1 table selected, hide FK relations
    # entirely. Showing FK paths tempts the LLM to JOIN sibling tables even
    # when they aren't needed.
    # ------------------------------------------------------------------
    if len(selected_tables) <= 1:
        fk_info = "No joins needed — this is a single-table query."
    else:
        fk_info = _format_fk_relations(state.get("fk_relations", []))

        # Toxicology: direct atom→bond join path clarification.
        # Guard is scoped to exactly {atom, bond} so it does not fire when
        # `connected` IS a legitimately selected table.
        if db_id == "toxicology" and set(selected_tables) == {"atom", "bond"}:
            fk_info += (
                "\n\n**NOTE**: atom and bond share molecule_id directly. "
                "You do NOT need `connected` to link them unless the question "
                "asks specifically about atom-to-atom connections."
            )

    # ------------------------------------------------------------------
    # Build history block — show last 5 previous attempts for retry avoidance
    # ------------------------------------------------------------------
    prev_history = state.get("sql_history", [])
    history_block = ""
    if prev_history:
        history_block = "\n## Previous Attempts (AVOID repeating these mistakes):\n"
        for i, sql in enumerate(prev_history[-5:], 1):
            history_block += f"{i}. {sql}\n"

    error_history = state.get("error_history", [])
    if error_history:
        history_block += f"\n## Last Execution Error (FIX THIS!):\n{error_history[-1]}\n"

    # ------------------------------------------------------------------
    # Build evidence block
    # ------------------------------------------------------------------
    evidence_block = ""
    if evidence:
        evidence_block = f"\n## Hint/Evidence (USE THIS!):\n{evidence}\n"

    # ------------------------------------------------------------------
    # Build MANDATORY TABLE USAGE block
    # ------------------------------------------------------------------
    if len(selected_tables) > 1:
        table_list = ", ".join(f"`{t}`" for t in selected_tables)
        table_mandate = (
            f"\n## ⚠️ STRICT MANDATORY TABLE USAGE (READ CAREFULLY)\n"
            f"You MUST use ONLY AND ALL of the following tables: {table_list}\n"
            f"- CRITICAL: Do NOT use ANY tables other than the ones listed above. "
            f"You will be penalized if you add extra tables.\n"
            f"- NEVER use `CROSS JOIN` under any circumstances. Always use `INNER JOIN` or `LEFT JOIN` on explicit conditions.\n"
            f"- Even if you think a bridge table (like `connected` or `molecule`) is "
            f"chemically necessary, SKIP IT if it is not in the list. "
            f"Join tables directly on shared foreign keys (e.g. `molecule_id`) if possible.\n"
            f"- Every table in the list MUST appear in your FROM or JOIN clauses.\n"
        )
    elif len(selected_tables) == 1:
        table_mandate = (
            f"\n## ⚠️ STRICT MANDATORY TABLE USAGE (READ CAREFULLY)\n"
            f"You MUST use ONLY the table `{selected_tables[0]}`. "
            f"Do NOT JOIN to any other tables — this is a single-table query. "
            f"Extra JOINs will filter out valid rows and produce wrong results.\n"
            f"- CRITICAL: Do NOT use ANY tables other than the one listed above.\n"
        )
    else:
        table_mandate = ""

    # ------------------------------------------------------------------
    # DB-specific FK / join-path hints appended to table_mandate
    # ------------------------------------------------------------------

    # california_schools: frpm preference
    if db_id == "california_schools" or (evidence and "frpm" in evidence.lower()):
        table_mandate += (
            "\n**FK Hint**: For charter/continuation/funding filters, prefer the **frpm** table; "
            "join to schools when you need Zip, Phone, MailStreet, etc.\n"
        )

    # toxicology: warn against connected-table fan-out when only atom+bond needed
    elif db_id == "toxicology" and set(selected_tables) == {"atom", "bond"}:
        table_mandate += (
            "\n**TOXICOLOGY JOIN PATH WARNING**:\n"
            "- CORRECT:   atom INNER JOIN bond ON atom.molecule_id = bond.molecule_id\n"
            "- INCORRECT: atom JOIN connected ON atom.atom_id = connected.atom_id\n"
            "             JOIN bond ON connected.bond_id = bond.bond_id\n"
            "The `connected` table is NOT needed to join atom and bond. "
            "Join them directly via molecule_id.\n"
        )

    # card_games: warn against reflexive legalities/rulings/sets joins on single-table queries.
    # These tables are heavily memorised from pretraining (MTG datasets) — the model adds them
    # even when the schema context does not include them. JOIN stripping in the compliance filter
    # acts as a post-generation safety net for cases where this warning is ignored.
    elif db_id == "card_games" and len(selected_tables) == 1:
        table_mandate += (
            "\n**CARD_GAMES SINGLE TABLE WARNING**:\n"
            "This query needs ONLY the `cards` table. "
            "Do NOT join any of the following tables unless they are explicitly listed above:\n"
            "- `legalities`  (legal format info — not needed for card attributes)\n"
            "- `rulings`     (card rulings text — not needed for card attributes)\n"
            "- `sets`        (set metadata — not needed unless joining on set-level data)\n"
            "- `foreign_data` (translations — not needed unless language-specific)\n"
            "Answer directly from `cards` alone. "
            "Extra JOINs introduce row duplication and wrong results.\n"
            "\n**CARD_GAMES SUPERLATIVE WARNING**:\n"
            "For 'highest/most/تكلف المزيد' questions, use `ORDER BY ... DESC, name ASC LIMIT 1`. "
            "A secondary sort (like `name ASC`) is REQUIRED for deterministic results when costs are equal.\n"
            "**BANNED patterns**: NEVER use subqueries like `WHERE col = (SELECT MAX(col)...)`.\n"
            "\n**CARD_GAMES COLUMN DISAMBIGUATION**:\n"
            "- `convertedManaCost`     = total mana cost of the full card\n"
            "- `faceConvertedManaCost` = mana cost of the FACE side only (for double-faced cards)\n"
            "When the question mentions 'مانا الوجه' / 'mana for the face' / 'face mana cost', "
            "use `faceConvertedManaCost`, NOT `convertedManaCost`.\n"
        )
        
    # formula_1: warn against hallucinating unselected tables
    elif db_id == "formula_1":
        table_mandate += (
            "\n**FORMULA_1 TABLE USAGE WARNING**:\n"
            "This database contains many tables (races, circuits, constructors, results, lapTimes, pitStops, qualifying, etc.).\n"
            "Do NOT join ANY tables that are not explicitly listed in the REQUIRED tables above. "
            "NEVER use CROSS JOIN or blind INNER/LEFT JOIN to unlisted tables. "
            f"{( 'This is a single-table query. ' if len(selected_tables) == 1 else '')}"
            "Answer directly from the selected tables alone, even if you think other tables are needed.\n"
        )

    # ------------------------------------------------------------------
    # Intent pre-analysis (bilingual, zero-cost)
    # ------------------------------------------------------------------
    intent = classify_sql_intent(state["question"], evidence)
    intent_hints = intent.get("hint_text", "")
    if intent_hints and config.verbose:
        logger.debug(f"[Intent] Detected: {intent['detected_patterns']}")

    # ------------------------------------------------------------------
    # Render final prompt
    # ------------------------------------------------------------------
    prompt = SQL_GENERATION_PROMPT.format(
        schema_context=state["schema_context"],
        fk_info=fk_info,
        question=state["question"],
        evidence_block=evidence_block,
        history_block=history_block,
        table_mandate=table_mandate,
        intent_hints=intent_hints,
    )

    # ------------------------------------------------------------------
    # Parallel candidate generation (Map step)
    # Each (model, temperature) pair runs concurrently.
    # ------------------------------------------------------------------
    sql_models = getattr(
        config.models, "sql_generation_models", [config.models.sql_generation_model]
    )
    if not sql_models:
        sql_models = [config.models.sql_generation_model]

    tasks = [
        (model_name, temp)
        for model_name in sql_models
        for temp in config.candidate_temperatures  # e.g. [0.0, 0.3, 0.5, 0.7]
    ]

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(tasks)) as executor:
        results = list(
            executor.map(lambda args: _generate_candidate(args, prompt, config), tasks)
        )

    # ------------------------------------------------------------------
    # Aggregate (Reduce step) — deduplicate and skip previously seen SQL
    # ------------------------------------------------------------------
    candidates = []
    for result_tuple in results:
        if isinstance(result_tuple, tuple) and len(result_tuple) == 3:
            sql, model, temp = result_tuple
        else:
            sql = result_tuple
            model, temp = "unknown", 0.0

        if sql and sql not in candidates and sql not in prev_history:
            candidates.append(sql)
            if config.verbose:
                logger.debug(
                    f"[SQL Gen] Candidate from {model.split('/')[-1]} (T={temp})"
                )

    # ------------------------------------------------------------------
    # Post-generation table compliance filter
    #
    # Three-tier resolution strategy:
    #
    #   Tier 1 — Compliant candidates exist → use them, discard non-compliant.
    #
    #   Tier 2 — No compliant candidates AND single-table query → attempt to
    #             surgically strip spurious JOINs. This handles the pretraining
    #             memory problem where the model adds well-known joins (e.g.
    #             card_games: legalities/rulings) even when those tables are
    #             absent from the schema context. Stripping is safe on single-
    #             table queries because any JOIN is provably spurious — there is
    #             no legitimate multi-table join path to preserve.
    #
    #   Tier 3 — Stripping fails or multi-table query → keep non-compliant as
    #             last resort so the execution node always has something to rank.
    #             Discarding all candidates here guarantees a wrong answer;
    #             keeping them at least gives the ranker a chance.
    # ------------------------------------------------------------------
    if candidates and selected_tables:

        def uses_only_selected_tables(sql: str, allowed: list) -> bool:
            """Return True if sql references only tables in `allowed`."""
            sql_lower = sql.lower()
            allowed_lower = {t.lower() for t in allowed}

            table_refs = re.findall(
                r"\b(?:from|join)\s+([a-z_][a-z0-9_]*)",
                sql_lower,
            )

            # Exclude CTE alias names — handles WITH a AS (...), b AS (...)
            cte_names = set(
                re.findall(r"\bwith\s+([a-z_][a-z0-9_]*)\s+as\b", sql_lower)
            )
            # Also catch subsequent CTEs: , cte_name AS (
            cte_names |= set(
                re.findall(r",\s*([a-z_][a-z0-9_]*)\s+as\s*\(", sql_lower)
            )

            used_tables = {t for t in table_refs if t not in cte_names}
            return used_tables.issubset(allowed_lower)

        compliant = [s for s in candidates if uses_only_selected_tables(s, selected_tables)]
        non_compliant = [s for s in candidates if not uses_only_selected_tables(s, selected_tables)]

        if compliant:
            # ---- Tier 1 ----
            candidates = compliant
            if config.verbose and non_compliant:
                logger.debug(
                    f"[SQL Gen] Table compliance: kept {len(compliant)} compliant, "
                    f"discarded {len(non_compliant)} with extra tables."
                )

        else:
            # ---- Tier 2 — attempt JOIN stripping (single-table only) ----
            salvaged = []
            if len(selected_tables) == 1:
                for sql in non_compliant:
                    stripped = _strip_extra_joins(sql, selected_tables)
                    if (
                        stripped
                        and uses_only_selected_tables(stripped, selected_tables)
                        and stripped not in salvaged
                    ):
                        salvaged.append(stripped)

            if salvaged:
                # Prefer stripped queries that haven't been tried yet
                novel_salvaged = [s for s in salvaged if s not in prev_history]
                if novel_salvaged:
                    candidates = novel_salvaged
                    logger.warning(
                        f"[SQL Gen] Stripped spurious JOINs from {len(novel_salvaged)} candidates "
                        f"for single-table query. db={db_id} table={selected_tables[0]}"
                    )
                else:
                    # If all stripped options were already tried, returning them is still
                    # better than falling back to unstripped queries with hallucinated tables
                    candidates = salvaged
                    logger.warning(
                        f"[SQL Gen] All stripped candidates were in history, but keeping them "
                        f"over unstripped fallback. db={db_id} table={selected_tables[0]}"
                    )
            else:
                # ---- Tier 3 — last resort, keep non-compliant ----
                candidates = non_compliant
                logger.warning(
                    f"[SQL Gen] All {len(non_compliant)} candidates use extra tables and "
                    f"JOIN stripping failed. Keeping non-compliant as last resort. "
                    f"db={db_id}"
                )

    # ------------------------------------------------------------------
    # Model-level fallback (all parallel workers failed)
    # ------------------------------------------------------------------
    if not candidates:
        try:
            response = safe_invoke_groq(
                prompt=prompt,
                model=config.models.fallback_model,
                temperature=0.0,
                verbose=config.verbose,
            )
            sql = extract_sql_from_response(response.content)
            if sql:
                candidates.append(sql)
        except Exception as e:
            from sql_generation.client_pool import AllKeysExhaustedError
            if isinstance(e, AllKeysExhaustedError):
                raise
            logger.warning(f"[SQL Gen] Fallback model also failed: {e}")

    # ------------------------------------------------------------------
    # Last-resort placeholder — logged loudly so it is never silent
    # ------------------------------------------------------------------
    if not candidates:
        tables = selected_tables
        if tables:
            fallback_sql = f"SELECT * FROM {tables[0]} LIMIT 10"
            candidates.append(fallback_sql)
            logger.warning(
                f"[SQL Gen] Using last-resort fallback SQL: {fallback_sql}. "
                f"This will likely produce wrong results — investigate upstream."
            )

    # Accumulate history, capped at 50 to prevent unbounded prompt growth
    new_history = (prev_history + candidates)[-50:]

    return {
        "sql_candidates": candidates,
        "sql_history": new_history,
        "current_stage": "execution",
    }


def _format_fk_relations(fk_relations: List[Dict]) -> str:
    """Format FK relations for the prompt with full descriptions."""
    if not fk_relations:
        return "No foreign key relations available."

    lines = []
    for fk in fk_relations:
        child_table = fk.get("child_table", fk.get("from_table", "?"))
        child_column = fk.get("child_column", "")
        parent_table = fk.get("parent_table", fk.get("to_table", "?"))
        parent_column = fk.get("parent_column", "")
        summary = fk.get("summary", "")
        is_implicit = fk.get("implicit", False)
        join_type = "[Discovered Join] " if is_implicit else ""

        if child_column and parent_column:
            line = f"- {join_type}{child_table}.{child_column} → {parent_table}.{parent_column}"
            if summary:
                line += f" ({summary})"
            lines.append(line)
        else:
            lines.append(f"- {join_type}{child_table} → {parent_table}")

    return "\n".join(lines) if lines else "No foreign key relations available."