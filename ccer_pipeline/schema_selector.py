# ===========================================
# CCER Pipeline - Schema Selector (Simplified)
# ===========================================
# 
# Selects tables using LLM, includes ALL columns from selected tables.
# Column filtering removed - SQL generator will see full schema of selected tables.
 
import re
import json
from typing import Dict, List, Optional
import pandas as pd
 
from .llm_client import LLMClient
 
 
class SchemaSelector:
    """
    LLM-based table selection with full column inclusion.
    
    Strategy: Select tables intelligently, include ALL their columns.
    This maximizes column recall (100% for selected tables).
    
    Note: Table expansion is handled in SQL generation refinement loop,
    NOT here. This keeps CCER high-precision.
    """
 
    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client
 
    @staticmethod
    def _parse_tables_from_json(raw: str) -> List[str]:
        """Parse table names from LLM JSON response."""
        raw = raw.strip()
 
        # Remove markdown code blocks
        if raw.startswith("```"):
            raw = re.sub(r"^```[a-zA-Z]*\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw)
 
        try:
            data = json.loads(raw)
        except Exception:
            # Try to extract JSON from response
            m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
            if not m:
                return []
            try:
                data = json.loads(m.group(0))
            except Exception:
                return []
 
        # Extract table names
        tables = data.get("tables", [])
        if not isinstance(tables, list):
            return []
 
        result = []
        for item in tables:
            if isinstance(item, str):
                result.append(item)
            elif isinstance(item, dict) and "name" in item:
                result.append(item["name"])
 
        return result
 
    def select(
        self,
        question: str,
        schema_df: pd.DataFrame,
        candidate_tables: List[str],
        table_importance: Dict[str, float],
        table_tags: Optional[Dict[str, List[str]]] = None,
        max_tokens: int = 256,
        **kwargs,
    ) -> Dict[str, List[str]]:
        """
        Select tables and return ALL columns for each selected table.
 
        Args:
            question: Natural language question
            schema_df: Schema DataFrame with table_name, column_name
            candidate_tables: Tables to consider
            table_importance: Importance scores from CCER
            table_tags: Semantic tags for each table (optional)
            max_tokens: Max tokens for LLM response
 
        Returns:
            Dict mapping table_name -> [all columns in that table]
        """
        if not candidate_tables:
            return {}
 
        # Build schema description for LLM
        lines = []
        for t in sorted(candidate_tables, key=lambda x: -table_importance.get(x, 0)):
            score = table_importance.get(t, 0.0)
            sub   = schema_df[schema_df["table_name"] == t]
            cols  = sub["column_name"].tolist()
 
            lines.append(f"Table: {t} (relevance: {score:.2f})")
            if table_tags and t in table_tags:
                tags_str = ", ".join(table_tags[t])
                lines.append(f"  Context: {tags_str}")
            lines.append(f"  Columns: {', '.join(cols)}")
            lines.append("")
 
        schema_block = "\n".join(lines)
 
        system_prompt = (
            "You are an expert SQL analyst. Given a question and candidate tables with their "
            "column names and context tags, select ONLY the tables needed to answer the question.\n\n"
 
            "STRATEGY:\n"
            "1. Identify the core entities and metrics requested.\n"
            "2. Match Arabic concepts to English names (e.g., 'المدارس' -> schools, 'تمويل' -> funding).\n"
            "3. If multiple tables have similar column names (e.g., two tables have 'funding' columns), "
            "use the 'Context' tags to choose the table that best fits the question's specific domain "
            "(e.g., Free/Reduced Price Meals funding vs. Charter school funding type).\n\n"
 
            # ── card_games disambiguation ──────────────────────────────────────────
            "CRITICAL TABLE DISAMBIGUATION (card_games database):\n"
            "Two tables both have a `language` column but serve completely different purposes:\n"
            "- `set_translations`: Translations of SET NAMES into different languages. "
            "Use this when the question asks which languages a SET is available in, "
            "or filters sets by language (e.g. 'sets with Italian', 'sets available in Japanese', "
            "'Russian card sets', 'مجموعة بالإيطالية', 'مجموعات يابانية', 'روسية', 'ترجمة المجموعة'). "
            "This table links directly to `sets` via setCode — do NOT route through `cards`.\n"
            "- `foreign_data`: Translations of individual CARD TEXT/NAMES into foreign languages. "
            "Use this only when the question asks about a specific card's name or text "
            "in a foreign language (e.g. 'what is Lightning Bolt called in French?').\n"
            "RULE: If the question mentions a language AND refers to sets/مجموعة/block/كتلة, "
            "ALWAYS select `set_translations` (not `foreign_data`). "
            "NEVER select `cards` as a bridge between `sets` and a language filter — "
            "`set_translations` joins directly to `sets` via setCode without needing `cards`.\n\n"
 
            # ── formula_1 disambiguation ───────────────────────────────────────────
            "CRITICAL TABLE DISAMBIGUATION (formula_1 database):\n"
            "Two tables both have `points` and `position` columns but serve different purposes:\n"
            "- `driverStandings`: Cumulative CHAMPIONSHIP standings — total points accumulated "
            "across the season, championship position. Use when the question asks about overall "
            "rankings, 'most points all-time', 'championship position', 'standings', "
            "'مراكز البطولة', 'ترتيب السائقين', 'أكبر عدد من النقاط', 'مرتبين'.\n"
            "- `results`: Single RACE result — points earned in one specific race, finishing "
            "position in that race. Use when the question asks about a specific race outcome "
            "(e.g. 'who finished first in Monaco 2010?').\n"
            "RULE: If the question asks for standings/rankings across races OR all-time/season "
            "points, ALWAYS use `driverStandings`, NOT `results`. "
            "If `driverStandings` is in the candidate list and the question uses words like "
            "'مراكز', 'ترتيب', 'نقاط', 'standings', 'ranking', 'points' without naming a single "
            "specific race, prefer `driverStandings` over `results`.\n\n"
 
            # ── output instruction (MUST be last) ──────────────────────────────────
            "Return JSON with table names:\n"
            '{"tables": ["table1", "table2", ...]}\n\n'
            "No explanations, just JSON."
        )
 
        user_prompt = (
            f"QUESTION: {question}\n\n"
            f"CANDIDATE TABLES:\n{schema_block}\n\n"
            "Which tables are needed to answer this question? Return JSON:"
        )
 
        try:
            raw = self.llm._chat(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=0.2,
                max_tokens=max_tokens,
            )
            selected_tables = self._parse_tables_from_json(raw)
        except Exception:
            # Fallback: use all candidate tables
            selected_tables = candidate_tables
 
        # Filter to valid tables
        valid_tables    = set(candidate_tables)
        selected_tables = [t for t in selected_tables if t in valid_tables]
 
        # If LLM returned nothing, use top-ranked candidates
        if not selected_tables:
            selected_tables = sorted(
                candidate_tables,
                key=lambda x: -table_importance.get(x, 0),
            )[:3]
 
        # Build result: ALL columns for each selected table
        result = {}
        for table in selected_tables:
            sub           = schema_df[schema_df["table_name"] == table]
            result[table] = sub["column_name"].tolist()
 
        return result
