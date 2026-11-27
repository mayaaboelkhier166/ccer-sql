# ===========================================
# CCER Pipeline - Context Builder
# ===========================================

import os
import re
import json
import sqlite3
from typing import Dict, List, Any, Optional, Tuple
import pandas as pd
import networkx as nx

from langchain_groq import ChatGroq
from ccer_pipeline.llm_client import LLMClient
from ccer_pipeline.evidence_utils import parse_evidence_tables, get_evidence_columns_flat


# LLM prompt for extracting filter values from questions
VALUE_EXTRACTION_PROMPT = """You are a cross-lingual Text-to-SQL assistant. The question is in Arabic, but the database stores values in ENGLISH.

Question (Arabic): {question}
Evidence (may contain translation hints): {evidence}

Your task: Identify the ENGLISH filter values that should be searched in database columns.

Rules:
1. Use Evidence first: if evidence says "القدم المفضلة = 'left'" - extract "left"
2. Translate Arabic concepts to their English database equivalents (e.g. "اليسرى" -> "left", "الذكور" -> "Male")
3. Keep codes/IDs/numbers unchanged (e.g. "TR206", "LAM", "CON", "46.73" are already usable)
4. Translate Arabic proper nouns (names, cities, organizations) to their English equivalents (e.g. "جون" -> "John", "ريفرسايد" -> "Riverside"). Return ONLY the English version.
5. Focus on: category names, codes, proper nouns, numeric thresholds

Return ONLY valid JSON: {{"values": ["english_value1", "english_value2", ...]}}"""


class ContextBuilder:
    """
    Builds final context text for the LLM.
    Includes schema context, FK relations, and optional sample rows.
    Now with LLM-based value extraction for smarter sample row selection.
    """
    
    def __init__(self, db_root_dir: Optional[str] = None, groq_api_key: Optional[str] = None, llm_client: Optional[LLMClient] = None):
        self.db_root_dir = db_root_dir
        self.groq_api_key = groq_api_key or os.getenv("GROQ_API_KEY_1") or os.getenv("GROQ_API_KEY")
        self.llm_client = llm_client
    
    def extract_filter_values_llm(self, question: str, evidence: str = "") -> Dict[str, str]:
        """
        Extract filter values using LLM, leveraging Evidence to find specific codes.
        Falls back to simple keyword extraction if LLM fails.
        """
        if not self.groq_api_key:
            return self._extract_keywords_simple(question)

        try:
            prompt = VALUE_EXTRACTION_PROMPT.format(
                question=question,
                evidence=evidence if evidence else "None"
            )
            
            if self.llm_client:
                # Use LLMClient._chat directly (no invoke_with_cache method exists)
                response_str = self.llm_client._chat(
                    system_prompt="You are an expert Text-to-SQL assistant. Extract filter values from Arabic questions.",
                    user_prompt=prompt,
                    temperature=0,
                    max_tokens=256
                )
                content = response_str.strip()
            else:
                # Fallback to direct instantiation if no client provided
                llm = ChatGroq(
                    temperature=0, 
                    model_name="moonshotai/kimi-k2-instruct-0905",  # Use Kimi for instruction following
                    api_key=self.groq_api_key
                )
                response = llm.invoke(prompt)
                content = response.content.strip()
            
            # Clean JSON block if present
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[0].strip()
                
            data = json.loads(content)
            
            # Normalize to Dict[str, str]
            values = {}
            raw_list = data.get("values", [])
            if isinstance(raw_list, list):
                for v in raw_list:
                    if isinstance(v, str):
                        values[v.lower()] = "llm_extracted"
            elif isinstance(raw_list, dict):
                # Handle case where llm returns dict
                for k in raw_list:
                    values[str(k).lower()] = "llm_extracted"
                    
            # If LLM returns nothing useful, fallback
            if not values:
                return self._extract_keywords_simple(question)
                
            return values
            
        except Exception as e:
            print(f"  [Value Extraction] LLM failed: {e}. Using fallback.")
            return self._extract_keywords_simple(question)
    
    def _extract_keywords_simple(self, question: str) -> Dict[str, str]:
        """Fallback: Simple keyword extraction without LLM."""
        keywords = {}
        
        # Quoted strings - always important
        for q in re.findall(r'["\'](.*?)["\']', question):
            keywords[q.lower()] = "quoted"
        
        # Capitalized multi-word phrases (proper nouns like "Fresno County")
        for c in re.findall(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b', question):
            keywords[c.lower()] = "proper noun"
        
        # Single capitalized words (4+ chars, not at sentence start)
        words = question.split()
        for i, w in enumerate(words):
            if i > 0 and re.match(r'^[A-Z][a-z]{3,}$', w):
                keywords[w.lower()] = "proper noun"
        
        # Longer words (8+ chars) - likely categories/types, not common words
        for w in re.findall(r'\b([a-zA-Z]{8,})\b', question):
            if w.lower() not in keywords:
                keywords[w.lower()] = "long word"
        
        return keywords
    
    def _get_text_columns(self, conn: sqlite3.Connection, table: str) -> List[str]:
        """Get text/string column names from a table."""
        cursor = conn.cursor()
        try:
            cursor.execute(f'PRAGMA table_info("{table}")')
            columns = cursor.fetchall()
            text_cols = []
            for col in columns:
                col_name = col[1]
                col_type = (col[2] or '').upper()
                # Include TEXT, VARCHAR, CHAR columns, or untyped columns
                if 'TEXT' in col_type or 'CHAR' in col_type or 'VARCHAR' in col_type or col_type == '':
                    text_cols.append(col_name)
            return text_cols
        except Exception:
            return []
    
    def fetch_relevant_sample_rows(
        self,
        db_id: str,
        tables: List[str],
        question: str,
        evidence: str = "",
        max_rows: int = 2,
        use_llm: bool = True,
    ) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, List[str]], List[str]]:
        """
        Fetch sample rows that contain values mentioned in the question.
        Also tracks which columns match each value (for ambiguity detection).
        
        Args:
            db_id: Database identifier
            tables: Tables to fetch samples from
            question: The natural language question
            evidence: Evidence string for the question
            max_rows: Maximum rows per table
            use_llm: Whether to use LLM for value extraction
        
        Returns:
            Tuple of:
            - Dict mapping table_name -> list of row dicts
            - Dict mapping value -> list of columns that contain it (ambiguous_columns)
        """
        if not self.db_root_dir:
            return {}, {}
        
        # Find DB path
        candidate_paths = [
            os.path.join(self.db_root_dir, db_id, f"{db_id}.sqlite"),
            os.path.join(self.db_root_dir, f"{db_id}.sqlite"),
        ]
        db_path = next((p for p in candidate_paths if os.path.exists(p)), None)
        if db_path is None:
            return {}, {}
        
        # Extract filter values using LLM (or fallback)
        if use_llm:
            filter_values = self.extract_filter_values_llm(question, evidence)
            print(f"  [Value Extraction] LLM found: {list(filter_values.keys())}")
        else:
            filter_values = self._extract_keywords_simple(question)
        
        # Track which columns contain each value
        ambiguous_columns: Dict[str, List[str]] = {}
        
        examples: Dict[str, List[Dict[str, Any]]] = {}
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        
        for table in tables:
            matched_rows: List[Dict[str, Any]] = []
            
            # Get text columns for this table
            text_cols = self._get_text_columns(conn, table)
            
            # Try to find rows matching extracted values
            for value in filter_values.keys():
                if len(matched_rows) >= max_rows:
                    break
                
                if not text_cols:
                    continue
                    
                # Track ALL columns that contain this value
                matching_cols = []
                
                try:
                    # Construct an OR query across all text columns to avoid N+1 queries
                    where_clauses = [f'"{col}" LIKE ?' for col in text_cols]
                    where_sql = " OR ".join(where_clauses)
                    query = f'SELECT * FROM "{table}" WHERE {where_sql} LIMIT 1'
                    params = [f'%{value}%'] * len(text_cols)
                    
                    cur.execute(query, params)
                    row = cur.fetchone()
                    
                    if row:
                        row_dict = dict(row)
                        
                        # We have a match, now find out WHICH columns actually hit (in Python to save DB calls)
                        val_lower = str(value).lower()
                        for col in text_cols:
                            cell_val = str(row_dict.get(col, "")).lower()
                            if val_lower in cell_val:
                                matching_cols.append(f"{table}.{col}")
                        
                        # Add to matched rows if not duplicate
                        if row_dict not in matched_rows and len(matched_rows) < max_rows:
                            matched_rows.append(row_dict)
                except Exception:
                    continue
                
                # Track ambiguity: if value matches multiple columns
                if matching_cols:
                    if value not in ambiguous_columns:
                        ambiguous_columns[value] = []
                    ambiguous_columns[value].extend(matching_cols)
            
            # Fallback to random rows if no matches
            if not matched_rows:
                try:
                    cur.execute(f'SELECT * FROM "{table}" LIMIT {max_rows}')
                    matched_rows = [dict(r) for r in cur.fetchall()]
                except Exception:
                    pass
            
            if matched_rows:
                examples[table] = matched_rows
        
        conn.close()
        
        # Log ambiguous columns for debugging
        for val, cols in ambiguous_columns.items():
            if len(cols) > 1:
                print(f"  [Ambiguity] '{val}' found in: {cols}")
        
        # Return matched examples, ambiguous columns, AND the extracted filter values
        return examples, ambiguous_columns, list(filter_values.keys())

    def fetch_sample_rows(
        self,
        db_id: str,
        tables: List[str],
        max_rows: int = 3,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Fetch sample rows from specified tables.
        
        Args:
            db_id: Database identifier
            tables: List of table names to fetch from
            max_rows: Maximum rows per table
        
        Returns:
            Dict mapping table_name -> list of row dicts
        """
        if not self.db_root_dir:
            return {}
        
        # Find DB path
        candidate_paths = [
            os.path.join(self.db_root_dir, db_id, f"{db_id}.sqlite"),
            os.path.join(self.db_root_dir, f"{db_id}.sqlite"),
        ]
        db_path = next((p for p in candidate_paths if os.path.exists(p)), None)
        if db_path is None:
            return {}
        
        examples: Dict[str, List[Dict[str, Any]]] = {}
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        
        for table in tables:
            try:
                cur.execute(f'SELECT * FROM "{table}" LIMIT {max_rows}')
                rows = cur.fetchall()
                examples[table] = [dict(r) for r in rows]
            except Exception:
                continue
        
        conn.close()
        return examples

    def format_schema_context(
        self,
        schema_df: pd.DataFrame,
        tables: List[str],
        selected_columns: Optional[Dict[str, List[str]]] = None,
        sample_rows: Optional[Dict[str, List[Dict[str, Any]]]] = None,
        use_fused_metadata: bool = True,
        max_description_length: int = 200,
        question: Optional[str] = None,
        db_id: Optional[str] = None,
        llm_filter_values: Optional[List[str]] = None,
        skip_pruning: bool = False,
        evidence: Optional[str] = None,
        translation_dict: Optional[Any] = None,  # Dict[str, TableTranslation] from ArabicTranslator
    ) -> str:
        """
        Format schema as Context for the LLM prompt.
        Now supports Evidence-Aware Column Pruning if question/db_id provided.
        """
        # Evidence-aware parsing (Execution Accuracy Plan 3.1)
        evidence_tables = parse_evidence_tables(evidence or "") if evidence else set()
        evidence_columns = get_evidence_columns_flat(evidence or "") if evidence else {}
        
        # 1. Apply Schema Pruning
        filtered_columns = selected_columns
        
        if skip_pruning:
            print(f"  Schema Pruning: SKIPPED (Retry Mode -> All Columns)")
        elif question and db_id and self.db_root_dir:
            try:
                # Lazy import
                from .schema_pruner import SchemaPruner
                pruner = SchemaPruner(self.db_root_dir)
                # Prune and get allowed columns; pass evidence columns as whitelist (Plan 3.1)
                from ccer_pipeline.config import PipelineConfig
                pruned_map = pruner.prune(
                    schema_df,
                    question,
                    db_id,
                    tables,
                    top_k=PipelineConfig().retrieval.top_k,
                    llm_keywords=llm_filter_values,
                    evidence_columns=evidence_columns,
                )
                filtered_columns = pruned_map
                
                # Log stats
                total_cols = len(schema_df[schema_df['table_name'].isin(tables)])
                kept_cols = sum(len(cols) for cols in pruned_map.values())
                print(f"  Schema Pruning: {total_cols} -> {kept_cols} columns (Top-10 + Evidence)")
                
            except Exception as e:
                print(f"[WARN] Pruning failed: {e}")
                
        # 2. Build String (with evidence table hint - Plan 3.1)
        lines = []

        for table in tables:
            if evidence_tables and table in evidence_tables:
                lines.append(f"# Relevant for filters (see Hint/Evidence)")

            # Table header: add Arabic name if available
            table_header = f"### Table: {table}"
            if translation_dict and table in translation_dict:
                ar_table = translation_dict[table].arabic_table_name
                if ar_table and ar_table != table:
                    table_header += f" | العربية: {ar_table}"
            lines.append(table_header)
            
            # Filter to this table
            table_df = schema_df[schema_df["table_name"] == table]
            
            # Apply column filtering if provided
            if selected_columns and table in selected_columns:
                cols_to_include = selected_columns[table]
                table_df = table_df[table_df["column_name"].isin(cols_to_include)]
            
            # Format columns
            for _, row in table_df.iterrows():
                col_name = row.get("column_name", "")
                col_type = row.get("column_type", "")
                
                # Get both description sources
                bird_desc = row.get("column_description", "") or ""
                profile_summary = row.get("profile_summary", "") or ""
                
                # Fuse metadata if enabled
                if use_fused_metadata and profile_summary:
                    if bird_desc:
                        # Combine: "BIRD desc. Profile: LLM summary"
                        description = f"{bird_desc}. Profile: {profile_summary}"
                    else:
                        description = profile_summary
                    # Truncate if too long
                    if len(description) > max_description_length:
                        description = description[:max_description_length - 3] + "..."
                else:
                    description = bird_desc
                
                line = f"  - {col_name}"
                if col_type:
                    line += f" ({col_type})"
                if description:
                    line += f": {description}"

                # Arabic annotation: add Arabic name + Arabic description if translation available
                if translation_dict and table in translation_dict:
                    t_trans = translation_dict[table]
                    if col_name in t_trans.columns:
                        entry = t_trans.columns[col_name]
                        ar_parts = []
                        if entry.arabic_name and entry.arabic_name != col_name:
                            ar_parts.append(entry.arabic_name)
                        if entry.arabic_desc:
                            ar_parts.append(entry.arabic_desc)
                        if ar_parts:
                            line += f" | العربية: {' — '.join(ar_parts)}"

                lines.append(line)
            
            # Add sample rows if available
            if sample_rows and table in sample_rows:
                rows = sample_rows[table]
                if rows:
                    lines.append(f"  Sample rows:")
                    for i, r in enumerate(rows[:2]):  # Limit to 2 samples
                        # No truncation - show full values
                        lines.append(f"    Row {i+1}: {r}")
            
            lines.append("")  # Blank line between tables
        
        return "\n".join(lines)


    def format_fk_relations(
        self,
        fk_graph: nx.DiGraph,
        tables: List[str],
    ) -> str:
        """
        Format foreign key relations as text.
        Updated to match SQL Agent quality (includes Semantic Summaries).
        
        Args:
            fk_graph: FK graph with edges representing relationships
            tables: Table names to include
        
        Returns:
            Formatted FK relations text
        """
        lines = ["## Foreign Key Relations"]
        table_set = set(tables)
        
        # Sort edges for deterministic output
        edges = sorted(fk_graph.edges(data=True))
        
        for u, v, data in edges:
            # Only include edges between selected tables
            u_table = u.split(".")[0] if "." in u else u
            v_table = v.split(".")[0] if "." in v else v
            
            if u_table in table_set and v_table in table_set:
                rel = f"{u} -> {v}"
                
                # REFACTOR: Check for semantic summary in edge data
                summary = data.get("summary", "")
                if summary:
                    rel += f" ({summary})"
                
                lines.append(f"  - {rel}")
        
        if len(lines) == 1:
            lines.append("  (No foreign keys between selected tables)")
        
        return "\n".join(lines)
