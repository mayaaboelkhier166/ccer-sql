import os
import sqlite3
import re
import pandas as pd
from typing import List, Dict, Set, Optional
from collections import defaultdict
from .embeddings import EmbeddingModels

STOP_WORDS = {
    'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 
    'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 
    'did', 'will', 'would', 'shall', 'should', 'can', 'could', 'may', 'might', 'must', 
    'please', 'list', 'show', 'tell', 'me', 'what', 'which', 'who', 'whom', 'whose', 
    'where', 'when', 'why', 'how', 'many', 'much', 'count', 'sum', 'avg', 'average', 
    'min', 'minimum', 'max', 'maximum', 'lowest', 'highest', 'top', 'bottom', 'total',
    'select', 'from', 'where', 'group', 'order', 'limit', 'greater', 'less', 'than'
}

# Arabic stop words (common question words, prepositions, conjunctions)
ARABIC_STOP_WORDS = {
    'ما', 'هو', 'هي', 'من', 'في', 'على', 'إلى', 'عن', 'مع', 'هل', 'أي', 'كم',
    'لا', 'لم', 'لن', 'قد', 'كل', 'بعض', 'أن', 'إن', 'كان', 'يكون', 'التي',
    'الذي', 'الذين', 'هذا', 'هذه', 'ذلك', 'تلك', 'أو', 'ثم', 'حتى', 'بين',
    'أكثر', 'أقل', 'أعلى', 'أدنى', 'عدد', 'كيف', 'متى', 'أين', 'لماذا',
    'حسب', 'حيث', 'منذ', 'خلال', 'بعد', 'قبل', 'فوق', 'تحت',
}

class SchemaPruner:
    """
    Implements 'Safe Column Pruning' to reduce context size.
    Strategy:
    1. Always Keep: Primary Keys & Foreign Keys (Structural Safety)
    2. Always Keep: Columns matching value keywords from question (Evidence Safety)
    3. Select Top-K: Remaining columns by semantic relevance (BGE Reranker)
    """
    
    def __init__(self, db_root_dir: str, embedding_models: EmbeddingModels = None):
        self.db_root_dir = db_root_dir
        # Lazy load models if not provided
        self.models = embedding_models
        
    def _get_reranker(self):
        if self.models:
            return self.models.reranker
        # Fallback internal load if needed (avoid if possible)
        from .config import PipelineConfig
        config = PipelineConfig()
        return EmbeddingModels(
            schema_model=config.models.schema_embed_model,
            query_model=config.models.query_embed_model,
            reranker_model=config.models.reranker_model
        ).reranker

    def extract_tokens(self, text: str) -> Set[str]:
        if not isinstance(text, str):
            return set()
        t = text.lower()
        t = re.sub(r'[^\w\s]', ' ', t)
        words = set(t.split())
        return {w for w in words if len(w) > 2 and w not in STOP_WORDS}

    def extract_arabic_tokens(self, text: str) -> Set[str]:
        """Extract Arabic keywords from text (Unicode range 0600-06FF)."""
        if not isinstance(text, str):
            return set()
        # Extract Arabic word sequences
        arabic_words = re.findall(r'[\u0600-\u06FF]+', text)
        # Filter stop words and very short words
        return {w for w in arabic_words if len(w) > 2 and w not in ARABIC_STOP_WORDS}

    def _scan_for_value_matches(
        self, db_id: str, tables: List[str],
        keywords: Set[str], arabic_keywords: Set[str] = None,
    ) -> Dict[str, Set[str]]:
        """
        Scans text columns in the DB for keyword matches.
        Supports both English (token-based) and Arabic (substring LIKE) matching.
        Optimization: Scans only first 500 distinct values per column.
        """
        matches = defaultdict(set)
        if not keywords and not arabic_keywords:
            return matches
            
        db_path = os.path.join(self.db_root_dir, db_id, f"{db_id}.sqlite")
        if not os.path.exists(db_path):
             # Try alternate path structure
             db_path = os.path.join(self.db_root_dir, f"{db_id}.sqlite")
             if not os.path.exists(db_path):
                 return matches

        try:
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()
            
            for table in tables:
                try:
                    # Find Text Columns
                    cursor.execute(f"PRAGMA table_info('{table}')")
                    cols = cursor.fetchall()
                    text_cols = [c[1] for c in cols if 'CHAR' in c[2].upper() or 'TEXT' in c[2].upper()]
                    
                    for col in text_cols:
                        cursor.execute(f'SELECT DISTINCT "{col}" FROM "{table}" LIMIT 500')
                        rows = cursor.fetchall()
                        
                        # English token-based matching
                        if keywords:
                            col_text = " ".join([str(r[0]) for r in rows if r[0]])
                            col_tokens = self.extract_tokens(col_text)
                            if not keywords.isdisjoint(col_tokens):
                                matches[table].add(col)
                                continue  # Already matched, skip Arabic check
                        
                        # Arabic substring matching (LIKE-style)
                        if arabic_keywords:
                            col_values = [str(r[0]) for r in rows if r[0]]
                            col_blob = " ".join(col_values)
                            for ar_kw in arabic_keywords:
                                if ar_kw in col_blob:
                                    matches[table].add(col)
                                    break
                except Exception:
                    continue
            conn.close()
        except Exception as e:
            print(f"⚠️ Value Scan Error {db_id}: {e}")
            
        return matches

    def prune(self, 
             schema_df: pd.DataFrame, 
             question: str, 
             db_id: str, 
             tables: List[str], 
             top_k: int = 10,
             llm_keywords: List[str] = None,
             translation_dict: Dict = None,
             arabic_config = None,
             evidence_columns: Optional[Dict[str, Set[str]]] = None) -> Dict[str, List[str]]:
        """
        Returns a dictionary of {table_name: [list_of_kept_columns]}
        Uses Arabic column names/descriptions for reranking when available.
        Always returns English column names for SQL generation.
        """
        reranker = self._get_reranker()
        if not reranker:
            # Fallback: Return all columns if model fails
            return {t: [] for t in tables} # Empty list means "All" in some contexts? No, strict listing.
            # Actually, context_builder expects strict list or None.
            # If we return None, it might default to all.
            # Let's try to return all.
            return {t: schema_df[schema_df['table_name'] == t]['column_name'].tolist() for t in tables}

        # 1. Build Whitelist (PK + FK)
        whitelist = defaultdict(set)
        
        # Filter schema_df for selected tables
        # schema_df columns: [column_id, column_name, column_type, primary_key, description, foreign_key, table_name, ...]
        # Note: We need to check column names from schema_df
        
        relevant_df = schema_df[schema_df['table_name'].isin(tables)]
        
        for _, row in relevant_df.iterrows():
            tbl = row['table_name']
            col = row['column_name']
            
            # Keep PKs and FKs (schema_indexer stores this as 'is_key')
            if row.get('is_key') == True or row.get('primary_key') == 1 or row.get('is_primary_key') == True:
                whitelist[tbl].add(col)
                
            # Keep FKs from explicit foreign_key column if present
            if 'foreign_key' in row and pd.notna(row['foreign_key']) and row['foreign_key']:
                 whitelist[tbl].add(col)

        # 1b. Evidence-mentioned columns (Execution Accuracy Plan 3.1): always keep
        if evidence_columns:
            for tbl, cols in evidence_columns.items():
                if tbl not in tables:
                    continue
                valid_cols = set(relevant_df[relevant_df["table_name"] == tbl]["column_name"])
                for c in cols:
                    if c in valid_cols:
                        whitelist[tbl].add(c)

        # 2. Value Scanning Whitelist (bilingual: English + Arabic)
        if llm_keywords:
            keywords = {kw.lower().strip() for kw in llm_keywords if kw}
        else:
            keywords = self.extract_tokens(question)
        
        # Extract Arabic keywords from the question
        arabic_kws = self.extract_arabic_tokens(question)
            
        value_matches = self._scan_for_value_matches(db_id, tables, keywords, arabic_kws)
        
        for t, cols in value_matches.items():
            whitelist[t].update(cols)
            
        # 3. Semantic Reranking
        candidates = []
        kept_candidates = []
        
        for _, row in relevant_df.iterrows():
            tbl = row['table_name']
            col = row['column_name']
            desc = row.get('description', '')
            
            full_name = f"{tbl}.{col}"
            is_kept = col in whitelist[tbl]
            
            # Build reranker text: use Arabic when available for better matching
            use_arabic = (
                arabic_config
                and arabic_config.enabled
                and arabic_config.enable_arabic_columns
                and translation_dict
                and tbl in translation_dict
                and col in translation_dict[tbl].columns
            )
            
            if use_arabic:
                trans = translation_dict[tbl]
                entry = trans.columns[col]
                text = f"{trans.arabic_table_name}.{entry.arabic_name}"
                if entry.arabic_desc:
                    text += f": {entry.arabic_desc}"
            else:
                text = full_name
                if isinstance(desc, str) and desc:
                    text += f": {desc}"
                
            item = {
                "full_name": full_name,
                "table": tbl,
                "col": col,  # Always English for SQL generation
                "text": text,
                "is_kept": is_kept
            }
            
            if is_kept:
                kept_candidates.append(item)
            else:
                candidates.append(item)
                
        # Score remaining candidates PER TABLE to prevent one table from consuming entire budget
        if candidates:
            pairs = [[question, c['text']] for c in candidates]
            scores = reranker.predict(pairs)
            for i, c in enumerate(candidates):
                c['score'] = float(scores[i])
            
            # Group by table and take Top-K per table
            table_groups = defaultdict(list)
            for c in candidates:
                table_groups[c['table']].append(c)
            
            top_semantic = []
            for tbl, tbl_candidates in table_groups.items():
                tbl_candidates.sort(key=lambda x: x['score'], reverse=True)
                top_semantic.extend(tbl_candidates[:top_k])
        else:
            top_semantic = []
            
        # 4. Final Selection
        final_selection = defaultdict(set)
        
        for c in kept_candidates + top_semantic:
            final_selection[c['table']].add(c['col'])
            
        return {t: list(cols) for t, cols in final_selection.items()}
