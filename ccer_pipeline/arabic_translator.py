# ===========================================
# CCER Pipeline - Arabic Translation Dictionary
# ===========================================
"""
Translates English column names and descriptions to Arabic using LLM.
Maintains a bidirectional mapping: English↔Arabic.
Results are cached per-database to avoid redundant LLM calls.

Key Constraint: English column names are ALWAYS preserved for SQL generation.
Arabic translations are used ONLY for semantic retrieval/matching.
"""

import json
import os
import re
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

from .cache import LLMCache


@dataclass
class TranslationEntry:
    """A single column's translation."""
    english_name: str
    arabic_name: str
    english_desc: str
    arabic_desc: str


@dataclass
class TableTranslation:
    """Translation dictionary for a single table."""
    english_table_name: str
    arabic_table_name: str
    columns: Dict[str, TranslationEntry]  # keyed by english_name


class ArabicTranslator:
    """
    Translates English schema elements to Arabic using LLM.
    
    Design:
    - Batch translation: 1 LLM call per TABLE (not per column)
    - Cached results via LLMCache
    - Bidirectional lookup: eng→ar and ar→eng
    """
    
    TRANSLATE_PROMPT = """You are a bilingual database documentation expert (English/Arabic).

Given a database table with its English column names and descriptions, translate them to Arabic.

Table name: {table_name}
Columns:
{columns_text}

Return ONLY valid JSON in this exact format:
{{
  "table_name_ar": "اسم الجدول بالعربية",
  "columns": [
    {{"en": "column_name", "ar": "اسم العمود", "desc_ar": "وصف العمود بالعربية"}},
    ...
  ]
}}

Rules:
1. Translate column NAMES to clear, natural Arabic (e.g., "player_name" → "اسم_اللاعب")
2. Translate column DESCRIPTIONS to Arabic. If no description exists, infer from the column name
3. Keep the English column name in the "en" field exactly as given
4. Use underscore style for Arabic column names to match SQL convention"""
    
    def __init__(self, llm_client, cache: Optional[LLMCache] = None):
        """
        Args:
            llm_client: LLMClient instance for translation calls
            cache: LLMCache for persisting translations
        """
        self.llm = llm_client
        self.cache = cache or LLMCache(enabled=False)
        self._translation_cache: Dict[str, TableTranslation] = {}
    
    def translate_table(
        self,
        table_name: str,
        columns: List[str],
        column_descriptions: List[str] = None,
    ) -> TableTranslation:
        """
        Translate a table's schema to Arabic.
        
        Args:
            table_name: English table name
            columns: List of English column names
            column_descriptions: Optional column descriptions
            
        Returns:
            TableTranslation with bidirectional mappings
        """
        # Check in-memory cache
        cache_key = f"ar_trans_{table_name}"
        if cache_key in self._translation_cache:
            return self._translation_cache[cache_key]
        
        # Check persistent cache
        cached = self.cache.get_arabic_translation(table_name, columns)
        if cached is not None:
            translation = self._parse_cached(table_name, cached)
            self._translation_cache[cache_key] = translation
            return translation
        
        # Build LLM prompt
        col_descs = column_descriptions or [""] * len(columns)
        columns_text = "\n".join(
            f"  - {col}" + (f" ({desc})" if desc else "")
            for col, desc in zip(columns, col_descs)
        )
        
        prompt = self.TRANSLATE_PROMPT.format(
            table_name=table_name,
            columns_text=columns_text,
        )
        
        try:
            response = self.llm._chat(
                system_prompt="You are a bilingual translator. Return only valid JSON.",
                user_prompt=prompt,
                temperature=0.2,
                max_tokens=512,
            )
            
            # Parse JSON response
            translation = self._parse_response(table_name, columns, col_descs, response)
            
        except Exception as e:
            # Fallback: use English names as-is with transliterated placeholders
            translation = self._fallback_translation(table_name, columns, col_descs)
        
        # Cache results
        self._translation_cache[cache_key] = translation
        self.cache.set_arabic_translation(
            table_name, columns, self._to_cache_dict(translation)
        )
        
        return translation
    
    def translate_database(
        self,
        db_id: str,
        schema_df,
        config = None,
    ) -> Dict[str, TableTranslation]:
        """
        Translate all tables in a schema DataFrame.
        
        Args:
            db_id: Name of the database (matches schema JSON)
            schema_df: DataFrame with 'table_name', 'column_name', 'column_description'
            config: ArabicConfig containing static_translation_path
            
        Returns:
            Dict mapping table_name → TableTranslation
        """
        # 1. Check for Static Translations
        if config and getattr(config, "static_translation_path", None) and os.path.exists(config.static_translation_path):
            try:
                with open(config.static_translation_path, "r", encoding="utf-8") as f:
                    static_data = json.load(f)
                
                # Find the current DB in the array
                db_schema = next((db for db in static_data if db.get("db_id") == db_id), None)
                if db_schema:
                    result = {}
                    table_names_orig = db_schema.get("table_names_original", [])
                    table_names_ar = db_schema.get("table_names", table_names_orig)
                    
                    # Group columns by table
                    cols_trans = {t: {} for t in table_names_orig}
                    col_orig = db_schema.get("column_names_original", [])
                    col_ar = db_schema.get("column_names", [])
                    col_desc = db_schema.get("column_descriptions", [])
                    
                    for i, (tbl_idx, col_name) in enumerate(col_orig):
                        if tbl_idx < 0: continue # Skip *
                        tbl_name = table_names_orig[tbl_idx]
                        ar_name = col_ar[i][1] if i < len(col_ar) else col_name
                        desc_ar = col_desc[i] if i < len(col_desc) else ""
                        
                        cols_trans[tbl_name][col_name] = TranslationEntry(
                            english_name=col_name,
                            arabic_name=ar_name,
                            english_desc="", # Often missing in static JSON
                            arabic_desc=desc_ar
                        )
                        
                    for i, t in enumerate(table_names_orig):
                        result[t] = TableTranslation(
                            english_table_name=t,
                            arabic_table_name=table_names_ar[i] if i < len(table_names_ar) else t,
                            columns=cols_trans[t]
                        )
                    print(f"  ✅ Loaded static Arabic translations for {db_id}")
                    return result
            except Exception as e:
                print(f"  ⚠️ Could not parse static translation for {db_id}: {e}")
        
        # 2. Fallback to live LLM translation
        result = {}
        for table_name in schema_df["table_name"].unique():
            sub = schema_df[schema_df["table_name"] == table_name]
            columns = sub["column_name"].tolist()
            descriptions = sub["column_description"].tolist() if "column_description" in sub.columns else None
            
            result[table_name] = self.translate_table(
                table_name=table_name,
                columns=columns,
                column_descriptions=descriptions,
            )
        
        return result
    
    def get_arabic_column_text(
        self,
        table_name: str,
        column_name: str,
        translations: Dict[str, TableTranslation],
    ) -> str:
        """
        Get Arabic text for a column (for embedding/reranking).
        
        Returns:
            String like "اسم_الجدول.اسم_العمود: وصف العمود بالعربية"
        """
        if table_name not in translations:
            return f"{table_name}.{column_name}"
        
        trans = translations[table_name]
        if column_name not in trans.columns:
            return f"{trans.arabic_table_name}.{column_name}"
        
        entry = trans.columns[column_name]
        desc = entry.arabic_desc
        ar_text = f"{trans.arabic_table_name}.{entry.arabic_name}"
        if desc:
            ar_text += f": {desc}"
        return ar_text
    
    # ---- Internal Methods ----
    
    def _parse_response(
        self,
        table_name: str,
        columns: List[str],
        col_descs: List[str],
        response: str,
    ) -> TableTranslation:
        """Parse LLM JSON response into TableTranslation."""
        # Extract JSON from response (handle markdown code blocks)
        json_match = re.search(r'\{.*\}', response, re.DOTALL)
        if not json_match:
            return self._fallback_translation(table_name, columns, col_descs)
        
        try:
            data = json.loads(json_match.group())
        except json.JSONDecodeError:
            return self._fallback_translation(table_name, columns, col_descs)
        
        arabic_table = data.get("table_name_ar", table_name)
        
        # Build column mapping
        col_translations = {}
        translated_cols = {c["en"]: c for c in data.get("columns", []) if "en" in c}
        
        for i, col in enumerate(columns):
            desc = col_descs[i] if i < len(col_descs) else ""
            if col in translated_cols:
                tc = translated_cols[col]
                col_translations[col] = TranslationEntry(
                    english_name=col,
                    arabic_name=tc.get("ar", col),
                    english_desc=desc,
                    arabic_desc=tc.get("desc_ar", desc),
                )
            else:
                col_translations[col] = TranslationEntry(
                    english_name=col,
                    arabic_name=col,
                    english_desc=desc,
                    arabic_desc=desc,
                )
        
        return TableTranslation(
            english_table_name=table_name,
            arabic_table_name=arabic_table,
            columns=col_translations,
        )
    
    def _fallback_translation(
        self,
        table_name: str,
        columns: List[str],
        col_descs: List[str],
    ) -> TableTranslation:
        """Fallback: keep English names (still allows system to function)."""
        col_translations = {}
        for i, col in enumerate(columns):
            desc = col_descs[i] if i < len(col_descs) else ""
            col_translations[col] = TranslationEntry(
                english_name=col,
                arabic_name=col,
                english_desc=desc,
                arabic_desc=desc,
            )
        return TableTranslation(
            english_table_name=table_name,
            arabic_table_name=table_name,
            columns=col_translations,
        )
    
    def _to_cache_dict(self, translation: TableTranslation) -> dict:
        """Convert TableTranslation to JSON-serializable dict."""
        return {
            "table_name_ar": translation.arabic_table_name,
            "columns": {
                col: {
                    "ar": entry.arabic_name,
                    "desc_en": entry.english_desc,
                    "desc_ar": entry.arabic_desc,
                }
                for col, entry in translation.columns.items()
            }
        }
    
    def _parse_cached(self, table_name: str, cached: dict) -> TableTranslation:
        """Reconstruct TableTranslation from cached dict."""
        col_translations = {}
        for col, data in cached.get("columns", {}).items():
            col_translations[col] = TranslationEntry(
                english_name=col,
                arabic_name=data.get("ar", col),
                english_desc=data.get("desc_en", ""),
                arabic_desc=data.get("desc_ar", ""),
            )
        return TableTranslation(
            english_table_name=table_name,
            arabic_table_name=cached.get("table_name_ar", table_name),
            columns=col_translations,
        )
