# ===========================================
# CCER Pipeline - LLM Output Caching
# ===========================================

import os
import json
import hashlib
from typing import Dict, List, Optional, Any
from pathlib import Path


class LLMCache:
    """
    Caches LLM-generated outputs (tags, concepts) to avoid repeated API calls.
    Uses file-based JSON storage with hash keys.
    """
    
    def __init__(self, cache_dir: str = ".ccer_cache", enabled: bool = True):
        self.cache_dir = Path(cache_dir)
        self.enabled = enabled
        
        # Separate caches for different LLM outputs
        self._table_tags: Dict[str, List[str]] = {}
        self._question_tags: Dict[str, List[str]] = {}
        self._concepts: Dict[str, List[str]] = {}
        self._profile_summaries: Dict[str, str] = {}
        
        # Raw profile data cache (avoids re-querying database)
        self._column_profiles: Dict[str, Dict[str, Any]] = {}
        
        # Arabic translation caches
        self._arabic_table_tags: Dict[str, List[str]] = {}
        self._arabic_question_tags: Dict[str, List[str]] = {}
        self._arabic_concepts: Dict[str, List[str]] = {}
        self._arabic_translations: Dict[str, Dict] = {}
        
        if self.enabled:
            self._ensure_cache_dir()
            self._load_caches()
    
    def _ensure_cache_dir(self) -> None:
        """Create cache directory if it doesn't exist."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
    
    def _make_key(self, *args: str) -> str:
        """Create a hash key from input strings."""
        content = "||".join(str(a) for a in args)
        return hashlib.md5(content.encode()).hexdigest()
    
    def _load_caches(self) -> None:
        """Load all caches from disk."""
        self._table_tags = self._load_file("table_tags.json")
        self._question_tags = self._load_file("question_tags.json")
        self._concepts = self._load_file("concepts.json")
        self._profile_summaries = self._load_file("profile_summaries.json")
        self._column_profiles = self._load_file("column_profiles.json")
        # Arabic caches
        self._arabic_table_tags = self._load_file("arabic_table_tags.json")
        self._arabic_question_tags = self._load_file("arabic_question_tags.json")
        self._arabic_concepts = self._load_file("arabic_concepts.json")
        self._arabic_translations = self._load_file("arabic_translations.json")
    
    def _load_file(self, filename: str) -> Dict:
        """Load a single cache file."""
        path = self.cache_dir / filename
        if path.exists():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}
    
    def _save_file(self, filename: str, data: Dict) -> None:
        """Save a single cache file."""
        if not self.enabled:
            return
        path = self.cache_dir / filename
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception:
            pass  # Fail silently on cache write errors
    
    # ----- Table Tags -----
    
    def get_table_tags(
        self, 
        table_name: str, 
        columns: List[str]
    ) -> Optional[List[str]]:
        """Get cached table tags or None if not cached."""
        if not self.enabled:
            return None
        key = self._make_key(table_name, ",".join(columns))
        return self._table_tags.get(key)
    
    def set_table_tags(
        self, 
        table_name: str, 
        columns: List[str], 
        tags: List[str]
    ) -> None:
        """Cache table tags."""
        if not self.enabled:
            return
        key = self._make_key(table_name, ",".join(columns))
        self._table_tags[key] = tags
        self._save_file("table_tags.json", self._table_tags)
    
    # ----- Question Tags -----
    
    def get_question_tags(self, question: str) -> Optional[List[str]]:
        """Get cached question tags or None if not cached."""
        if not self.enabled:
            return None
        key = self._make_key(question)
        return self._question_tags.get(key)
    
    def set_question_tags(self, question: str, tags: List[str]) -> None:
        """Cache question tags."""
        if not self.enabled:
            return
        key = self._make_key(question)
        self._question_tags[key] = tags
        self._save_file("question_tags.json", self._question_tags)
    
    # ----- Concepts -----
    
    def get_concepts(self, question: str) -> Optional[List[str]]:
        """Get cached concepts or None if not cached."""
        if not self.enabled:
            return None
        key = self._make_key(question)
        return self._concepts.get(key)
    
    def set_concepts(self, question: str, concepts: List[str]) -> None:
        """Cache concepts."""
        if not self.enabled:
            return
        key = self._make_key(question)
        self._concepts[key] = concepts
        self._save_file("concepts.json", self._concepts)
    
    # ----- Profile Summaries -----
    
    def get_profile_summary(self, column_key: str) -> Optional[str]:
        """Get cached profile summary or None if not cached."""
        if not self.enabled:
            return None
        return self._profile_summaries.get(column_key)
    
    def set_profile_summary(self, column_key: str, summary: str) -> None:
        """Cache profile summary."""
        if not self.enabled:
            return
        self._profile_summaries[column_key] = summary
        self._save_file("profile_summaries.json", self._profile_summaries)
    
    # ----- Column Profiles (Raw Data) -----
    
    def get_column_profile(self, db_id: str, table: str, column: str) -> Optional[Dict[str, Any]]:
        """Get cached raw profile data or None if not cached."""
        if not self.enabled:
            return None
        key = f"{db_id}.{table}.{column}"
        return self._column_profiles.get(key)
    
    def set_column_profile(self, db_id: str, table: str, column: str, profile_data: Dict[str, Any]) -> None:
        """Cache raw profile data (stats without LLM summary)."""
        if not self.enabled:
            return
        key = f"{db_id}.{table}.{column}"
        self._column_profiles[key] = profile_data
        self._save_file("column_profiles.json", self._column_profiles)
    
    # ----- Arabic Table Tags -----
    
    def get_arabic_table_tags(self, table_name: str, columns: List[str]) -> Optional[List[str]]:
        """Get cached Arabic table tags or None."""
        if not self.enabled:
            return None
        key = self._make_key("ar", table_name, ",".join(columns))
        return self._arabic_table_tags.get(key)
    
    def set_arabic_table_tags(self, table_name: str, columns: List[str], tags: List[str]) -> None:
        """Cache Arabic table tags."""
        if not self.enabled:
            return
        key = self._make_key("ar", table_name, ",".join(columns))
        self._arabic_table_tags[key] = tags
        self._save_file("arabic_table_tags.json", self._arabic_table_tags)
    
    # ----- Arabic Question Tags -----
    
    def get_arabic_question_tags(self, question: str) -> Optional[List[str]]:
        """Get cached Arabic question tags or None."""
        if not self.enabled:
            return None
        key = self._make_key("ar", question)
        return self._arabic_question_tags.get(key)
    
    def set_arabic_question_tags(self, question: str, tags: List[str]) -> None:
        """Cache Arabic question tags."""
        if not self.enabled:
            return
        key = self._make_key("ar", question)
        self._arabic_question_tags[key] = tags
        self._save_file("arabic_question_tags.json", self._arabic_question_tags)
    
    # ----- Arabic Concepts -----
    
    def get_arabic_concepts(self, question: str) -> Optional[List[str]]:
        """Get cached Arabic concepts or None."""
        if not self.enabled:
            return None
        key = self._make_key("ar", question)
        return self._arabic_concepts.get(key)
    
    def set_arabic_concepts(self, question: str, concepts: List[str]) -> None:
        """Cache Arabic concepts."""
        if not self.enabled:
            return
        key = self._make_key("ar", question)
        self._arabic_concepts[key] = concepts
        self._save_file("arabic_concepts.json", self._arabic_concepts)
    
    # ----- Arabic Translations -----
    
    def get_arabic_translation(self, table_name: str, columns: List[str]) -> Optional[Dict]:
        """Get cached Arabic translation for a table or None."""
        if not self.enabled:
            return None
        key = self._make_key("ar_trans", table_name, ",".join(columns))
        return self._arabic_translations.get(key)
    
    def set_arabic_translation(self, table_name: str, columns: List[str], translation: Dict) -> None:
        """Cache Arabic translation for a table."""
        if not self.enabled:
            return
        key = self._make_key("ar_trans", table_name, ",".join(columns))
        self._arabic_translations[key] = translation
        self._save_file("arabic_translations.json", self._arabic_translations)
    
    # ----- Stats -----
    
    def get_stats(self) -> Dict[str, int]:
        """Get cache statistics."""
        return {
            "table_tags": len(self._table_tags),
            "question_tags": len(self._question_tags),
            "concepts": len(self._concepts),
            "profile_summaries": len(self._profile_summaries),
            "column_profiles": len(self._column_profiles),
            "arabic_table_tags": len(self._arabic_table_tags),
            "arabic_question_tags": len(self._arabic_question_tags),
            "arabic_concepts": len(self._arabic_concepts),
            "arabic_translations": len(self._arabic_translations),
        }
    
    def clear(self) -> None:
        """Clear all caches."""
        self._table_tags = {}
        self._question_tags = {}
        self._concepts = {}
        self._profile_summaries = {}
        self._column_profiles = {}
        self._arabic_table_tags = {}
        self._arabic_question_tags = {}
        self._arabic_concepts = {}
        self._arabic_translations = {}
        if self.enabled:
            for f in [
                "table_tags.json", 
                "question_tags.json", 
                "concepts.json", 
                "profile_summaries.json",
                "column_profiles.json",
                "arabic_table_tags.json",
                "arabic_question_tags.json",
                "arabic_concepts.json",
                "arabic_translations.json",
            ]:
                path = self.cache_dir / f
                if path.exists():
                    path.unlink()


