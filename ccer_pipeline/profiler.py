# ===========================================
# CCER Pipeline - Database Profiler
# ===========================================
"""
Profiles database columns to extract statistics that help LLMs understand
column contents. Inspired by AT&T's "Automatic Metadata Extraction for Text-to-SQL".

Key stats collected:
- NULL vs non-NULL counts
- Distinct value count
- Min/max values  
- Top-K most common values
- Shape info (length, character types)
"""

import sqlite3
import re
import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path


@dataclass
class ColumnProfile:
    """Statistics about a single column."""
    table_name: str
    column_name: str
    
    # Basic stats
    total_count: int = 0
    null_count: int = 0
    distinct_count: int = 0
    
    # Value range
    min_value: Optional[str] = None
    max_value: Optional[str] = None
    
    # Top-K values: [(value, count), ...]
    top_k_values: List[Tuple[str, int]] = field(default_factory=list)
    
    # Shape analysis
    min_length: Optional[int] = None
    max_length: Optional[int] = None
    is_numeric: bool = False
    is_date_like: bool = False
    common_prefix: Optional[str] = None
    
    # AT&T Implicit Join Discovery
    minhash_signature: Optional[List[int]] = None
    
    # Column type from schema
    column_type: str = ""
    
    @property
    def null_percentage(self) -> float:
        """Percentage of NULL values."""
        if self.total_count == 0:
            return 0.0
        return (self.null_count / self.total_count) * 100
    
    @property
    def is_unique(self) -> bool:
        """True if all non-NULL values are unique."""
        non_null = self.total_count - self.null_count
        return non_null > 0 and self.distinct_count == non_null
    
    @property
    def is_constant(self) -> bool:
        """True if column has only one distinct value."""
        return self.distinct_count == 1


class DatabaseProfiler:
    """
    Profiles SQLite database columns to extract useful statistics.
    
    DESIGNED FOR FREE LLM QUOTA:
    - Profiles are cached to avoid repeated LLM calls
    - skip_patterns avoids profiling obvious columns (IDs, FKs)
    - max_columns limits total LLM calls per database
    
    Usage:
        profiler = DatabaseProfiler()
        profile = profiler.profile_column(db_path, "frpm", "CDSCode")
        text = profiler.profile_to_text(profile)
    """
    
    def __init__(
        self, 
        top_k: int = 10, 
        sample_limit: int = 10000,
        skip_patterns: tuple = ("*_id", "id", "*_pk", "*_fk", "rowid"),
    ):
        """
        Args:
            top_k: Number of top values to collect
            sample_limit: Max rows to scan for profiling (for large tables)
            skip_patterns: Column patterns to skip (saves LLM calls)
        """
        self.top_k = top_k
        self.sample_limit = sample_limit
        self.skip_patterns = skip_patterns
    
    def should_skip_column(self, column_name: str) -> bool:
        """
        Check if a column should be skipped based on naming patterns.
        
        Skipping ID columns saves LLM quota since their meaning is obvious.
        """
        col_lower = column_name.lower()
        
        for pattern in self.skip_patterns:
            pattern_lower = pattern.lower()
            
            if pattern_lower.startswith("*") and pattern_lower.endswith("*"):
                # Contains pattern
                if pattern_lower[1:-1] in col_lower:
                    return True
            elif pattern_lower.startswith("*"):
                # Ends with pattern
                if col_lower.endswith(pattern_lower[1:]):
                    return True
            elif pattern_lower.endswith("*"):
                # Starts with pattern
                if col_lower.startswith(pattern_lower[:-1]):
                    return True
            else:
                # Exact match
                if col_lower == pattern_lower:
                    return True
        
        return False
    
    def profile_column(
        self,
        db_path: str,
        table_name: str,
        column_name: str,
    ) -> ColumnProfile:
        """
        Profile a single column.
        
        Args:
            db_path: Path to SQLite database
            table_name: Table name
            column_name: Column name
            
        Returns:
            ColumnProfile with statistics
        """
        profile = ColumnProfile(table_name=table_name, column_name=column_name)
        
        if not Path(db_path).exists():
            return profile
        
        try:
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()
            
            # Get column type from schema
            profile.column_type = self._get_column_type(cursor, table_name, column_name)
            
            # Skip BLOB columns
            if "BLOB" in profile.column_type.upper():
                conn.close()
                return profile
            
            # Escape identifiers
            table_esc = f'"{table_name}"'
            col_esc = f'"{column_name}"'
            
            # Basic counts
            cursor.execute(f"SELECT COUNT(*) FROM {table_esc}")
            profile.total_count = cursor.fetchone()[0]
            
            if profile.total_count == 0:
                conn.close()
                return profile
            
            cursor.execute(f"SELECT COUNT(*) FROM {table_esc} WHERE {col_esc} IS NULL")
            profile.null_count = cursor.fetchone()[0]
            
            cursor.execute(f"SELECT COUNT(DISTINCT {col_esc}) FROM {table_esc}")
            profile.distinct_count = cursor.fetchone()[0]
            
            # Min/Max (for non-NULL values)
            cursor.execute(f"SELECT MIN({col_esc}), MAX({col_esc}) FROM {table_esc} WHERE {col_esc} IS NOT NULL")
            row = cursor.fetchone()
            if row:
                profile.min_value = str(row[0]) if row[0] is not None else None
                profile.max_value = str(row[1]) if row[1] is not None else None
            
            # Top-K values
            cursor.execute(f"""
                SELECT {col_esc}, COUNT(*) as cnt 
                FROM {table_esc} 
                WHERE {col_esc} IS NOT NULL
                GROUP BY {col_esc}
                ORDER BY cnt DESC
                LIMIT {self.top_k}
            """)
            profile.top_k_values = [(str(r[0]), r[1]) for r in cursor.fetchall()]
            
            # Shape and Minhash analysis on sample
            cursor.execute(f"""
                SELECT {col_esc} FROM {table_esc} 
                WHERE {col_esc} IS NOT NULL 
                LIMIT {self.sample_limit}
            """)
            sample_values = [str(r[0]) for r in cursor.fetchall() if r[0] is not None]
            
            if sample_values:
                self._analyze_shape(profile, sample_values)
                profile.minhash_signature = self._compute_minhash(sample_values)
            
            conn.close()
            
        except Exception as e:
            # Silently fail - return empty profile
            pass
        
        return profile
    
    def _get_column_type(self, cursor: sqlite3.Cursor, table: str, column: str) -> str:
        """Get column type from PRAGMA table_info."""
        try:
            cursor.execute(f'PRAGMA table_info("{table}")')
            for row in cursor.fetchall():
                if row[1] == column:
                    return row[2] or ""
        except Exception:
            pass
        return ""
    
    def _analyze_shape(self, profile: ColumnProfile, values: List[str]) -> None:
        """Analyze value shapes (lengths, patterns)."""
        if not values:
            return
        
        # Length analysis
        lengths = [len(v) for v in values]
        profile.min_length = min(lengths)
        profile.max_length = max(lengths)
        
        # Numeric check
        numeric_count = sum(1 for v in values if self._is_numeric(v))
        profile.is_numeric = numeric_count > len(values) * 0.9
        
        # Date-like check
        date_count = sum(1 for v in values if self._is_date_like(v))
        profile.is_date_like = date_count > len(values) * 0.5
        
        # Common prefix (if uniform length and >50% share prefix)
        if profile.min_length == profile.max_length and profile.min_length > 3:
            prefix = self._find_common_prefix(values[:100])
            if prefix and len(prefix) >= 2:
                profile.common_prefix = prefix
    
    def _is_numeric(self, value: str) -> bool:
        """Check if value looks numeric."""
        try:
            float(value.replace(",", "").replace(" ", ""))
            return True
        except (ValueError, TypeError):
            return bool(re.match(r'^[\d\s,\.\-\+]+$', value))
    
    def _is_date_like(self, value: str) -> bool:
        """Check if value looks like a date."""
        date_patterns = [
            r'\d{4}-\d{2}-\d{2}',  # YYYY-MM-DD
            r'\d{2}/\d{2}/\d{4}',  # MM/DD/YYYY
            r'\d{4}/\d{2}/\d{2}',  # YYYY/MM/DD
            r'\d{2}-\d{2}-\d{4}',  # DD-MM-YYYY
        ]
        return any(re.search(p, value) for p in date_patterns)
    
    def _find_common_prefix(self, values: List[str]) -> Optional[str]:
        """Find common prefix among values."""
        if not values:
            return None
        
        prefix = values[0]
        for v in values[1:]:
            while prefix and not v.startswith(prefix):
                prefix = prefix[:-1]
            if not prefix:
                return None
        
        return prefix if len(prefix) >= 2 else None

    def _compute_minhash(self, values: List[str], num_hashes: int = 50) -> List[int]:
        """
        Compute a Minhash sketch for a collection of values.
        Uses md5 with varying salts to create different hash functions.
        This provides O(1) space signatures for fast Jaccard resemblance comparison.
        """
        if not values:
            return []
            
        unique_vals = set(values)
        signature = []
        
        for i in range(num_hashes):
            min_h = float('inf')
            salt = str(i).encode('utf-8')
            for val in unique_vals:
                # Hash the salt + value to simulate different hash functions
                h = int(hashlib.md5(salt + val.encode('utf-8')).hexdigest()[:8], 16)
                if h < min_h:
                    min_h = h
            signature.append(min_h)
            
        return signature
    
    def profile_to_text(self, profile: ColumnProfile) -> str:
        """
        Convert profile to English text description for LLM context.
        
        This is the raw profile text that will be summarized by the LLM.
        """
        parts = []
        
        # Basic info
        parts.append(f"Column {profile.column_name} has {profile.null_count} NULL values out of {profile.total_count} records.")
        
        if profile.distinct_count > 0:
            parts.append(f"There are {profile.distinct_count} distinct values.")
            
            if profile.is_unique:
                parts.append("All values are unique (likely a primary key).")
            elif profile.is_constant:
                parts.append("All values are the same.")
        
        # Range
        if profile.min_value and profile.max_value:
            if profile.min_value == profile.max_value:
                parts.append(f"The only value is '{profile.min_value}'.")
            else:
                parts.append(f"Values range from '{profile.min_value}' to '{profile.max_value}'.")
        
        # Top values
        if profile.top_k_values:
            top_strs = [f"'{v}'" for v, c in profile.top_k_values[:5]]
            parts.append(f"Most common values: {', '.join(top_strs)}.")
        
        # Shape
        if profile.min_length == profile.max_length and profile.min_length:
            parts.append(f"Values are always {profile.min_length} characters long.")
        elif profile.min_length and profile.max_length:
            parts.append(f"Value lengths range from {profile.min_length} to {profile.max_length} characters.")
        
        if profile.is_numeric:
            parts.append("Values appear to be numeric.")
        
        if profile.is_date_like:
            parts.append("Values appear to be dates.")
        
        if profile.common_prefix:
            parts.append(f"Values share a common prefix: '{profile.common_prefix}'.")
        
        return " ".join(parts)
    
    def profile_table(
        self,
        db_path: str,
        table_name: str,
    ) -> Dict[str, ColumnProfile]:
        """
        Profile all columns in a table.
        
        Returns:
            Dict mapping column_name -> ColumnProfile
        """
        profiles = {}
        
        try:
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()
            
            cursor.execute(f'PRAGMA table_info("{table_name}")')
            columns = [row[1] for row in cursor.fetchall()]
            conn.close()
            
            for col in columns:
                profiles[col] = self.profile_column(db_path, table_name, col)
                
        except Exception:
            pass
        
        return profiles
