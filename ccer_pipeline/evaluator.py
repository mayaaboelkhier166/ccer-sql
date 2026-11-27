# ===========================================
# CCER Pipeline - Evaluator
# ===========================================

import re
from typing import Dict, List, Tuple, Set, Optional
from dataclasses import dataclass, field
import numpy as np

try:
    import sqlglot
    from sqlglot import exp
    HAS_SQLGLOT = True
except ImportError:
    HAS_SQLGLOT = False


@dataclass
class RetrievalMetrics:
    """Aggregated retrieval metrics for tables."""
    num_questions: int = 0
    num_with_gold: int = 0
    
    macro_recalls: List[float] = field(default_factory=list)
    macro_precisions: List[float] = field(default_factory=list)
    
    total_gold: int = 0
    total_retrieved: int = 0
    total_hits: int = 0
    
    @property
    def macro_recall(self) -> float:
        return float(np.mean(self.macro_recalls)) if self.macro_recalls else 0.0
    
    @property
    def macro_precision(self) -> float:
        return float(np.mean(self.macro_precisions)) if self.macro_precisions else 0.0
    
    @property
    def micro_recall(self) -> float:
        return self.total_hits / self.total_gold if self.total_gold > 0 else 0.0
    
    @property
    def micro_precision(self) -> float:
        return self.total_hits / self.total_retrieved if self.total_retrieved > 0 else 0.0
    
    @property
    def avg_gold_per_question(self) -> float:
        return self.total_gold / self.num_with_gold if self.num_with_gold > 0 else 0.0
    
    @property
    def avg_retrieved_per_question(self) -> float:
        return self.total_retrieved / self.num_with_gold if self.num_with_gold > 0 else 0.0
    
    @property
    def total_false_positives(self) -> int:
        """Number of retrieved tables that are not in gold."""
        return self.total_retrieved - self.total_hits
    
    @property
    def false_positive_rate(self) -> float:
        """FPR = false positives / total retrieved."""
        return self.total_false_positives / self.total_retrieved if self.total_retrieved > 0 else 0.0
    
    @property
    def micro_f1(self) -> float:
        """F1 = 2 * precision * recall / (precision + recall)."""
        p = self.micro_precision
        r = self.micro_recall
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    
    def summary(self, prefix: str = "") -> str:
        return (
            f"{prefix}📊 Retrieval Metrics:\n"
            f"{prefix}  Questions with gold: {self.num_with_gold}\n"
            f"{prefix}  Macro Recall:    {self.macro_recall:.4f}\n"
            f"{prefix}  Macro Precision: {self.macro_precision:.4f}\n"
            f"{prefix}  Micro Recall:    {self.micro_recall:.4f}\n"
            f"{prefix}  Micro Precision: {self.micro_precision:.4f}\n"
            f"{prefix}  Micro F1:        {self.micro_f1:.4f}\n"
            f"{prefix}  FPR:             {self.false_positive_rate:.4f}\n"
            f"{prefix}  Avg gold/q:      {self.avg_gold_per_question:.2f}\n"
            f"{prefix}  Avg retrieved/q: {self.avg_retrieved_per_question:.2f}"
        )


@dataclass
class ColumnMetrics:
    """Aggregated column-level metrics."""
    num_questions: int = 0
    num_with_gold: int = 0
    
    macro_recalls: List[float] = field(default_factory=list)
    macro_precisions: List[float] = field(default_factory=list)
    
    total_gold: int = 0
    total_retrieved: int = 0
    total_hits: int = 0
    
    @property
    def macro_recall(self) -> float:
        return float(np.mean(self.macro_recalls)) if self.macro_recalls else 0.0
    
    @property
    def macro_precision(self) -> float:
        return float(np.mean(self.macro_precisions)) if self.macro_precisions else 0.0
    
    @property
    def micro_recall(self) -> float:
        return self.total_hits / self.total_gold if self.total_gold > 0 else 0.0
    
    @property
    def micro_precision(self) -> float:
        return self.total_hits / self.total_retrieved if self.total_retrieved > 0 else 0.0
    
    @property
    def avg_gold_per_question(self) -> float:
        return self.total_gold / self.num_with_gold if self.num_with_gold > 0 else 0.0
    
    @property
    def avg_retrieved_per_question(self) -> float:
        return self.total_retrieved / self.num_with_gold if self.num_with_gold > 0 else 0.0
    
    @property
    def total_false_positives(self) -> int:
        """Number of retrieved columns that are not in gold."""
        return self.total_retrieved - self.total_hits
    
    @property
    def false_positive_rate(self) -> float:
        """FPR = false positives / total retrieved."""
        return self.total_false_positives / self.total_retrieved if self.total_retrieved > 0 else 0.0
    
    @property
    def micro_f1(self) -> float:
        """F1 = 2 * precision * recall / (precision + recall)."""
        p = self.micro_precision
        r = self.micro_recall
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    
    def summary(self, prefix: str = "") -> str:
        return (
            f"{prefix}📋 Column Metrics:\n"
            f"{prefix}  Questions with gold cols: {self.num_with_gold}\n"
            f"{prefix}  Macro Recall:    {self.macro_recall:.4f}\n"
            f"{prefix}  Macro Precision: {self.macro_precision:.4f}\n"
            f"{prefix}  Micro Recall:    {self.micro_recall:.4f}\n"
            f"{prefix}  Micro Precision: {self.micro_precision:.4f}\n"
            f"{prefix}  Micro F1:        {self.micro_f1:.4f}\n"
            f"{prefix}  FPR:             {self.false_positive_rate:.4f}\n"
            f"{prefix}  Avg gold cols/q:      {self.avg_gold_per_question:.2f}\n"
            f"{prefix}  Avg retrieved cols/q: {self.avg_retrieved_per_question:.2f}"
        )


class Evaluator:
    """Computes retrieval quality metrics for tables and columns."""
    
    @staticmethod
    def extract_gold_tables(sql: str, schema_tables: List[str]) -> List[str]:
        """Extract table names mentioned in gold SQL."""
        if not sql:
            return []
        
        sql_lower = sql.lower()
        gold = []
        for t in schema_tables:
            t_lower = t.lower()
            if re.search(r"\b" + re.escape(t_lower) + r"\b", sql_lower):
                gold.append(t)
        return sorted(set(gold))
    
    @staticmethod
    def extract_gold_columns(
        sql: str, 
        schema_tables: List[str],
        schema_columns: List[Tuple[int, str]],
    ) -> List[Tuple[str, str]]:
        """
        Extract (table, column) pairs from gold SQL.
        
        Uses sqlglot for accurate parsing if available, falls back to regex.
        Returns list of (table_name, column_name) tuples.
        """
        if not sql:
            return []
        
        gold_columns: Set[Tuple[str, str]] = set()
        
        # Build table name lookup
        table_lookup = {t.lower(): t for t in schema_tables}
        
        # Build column lookup: col_lower -> [(table_idx, col_name), ...]
        col_to_tables: Dict[str, List[Tuple[int, str]]] = {}
        for tbl_idx, col_name in schema_columns:
            if tbl_idx == -1:
                continue
            col_lower = col_name.lower()
            if col_lower not in col_to_tables:
                col_to_tables[col_lower] = []
            col_to_tables[col_lower].append((tbl_idx, col_name))
        
        if HAS_SQLGLOT:
            try:
                # Parse SQL with sqlglot
                parsed = sqlglot.parse(sql, read='sqlite')
                for statement in parsed:
                    if statement is None:
                        continue
                    
                    # Extract all column references
                    for col in statement.find_all(exp.Column):
                        col_name = col.name.lower() if col.name else None
                        table_name = col.table.lower() if col.table else None
                        
                        if not col_name:
                            continue
                        
                        if table_name and table_name in table_lookup:
                            # Qualified column: table.column
                            gold_columns.add((table_lookup[table_name], col_name))
                        elif col_name in col_to_tables:
                            # Unqualified column: try to resolve
                            candidates = col_to_tables[col_name]
                            if len(candidates) == 1:
                                # Unique column name
                                tbl_idx, orig_col = candidates[0]
                                gold_columns.add((schema_tables[tbl_idx], orig_col.lower()))
                            else:
                                # Ambiguous: add all possibilities
                                for tbl_idx, orig_col in candidates:
                                    gold_columns.add((schema_tables[tbl_idx], orig_col.lower()))
            except Exception:
                pass  # Fall back to regex
        
        # Fallback: regex-based extraction
        if not gold_columns:
            # Pattern: table.column or just column
            qualified_pattern = r'(\w+)\.(\w+)'
            for match in re.finditer(qualified_pattern, sql, re.IGNORECASE):
                tbl, col = match.groups()
                tbl_lower = tbl.lower()
                col_lower = col.lower()
                if tbl_lower in table_lookup and col_lower in col_to_tables:
                    gold_columns.add((table_lookup[tbl_lower], col_lower))
        
        return sorted(gold_columns)
    
    @staticmethod
    def get_retrieved_columns(
        schema_selection: Optional[Dict[str, List[str]]],
        retrieved_tables: List[str],
        schema_df,  # pandas DataFrame
    ) -> List[Tuple[str, str]]:
        """
        Get (table, column) pairs from retrieval output.
        
        If schema_selection is provided (LLM selected), use those columns.
        Otherwise, use all columns from retrieved tables.
        """
        retrieved_columns: Set[Tuple[str, str]] = set()
        
        if schema_selection:
            # LLM selected specific columns
            for table, columns in schema_selection.items():
                for col in columns:
                    retrieved_columns.add((table, col.lower()))
        else:
            # No LLM selection: use all columns from retrieved tables
            for table in retrieved_tables:
                sub = schema_df[schema_df["table_name"] == table]
                for _, row in sub.iterrows():
                    retrieved_columns.add((table, row["column_name"].lower()))
        
        return sorted(retrieved_columns)
    
    @staticmethod
    def compute_single(
        gold_items: List,
        retrieved_items: List,
    ) -> Tuple[List, float, float]:
        """
        Compute metrics for a single question.
        
        Returns:
            Tuple of (hits, recall, precision)
        """
        n_gold = len(gold_items)
        n_ret = len(retrieved_items)
        
        if n_gold == 0:
            return [], 0.0, 0.0
        
        gold_set = set(gold_items)
        ret_set = set(retrieved_items)
        hits = sorted(gold_set.intersection(ret_set))
        n_hits = len(hits)
        
        recall = n_hits / n_gold
        precision = n_hits / n_ret if n_ret > 0 else 0.0
        
        return hits, recall, precision
    
    def update_table_metrics(
        self,
        metrics: RetrievalMetrics,
        gold_tables: List[str],
        retrieved_tables: List[str],
    ) -> Tuple[List[str], float, float]:
        """Update aggregate table metrics."""
        hits, recall, precision = self.compute_single(gold_tables, retrieved_tables)
        
        n_gold = len(gold_tables)
        n_ret = len(retrieved_tables)
        n_hits = len(hits)
        
        metrics.num_questions += 1
        
        if n_gold > 0:
            metrics.num_with_gold += 1
            metrics.macro_recalls.append(recall)
            metrics.macro_precisions.append(precision)
            metrics.total_gold += n_gold
            metrics.total_retrieved += n_ret
            metrics.total_hits += n_hits
        
        return hits, recall, precision
    
    def update_column_metrics(
        self,
        metrics: ColumnMetrics,
        gold_columns: List[Tuple[str, str]],
        retrieved_columns: List[Tuple[str, str]],
    ) -> Tuple[List[Tuple[str, str]], float, float]:
        """Update aggregate column metrics."""
        hits, recall, precision = self.compute_single(gold_columns, retrieved_columns)
        
        n_gold = len(gold_columns)
        n_ret = len(retrieved_columns)
        n_hits = len(hits)
        
        metrics.num_questions += 1
        
        if n_gold > 0:
            metrics.num_with_gold += 1
            metrics.macro_recalls.append(recall)
            metrics.macro_precisions.append(precision)
            metrics.total_gold += n_gold
            metrics.total_retrieved += n_ret
            metrics.total_hits += n_hits
        
        return hits, recall, precision
    
    # Backward compatibility
    def update_metrics(
        self,
        metrics: RetrievalMetrics,
        gold_tables: List[str],
        retrieved_tables: List[str],
    ) -> Tuple[List[str], float, float]:
        """Backward compatible alias for update_table_metrics."""
        return self.update_table_metrics(metrics, gold_tables, retrieved_tables)
