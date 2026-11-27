# ===========================================
# Evidence Parsing (Execution Accuracy Plan)
# ===========================================
"""
Lightweight parsing of BIRD-style evidence to extract:
- Tables mentioned (e.g. "in the table frpm", "in frpm")
- Columns mentioned (e.g. "frpm.`Charter School (Y/N)`", "`District Name`")
Used for: table boosting in retrieval, column whitelist in pruning, refinement hints.
"""

import re
from typing import Set, Dict


def parse_evidence_tables(evidence: str) -> Set[str]:
    """
    Parse evidence for table names. Returns lowercase table names.
    Patterns: "in the table X", " in X", "table X", "from X ", "X.`column`".
    """
    if not evidence or not isinstance(evidence, str):
        return set()
    text = evidence.strip()
    tables = set()
    # "in the table frpm" / "in table frpm"
    for m in re.finditer(r"\b(?:in\s+(?:the\s+)?table|table)\s+(\w+)", text, re.I):
        tables.add(m.group(1).lower())
    # "in frpm" (short form, avoid single letters)
    for m in re.finditer(r"\bin\s+([a-z][a-z0-9_]{1,30})\b", text, re.I):
        tables.add(m.group(1).lower())
    # "frpm.`Column`" or "schools.column" -> table name before the dot
    for m in re.finditer(r"\b([a-z][a-z0-9_]{1,30})\s*\.\s*[`\w]", text, re.I):
        tables.add(m.group(1).lower())
    return tables


def parse_evidence_columns(evidence: str) -> Dict[str, Set[str]]:
    """
    Parse evidence for table.column pairs. Returns dict table -> set of column names.
    Patterns: "table.`Column Name`", "table.ColumnName", "`Column Name` = value".
    """
    if not evidence or not isinstance(evidence, str):
        return {}
    text = evidence.strip()
    # table.`Column Name` or table.`Column`
    table_col = {}
    for m in re.finditer(r"\b([a-z][a-z0-9_]*)\s*\.\s*`([^`]+)`", text, re.I):
        t, c = m.group(1).lower(), m.group(2).strip()
        if t not in table_col:
            table_col[t] = set()
        table_col[t].add(c)
    # Standalone `Column Name` (no table) - we don't assign to a table here; caller can use with evidence_tables
    for m in re.finditer(r"`([^`]+)`", text):
        col = m.group(1).strip()
        if len(col) > 1 and " " in col or col[0].isupper():  # likely a column name
            # Put in a generic "evidence" key so pruner can still whitelist by column name match
            if "_standalone" not in table_col:
                table_col["_standalone"] = set()
            table_col["_standalone"].add(col)
    return table_col


def get_evidence_columns_flat(evidence: str) -> Dict[str, Set[str]]:
    """
    Same as parse_evidence_columns but normalized for pruner:
    - Drops _standalone (pruner will match by column name in schema).
    - Returns dict table_name -> set(column_name).
    """
    parsed = parse_evidence_columns(evidence)
    out = {}
    for tbl, cols in parsed.items():
        if tbl == "_standalone":
            continue
        out[tbl] = cols
    return out
