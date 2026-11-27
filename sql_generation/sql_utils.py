# ===========================================
# SQL Utilities - Post-Processing Functions
# ===========================================
"""
Utility functions for SQL post-processing.
Includes case-normalization and other fixes.
"""

import re
from typing import Optional


def normalize_case_sensitivity(sql: str) -> str:
    """
    Post-process SQL to add case-insensitive string matching in WHERE/HAVING clauses.
    
    Transforms string comparisons like:
        column = 'Value'  →  LOWER(column) = LOWER('Value')
    
    Only applies to:
    - String literals (single-quoted values)
    - In WHERE, HAVING, WHEN, AND, OR conditions
    - NOT to SELECT columns, table names, or already-lowered expressions
    
    Args:
        sql: Original SQL query
        
    Returns:
        SQL with case-insensitive string comparisons
    """
    if not sql:
        return sql
    
    # Pattern to match: column = 'string' or column <> 'string' or column != 'string'
    # But NOT inside LOWER() already
    # And only after WHERE, HAVING, WHEN, AND, OR
    
    def replace_comparison(match):
        """Replace a single comparison with LOWER() wrapped version."""
        column = match.group(1).strip()
        operator = match.group(2).strip()
        value = match.group(3)
        
        # Skip if already wrapped in LOWER
        if 'LOWER(' in column.upper():
            return match.group(0)
        
        # Skip if it's a numeric comparison disguised as string
        inner_value = value[1:-1]  # Remove quotes
        if inner_value.isdigit():
            return match.group(0)
        
        return f"LOWER({column}) {operator} LOWER({value})"
    
    # Pattern: (column_name) (= or <> or !=) ('string_value')
    # Negative lookbehind to avoid already-wrapped LOWER()
    pattern = r"(?<!LOWER\()(\b[a-zA-Z_][a-zA-Z0-9_.]*)\s*(=|<>|!=)\s*('(?:[^']|'')*')"
    
    # Only apply after WHERE, HAVING, WHEN, AND, OR (case insensitive)
    # Split SQL into parts and only process condition parts
    
    # Find the WHERE/HAVING clause sections
    result = sql
    
    # Simple approach: apply to entire SQL but pattern is restrictive enough
    result = re.sub(pattern, replace_comparison, result, flags=re.IGNORECASE)
    
    return result


def normalize_like_case(sql: str) -> str:
    """
    Normalize LIKE patterns to be case-insensitive using LOWER().
    
    Transforms:
        column LIKE '%Pattern%'  →  LOWER(column) LIKE LOWER('%Pattern%')
    
    Note: SQLite LIKE is already case-insensitive for ASCII,
    but this ensures consistency.
    """
    if not sql:
        return sql
    
    def replace_like(match):
        column = match.group(1).strip()
        not_part = match.group(2) or ""
        like_pattern = match.group(3)
        
        # Skip if already wrapped in LOWER
        if 'LOWER(' in column.upper():
            return match.group(0)
        
        return f"LOWER({column}) {not_part}LIKE LOWER({like_pattern})"
    
    # Pattern: column [NOT] LIKE 'pattern'
    pattern = r"(\b[a-zA-Z_][a-zA-Z0-9_.]*)\s+(NOT\s+)?LIKE\s+('(?:[^']|'')*')"
    
    result = re.sub(pattern, replace_like, sql, flags=re.IGNORECASE)
    
    return result


def apply_sql_fixes(sql: str) -> str:
    """
    Apply all SQL post-processing fixes.
    
    Args:
        sql: Original SQL query
        
    Returns:
        Post-processed SQL
    """
    if not sql:
        return sql
    
    result = sql.strip()
    # Case normalization is available but disabled by default
    # as it can be overly aggressive. Enable per-query if needed:
    # result = normalize_case_sensitivity(result)
    # result = normalize_like_case(result)
    
    return result


def extract_sql_from_response(content: str) -> str:
    """
    Extract SQL query from LLM response.
    
    Handles markdown code blocks, chatty preambles,
    and trailing explanations.
    
    Args:
        content: Raw LLM response text
        
    Returns:
        Cleaned SQL query string
    """
    content = content.strip()
    
    # Remove markdown code blocks
    if "```sql" in content.lower():
        match = re.search(r'```sql\s*(.*?)\s*```', content, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
    
    if "```" in content:
        match = re.search(r'```\s*(.*?)\s*```', content, re.DOTALL)
        if match:
            return match.group(1).strip()
    
    # Aggressive cleanup for chatty models
    # Remove "Here is the SQL:" prefix
    content = re.sub(r'^.*?(SELECT\s+)', r'\1', content, flags=re.DOTALL | re.IGNORECASE)
    
    # Remove "Explanation:" or "Note:" at end
    content = re.split(r'\n\s*(?:Explanation|Note|The query):', content, flags=re.IGNORECASE)[0]
    
    # Look for SELECT statement
    match = re.search(r'(SELECT\s+.*?)(?:;|$)', content, re.DOTALL | re.IGNORECASE)
    if match:
        sql = match.group(1).strip()
        if not sql.endswith(';'):
            sql += ';'
        return sql
    
    # Return as-is if looks like SQL
    if content.upper().startswith(('SELECT', 'WITH', 'INSERT', 'UPDATE', 'DELETE')):
        return content
    
    return ""


