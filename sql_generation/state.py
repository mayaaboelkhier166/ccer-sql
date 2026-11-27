# ===========================================
# SQL Agent State Schema
# ===========================================
"""
Defines the state that flows through the LangGraph SQL agent.
State is passed between nodes and updated by each node.
"""

from typing import TypedDict, List, Dict, Optional, Tuple, Literal, Any


class CandidateResult(TypedDict):
    """Result of executing a single SQL candidate."""
    sql: str
    success: bool
    rows: Optional[List[Any]]
    row_count: int
    error: Optional[str]


class SQLAgentState(TypedDict, total=False):
    """
    State for the SQL generation agent.
    
    This TypedDict defines all the fields that flow through the LangGraph.
    Fields are organized by pipeline stage.
    """
    
    # ===== Input =====
    question: str           # Natural language question
    evidence: str           # Hint/evidence from BIRD dataset (e.g., "Virtual = 'F' means exclusively virtual")
    db_id: str              # Database identifier
    db_path: str            # Path to SQLite database file
    
    # === SCHEMA (from CCER, dynamically expanded) ===
    full_schema: Optional[Dict]             # Complete database schema
    ccer_ranked_tables: List[Tuple[str, float]]  # (table, score) ranked by CCER
    selected_tables: List[str]              # Currently selected tables
    selected_columns: Dict[str, List[str]]  # {table: [cols]}
    schema_context: str                     # Formatted schema for LLM
    fk_relations: List[Dict]                # Foreign key relationships
    
    # === SCHEMA LINKING ===
    linked_entities: Optional[Dict]         # Mapped NL → schema elements
    
    # === SQL GENERATION (multi-candidate) ===
    sql_candidates: List[str]               # Generated SQL candidates
    sql_history: List[str]                  # ALL previous SQL attempts (memory!)
    error_history: List[str]                # ALL previous errors (memory!) associated with attempts
    candidate_results: List[CandidateResult]  # Execution results
    candidate_scores: List[float]           # Ranking scores
    
    # === BEST RESULT ===
    best_sql: Optional[str]                 # Best SQL query
    best_result: Optional[List[Any]]        # Result rows
    
    # === ERROR TRACKING ===
    error_type: Optional[Literal[
        "table_missing",
        "column_missing",
        "syntax_error",
        "empty_result",
        "semantic_mismatch",
        "other"
    ]]
    error_message: Optional[str]            # Full error message
    missing_element: Optional[str]          # Extracted missing table/column
    predicted_results: Optional[List[Any]]  # Results from predicted SQL (for self-correction)
    
    # === COLUMN AMBIGUITY TRACKING ===
    filter_values: Optional[Dict[str, str]]           # LLM-extracted {value: description}
    ambiguous_columns: Optional[Dict[str, List[str]]] # {value: [col1, col2, ...]}
    tried_columns: Optional[List[str]]                # Columns already tried in WHERE clause
    
    # === CONTROL FLOW ===
    current_stage: Literal[
        "schema_retrieval",
        "schema_linking", 
        "sql_generation",
        "execution",
        "ranking",
        "refinement",
        "done"
    ]
    attempts: int                           # Current attempt number
    max_attempts: int                       # Maximum retries
    final_status: Literal["success", "partial", "failed", "pending"]


def create_initial_state(
    question: str,
    db_id: str,
    db_path: str,
    evidence: str = "",
    max_attempts: int = 6,  # Synced with SQLGenerationConfig.max_attempts
) -> SQLAgentState:
    """
    Create initial state for a new SQL generation request.
    
    Args:
        question: Natural language question
        db_id: Database identifier
        db_path: Path to SQLite database file
        evidence: Hint/evidence from BIRD dataset
        max_attempts: Maximum refinement attempts
        
    Returns:
        Initialized SQLAgentState
    """
    return SQLAgentState(
        # Input
        question=question,
        evidence=evidence,
        db_id=db_id,
        db_path=db_path,
        
        # Schema (to be filled by schema_retrieval node)
        full_schema=None,
        ccer_ranked_tables=[],
        selected_tables=[],
        selected_columns={},
        schema_context="",
        fk_relations=[],
        
        # Linking
        linked_entities=None,
        
        # SQL Generation
        sql_candidates=[],
        sql_history=[],  # Memory of ALL previous SQL attempts
        error_history=[], # Memory of errors
        candidate_results=[],
        candidate_scores=[],
        
        # Best result
        best_sql=None,
        best_result=None,
        
        # Error tracking
        error_type=None,
        error_message=None,
        missing_element=None,
        
        # Control
        current_stage="schema_retrieval",
        attempts=0,
        max_attempts=max_attempts,
        final_status="pending",
    )
