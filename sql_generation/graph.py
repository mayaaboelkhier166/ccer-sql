# ===========================================
# LangGraph SQL Agent Workflow
# ===========================================
"""
Defines the LangGraph workflow with nodes and edges.
Implements the Execute → Reflect → Refine loop.
"""

from typing import Literal
from langgraph.graph import StateGraph, END

from sql_generation.state import SQLAgentState
from sql_generation.nodes import (
    schema_retrieval_node,
    # schema_linking_node,
    sql_generation_node,
    execution_node,
    ranking_node,
    refinement_node,
)





def route_after_execution(state: SQLAgentState) -> Literal["ranking", "refinement"]:
    """Route after execution based on success/failure."""
    results = state.get("candidate_results", [])
    
    # If any succeeded, go to ranking
    for r in results:
        if r.get("success"):
            return "ranking"
    
    # All failed
    return "refinement"


def route_after_ranking(state: SQLAgentState) -> Literal["done", "refinement"]:
    """Route after ranking based on whether we found a good result."""
    if state.get("best_sql") and state.get("final_status") == "success":
        return "done"
    return "refinement"


def route_after_refinement(state: SQLAgentState) -> Literal["schema_retrieval", "sql_generation", "execution", "done"]:
    """Route after refinement based on what was refined."""
    # Check max attempts
    if state.get("attempts", 0) >= state.get("max_attempts", 3):
        return "done"
    
    stage = state.get("current_stage", "sql_generation")
    
    if stage == "sql_generation":
        return "sql_generation"
    elif stage == "execution":
        return "execution"
    elif stage == "schema_retrieval":
        return "schema_retrieval"
    else:
        return "sql_generation"


def create_sql_agent() -> StateGraph:
    """
    Create the LangGraph SQL agent workflow.
    
    The workflow follows this pattern:
    1. Schema Retrieval (CCER)
    2. Schema Linking (Kimi K2)
    3. SQL Generation (Ensemble: Kimi + GPT-OSS + Llama-3.3)
    4. Execution (SQLite)
    5. Ranking (GPT-OSS-120B)
    6. Refinement (if needed, Kimi-K2)
    
    Returns:
        Compiled StateGraph
    """
    # Create workflow
    workflow = StateGraph(SQLAgentState)
    
    # Add nodes
    workflow.add_node("schema_retrieval", schema_retrieval_node)
    # workflow.add_node("schema_linking", schema_linking_node)  # Deprecated
    workflow.add_node("sql_generation", sql_generation_node)
    workflow.add_node("execution", execution_node)
    workflow.add_node("ranking", ranking_node)
    workflow.add_node("refinement", refinement_node)
    
    # Set entry point
    workflow.set_entry_point("schema_retrieval")
    
    # Add edges
    # Schema retrieval -> SQL Generation (Directly)
    workflow.add_edge("schema_retrieval", "sql_generation")
    
    # SQL generation -> Execution (always)
    workflow.add_edge("sql_generation", "execution")
    
    # Execution -> Ranking or Refinement (conditional)
    workflow.add_conditional_edges(
        "execution",
        route_after_execution,
        {
            "ranking": "ranking",
            "refinement": "refinement",
        }
    )
    
    # Ranking -> Done or Refinement (conditional)
    workflow.add_conditional_edges(
        "ranking",
        route_after_ranking,
        {
            "done": END,
            "refinement": "refinement",
        }
    )
    
    # Refinement -> Schema retrieval, SQL generation, Execution, or Done (conditional)
    workflow.add_conditional_edges(
        "refinement",
        route_after_refinement,
        {
            "schema_retrieval": "schema_retrieval",
            "sql_generation": "sql_generation",
            "execution": "execution",
            "done": END,
        }
    )
    
    return workflow.compile()


# Create default agent instance
_default_agent = None


def get_sql_agent() -> StateGraph:
    """Get or create the default SQL agent."""
    global _default_agent
    if _default_agent is None:
        _default_agent = create_sql_agent()
    return _default_agent
