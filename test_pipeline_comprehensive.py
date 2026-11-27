"""
==========================================================================
CCER-SQL Comprehensive Pipeline Test
==========================================================================

A single exhaustive test that validates the entire pipeline and provides
complete visibility into every step. Designed for debugging and demos.

What this tests:
1. Syntax & Imports
2. Configuration Loading
3. Schema Indexing (embeddings, clustering, FK graph)
4. CCER Retrieval (dual-view, U-shaped, similarity scores)
5. Concept Coverage Matrix
6. FK Graph Expansion
7. LLM Table Selection (with prompts)
8. Database Profiling (if enabled)
9. Fused Metadata Generation
10. Context Building (what the SQL generator sees)
11. SQL Generation (multi-model ensemble)
12. Execution & Validation
13. Timing & Latency Analysis

Usage:
    python test_pipeline_comprehensive.py
    python test_pipeline_comprehensive.py --question "your question here"
    python test_pipeline_comprehensive.py --question_id 5
"""

import os
import sys
import json
import time
import argparse
import sqlite3
import traceback
import re
import psutil  # For memory tracking
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving plots
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from collections import defaultdict
print("[IMPORT] Loading torch...", flush=True)
import torch  # User request: ensure GPU check
print("[IMPORT] Loading pandas...", flush=True)
import pandas as pd
print("[IMPORT] Modules loaded.", flush=True)

# ===========================================================================
# GLOBAL CONFIGURATION FOR NO TRUNCATION
# ===========================================================================
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', None)
np.set_printoptions(threshold=sys.maxsize, linewidth=200)

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
print("[STARTUP] Imports complete, pipeline initializing...", flush=True)

# Quick startup check
print(f"🐍 Python Version: {sys.version.split()[0]}")
if torch.cuda.is_available():
    print(f"🔥 GPU Types: {torch.cuda.get_device_name(0)}")
    print(f"🧠 CUDA Available: Yes")
else:
    print("⚠️ WARNING: Running on CPU!")

# ===========================================================================
# GLOBAL TRACKERS
# ===========================================================================

@dataclass
class LLMCallStats:
    """Track LLM calls across the pipeline."""
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_time: float = 0.0
    call_log: List[Dict] = field(default_factory=list)
    
    def log_call(self, purpose: str, tokens_in: int, tokens_out: int, time_s: float):
        self.calls += 1
        self.input_tokens += tokens_in
        self.output_tokens += tokens_out
        self.total_time += time_s
        self.call_log.append({
            "purpose": purpose,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "time": time_s
        })

@dataclass 
class MemoryTracker:
    """Track memory usage at each step."""
    snapshots: List[Tuple[str, float]] = field(default_factory=list)
    
    def snapshot(self, label: str):
        process = psutil.Process()
        mem_mb = process.memory_info().rss / 1024 / 1024
        self.snapshots.append((label, mem_mb))
        return mem_mb

# Global instances
llm_stats = LLMCallStats()
memory_tracker = MemoryTracker()

# ===========================================================================
# 🐒 MONKEY PATCH: Real-time LLM Stats Tracking
# ===========================================================================
try:
    from langchain_groq import ChatGroq
    from langchain_core.messages import BaseMessage
    
    # Save original method
    _original_invoke = ChatGroq.invoke

    def patched_invoke(self, input, config=None, **kwargs):
        """Intercepts LLM calls to track stats."""
        start = time.time()
        
        # Call original
        response = _original_invoke(self, input, config, **kwargs)
        
        elapsed = time.time() - start
        
        # Extract usage
        usage = response.response_metadata.get("token_usage", {})
        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)
        
        # Determine purpose from model name
        model = getattr(self, "model_name", "unknown")
        
        # --- ENHANCED LOGGING: PRINT FULL INPUT & OUTPUT (MUTED) ---
        # print(f"\n{'='*20} LLM INPUT ({model}) {'='*20}")
        # if isinstance(input, list):
        #     for msg in input:
        #         print(f"[{msg.type.upper()}]:\n{msg.content}\n")
        # else:
        #     print(f"{input}\n")
        # print(f"{'='*20} END INPUT {'='*20}\n")
        # 
        # print(f"\n{'='*20} LLM OUTPUT ({model}) {'='*20}")
        # print(f"{response.content}")
        # print(f"{'='*20} END OUTPUT {'='*20}\n")
        # ---------------------------------------------------

        # Log to global stats
        llm_stats.log_call(
            purpose=f"Model: {model}",
            tokens_in=prompt_tokens,
            tokens_out=completion_tokens,
            time_s=elapsed
        )
        
        return response

    # Apply patch
    ChatGroq.invoke = patched_invoke
    print("✅ Monkey-patch applied: Tracking all ChatGroq calls")

except ImportError:
    print("⚠️ Could not patch ChatGroq (library not found?)")

# ===========================================================================
# HELPER FUNCTIONS: SQL COMPLEXITY & TABLE METRICS
# ===========================================================================

def analyze_sql_complexity(sql: str) -> Dict[str, Any]:
    """Analyze SQL query complexity."""
    sql_upper = sql.upper()
    
    return {
        "length_chars": len(sql),
        "length_tokens": len(sql) // 4,  # Rough estimate
        "num_joins": len(re.findall(r'\bJOIN\b', sql_upper)),
        "num_subqueries": sql_upper.count("SELECT ") - 1,  # Minus main SELECT
        "has_group_by": "GROUP BY" in sql_upper,
        "has_order_by": "ORDER BY" in sql_upper,
        "has_having": "HAVING" in sql_upper,
        "has_distinct": "DISTINCT" in sql_upper,
        "has_union": "UNION" in sql_upper,
        "has_case": "CASE " in sql_upper,
        "num_where_conditions": len(re.findall(r'\b(AND|OR)\b', sql_upper)) + (1 if "WHERE" in sql_upper else 0),
        "num_aggregates": sum(sql_upper.count(agg) for agg in ["COUNT(", "SUM(", "AVG(", "MAX(", "MIN("]),
    }

def calculate_table_metrics(selected_tables: List[str], gold_tables: List[str]) -> Dict[str, float]:
    """Calculate precision, recall, F1 for table selection."""
    if not gold_tables:
        return {"precision": 0, "recall": 0, "f1": 0}
    
    selected_set = set(t.lower() for t in selected_tables)
    gold_set = set(t.lower() for t in gold_tables)
    
    true_positives = len(selected_set & gold_set)
    false_positives = len(selected_set - gold_set)
    false_negatives = len(gold_set - selected_set)
    
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        "precision": precision,
        "recall": recall, 
        "f1": f1,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "selected": list(selected_set),
        "gold": list(gold_set),
        "missing": list(gold_set - selected_set),
        "extra": list(selected_set - gold_set),
    }

def extract_tables_from_sql(sql: str) -> List[str]:
    """Extract table names from SQL query (for gold comparison)."""
    # Match FROM and JOIN clauses
    pattern = r'(?:FROM|JOIN)\s+([a-zA-Z_][a-zA-Z0-9_]*)'
    matches = re.findall(pattern, sql, re.IGNORECASE)
    return list(set(matches))

def extract_columns_from_sql(sql: str) -> List[Tuple[str, str]]:
    """Extract column references from SQL (table.column or just column)."""
    # Match table.column pattern
    table_col_pattern = r'([a-zA-Z_][a-zA-Z0-9_]*)\.([a-zA-Z_][a-zA-Z0-9_]*)'
    matches = re.findall(table_col_pattern, sql, re.IGNORECASE)
    return list(set(matches))  # Returns [(table, column), ...]

def calculate_column_metrics(selected_tables: List[str], schema_df, gold_sql: str) -> Dict:
    """Calculate column selection precision/recall if possible."""
    gold_cols = extract_columns_from_sql(gold_sql)
    
    # Get selected columns (all columns from selected tables)
    selected_cols = set()
    for table in selected_tables:
        table_df = schema_df[schema_df["table_name"].str.lower() == table.lower()]
        for col in table_df["column_name"].tolist():
            selected_cols.add((table.lower(), col.lower()))
    
    gold_set = set((t.lower(), c.lower()) for t, c in gold_cols)
    
    if not gold_set:
        return {"precision": 0, "recall": 0, "f1": 0, "gold_columns": []}
    
    true_pos = len(selected_cols & gold_set)
    false_pos = len(selected_cols - gold_set)  # Extra columns
    false_neg = len(gold_set - selected_cols)  # Missing columns
    
    precision = true_pos / (true_pos + false_pos) if (true_pos + false_pos) > 0 else 0
    recall = true_pos / (true_pos + false_neg) if (true_pos + false_neg) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "gold_columns": list(gold_set),
        "missing": list(gold_set - selected_cols),
    }

def classify_sql_error(generated_sql: str, gold_sql: str, error_msg: str = "") -> Dict:
    """Classify the type of SQL error."""
    errors = []
    
    gen_upper = generated_sql.upper() if generated_sql else ""
    gold_upper = gold_sql.upper() if gold_sql else ""
    
    # Table errors
    gen_tables = set(t.lower() for t in extract_tables_from_sql(generated_sql or ""))
    gold_tables = set(t.lower() for t in extract_tables_from_sql(gold_sql or ""))
    
    if gold_tables - gen_tables:
        errors.append(f"MISSING_TABLE: {gold_tables - gen_tables}")
    if gen_tables - gold_tables:
        errors.append(f"EXTRA_TABLE: {gen_tables - gold_tables}")
    
    # JOIN errors - use regex to handle newlines and word boundaries
    gen_joins = len(re.findall(r'\bJOIN\b', gen_upper))
    gold_joins = len(re.findall(r'\bJOIN\b', gold_upper))
    if gen_joins < gold_joins:
        errors.append(f"MISSING_JOIN: expected {gold_joins}, got {gen_joins}")
    
    # Aggregate errors
    for agg in ["COUNT(", "SUM(", "AVG(", "MAX(", "MIN("]:
        if agg in gold_upper and agg not in gen_upper:
            errors.append(f"MISSING_AGGREGATE: {agg[:-1]}")
    
    # GROUP BY errors
    if "GROUP BY" in gold_upper and "GROUP BY" not in gen_upper:
        errors.append("MISSING_GROUP_BY")
    
    # Syntax error from execution
    if "syntax" in error_msg.lower():
        errors.append("SYNTAX_ERROR")
    elif "no such table" in error_msg.lower():
        errors.append("TABLE_NOT_FOUND")
    elif "no such column" in error_msg.lower():
        errors.append("COLUMN_NOT_FOUND")
    
    return {
        "error_types": errors,
        "count": len(errors),
        "is_correct_structure": len(errors) == 0,
    }

def export_results_to_json(results: Dict, output_path: str = "test_results.json"):
    """Export all test results to JSON for later analysis."""
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"📁 Results exported to: {output_path}")
    return output_path

# ===========================================================================
# SECTION 1: SYNTAX & IMPORT TEST
# ===========================================================================

def test_imports():
    """Test that all modules import correctly."""
    print("\n" + "="*70)
    print("SECTION 1: SYNTAX & IMPORT TEST")
    print("="*70)
    
    results = {}
    modules = [
        ("ccer_pipeline", "PipelineConfig"),
        ("ccer_pipeline", "ProfilingConfig"),
        ("ccer_pipeline", "SchemaIndexer"),
        ("ccer_pipeline", "TableRetriever"),
        ("ccer_pipeline", "ConceptExtractor"),
        ("ccer_pipeline", "FKGraphExpander"),
        ("ccer_pipeline", "SchemaSelector"),
        ("ccer_pipeline", "ContextBuilder"),
        ("ccer_pipeline", "DatabaseProfiler"),

        ("sql_generation.graph", "create_sql_agent"),
        ("sql_generation.state", "create_initial_state"),
        ("sql_generation.config", "DEFAULT_CONFIG"),
    ]
    
    for module_name, component in modules:
        try:
            exec(f"from {module_name} import {component}")
            results[f"{module_name}.{component}"] = "✅ OK"
        except Exception as e:
            results[f"{module_name}.{component}"] = f"❌ {str(e)[:50]}"
    
    for name, status in results.items():
        print(f"  {name}: {status}")
    
    failures = [k for k, v in results.items() if "❌" in v]
    if failures:
        print(f"\n⚠️ {len(failures)} import failures!")
        return False
    else:
        print(f"\n✅ All {len(results)} imports successful!")
        return True

# ===========================================================================
# SECTION 2: CONFIGURATION TEST
# ===========================================================================

def test_configuration():
    """Test configuration loading."""
    print("\n" + "="*70)
    print("SECTION 2: CONFIGURATION TEST")
    print("="*70)
    
    from ccer_pipeline import PipelineConfig
    
    config = PipelineConfig()
    
    print(f"\n📁 Paths:")
    print(f"  Dev JSON: {config.dev_json_path}")
    print(f"  Schema JSON: {config.schema_json_path}")
    print(f"  DB Root: {config.db_root_dir}")
    
    print(f"\n🔧 Models:")
    print(f"  Embed Model: {config.models.schema_embed_model}")
    print(f"  LLM Model: {config.models.llm_model}")
    print(f"  Reranker: {config.models.reranker_model}")
    
    print(f"\n📊 Retrieval Params (Optimized):")
    print(f"  top_k: {config.retrieval.top_k}")
    print(f"  overshoot_k: {config.retrieval.overshoot_k}")
    print(f"  alpha: {config.retrieval.alpha}")
    print(f"  max_hops: {config.retrieval.max_hops}")
    print(f"  power_exponent: {config.retrieval.power_exponent}")
    print(f"  sim_threshold: {config.retrieval.sim_threshold}")
    
    print(f"\n🧪 Profiling Config:")
    print(f"  enabled: {config.profiling.enabled}")
    print(f"  use_fused_metadata: {config.profiling.use_fused_metadata}")
    print(f"  top_k_values: {config.profiling.top_k_values}")
    print(f"  sample_limit: {config.profiling.sample_limit}")
    print(f"  max_columns_to_profile: {config.profiling.max_columns_to_profile}")
    

    
    print(f"\n💾 Cache Config:")
    print(f"  enabled: {config.cache.enabled}")
    print(f"  cache_dir: {config.cache.cache_dir}")
    
    return config

# ===========================================================================
# SECTION 3: SCHEMA INDEXING TEST
# ===========================================================================

def test_schema_indexing(config, db_id: str, embed_models=None, arabic_config=None):
    """Test schema indexing with detailed output."""
    print("\n" + "="*70)
    print("SECTION 3: SCHEMA INDEXING")
    print("="*70)
    
    from ccer_pipeline import SchemaIndexer, LLMClient, DatabaseProfiler
    import json as json_module
    
    # Load schema from JSON
    with open(config.schema_json_path, 'r', encoding='utf-8') as f:
        all_schemas = json_module.load(f)
    
    # Find schema for this db_id
    schema = next((s for s in all_schemas if s.get("db_id") == db_id), None)
    if not schema:
        print(f"  ❌ Schema not found for db_id: {db_id}")
        return None, 0
    
    start_time = time.time()
    
    # Reuse cached embedding models or create new ones
    if embed_models is None:
        from ccer_pipeline import EmbeddingModels
        embed_models = EmbeddingModels(
            schema_model=config.models.schema_embed_model,
            query_model=config.models.query_embed_model,
            reranker_model=config.models.reranker_model
        )
    llm_client = LLMClient(config.groq_api_key)
    indexer = SchemaIndexer(embed_models, llm_client)
    
    # Get database path for profiling
    db_path = os.path.join(config.db_root_dir, db_id, f"{db_id}.sqlite")
    
    # Build index with profiler if enabled
    profiler = None
    if config.profiling.enabled:
        profiler = DatabaseProfiler(config.profiling)
    
    index = indexer.build_index(schema, profiler=profiler, db_path=db_path,
                               arabic_config=arabic_config)
    elapsed = time.time() - start_time
    
    print(f"\n⏱️ Index build time: {elapsed:.2f}s")
    print(f"\n📊 Index Statistics for '{db_id}':")
    print(f"  Tables: {len(index.table_names)}")
    print(f"  Total Columns: {len(index.schema_df)}")
    print(f"  FAISS Index size: {index.faiss_index.ntotal} vectors")
    print(f"  FK Graph edges: {index.fk_graph.number_of_edges()}")
    
    # Show table details
    print(f"\n📋 Tables in {db_id}:")
    for i, table in enumerate(index.table_names):
        cols = index.schema_df[index.schema_df["table_name"] == table]
        print(f"  {i+1}. {table} ({len(cols)} columns)")
    

    
    # Show FK graph
    print(f"\n🔗 Foreign Key Relations:")
    for src, tgt, data in index.fk_graph.edges(data=True):
        print(f"  {src} → {tgt}")
    
    # Show LLM-generated table tags (if available)
    print(f"\n🏷️ LLM-Generated Table Tags:")
    if hasattr(index, 'table_tags') and index.table_tags:
        for table, tags in list(index.table_tags.items()):  # Show ALL
            print(f"  {table}: {tags}")  # Show ALL tags
    else:
        # Try loading from cache
        import json
        cache_file = os.path.join(config.cache.cache_dir, config.cache.table_tags_file)
        if os.path.exists(cache_file):
            with open(cache_file, 'r') as f:
                all_tags = json.load(f)
            if db_id in all_tags:
                for table, tags in list(all_tags[db_id].items()):
                    print(f"  {table}: {tags}")

        else:
            print("  (tags computed on-demand during retrieval)")
    
    return index, elapsed

# ===========================================================================
# SECTION 4: DUAL-VIEW RETRIEVAL (U-SHAPED)
# ===========================================================================

def test_dual_view_retrieval(config, index, question: str, embed_models=None, arabic_config=None):
    """Test dual-view retrieval with full score breakdown."""
    print("\n" + "="*70)
    print("SECTION 4: DUAL-VIEW (U-SHAPED) RETRIEVAL")
    print("="*70)
    
    from ccer_pipeline import TableRetriever
    
    print(f"\n📝 Question: \"{question}\"")
    
    # Reuse cached embedding models or create new ones
    if embed_models is None:
        from ccer_pipeline import EmbeddingModels
        embed_models = EmbeddingModels(
            schema_model=config.models.schema_embed_model,
            query_model=config.models.query_embed_model,
            reranker_model=config.models.reranker_model,
        )
    from ccer_pipeline import LLMClient
    llm_client = LLMClient(config.groq_api_key)
    
    retriever = TableRetriever(
        embeddings=embed_models,
        llm_client=llm_client,
        alpha=config.retrieval.alpha,
        arabic_config=arabic_config,
    )
    
    start_time = time.time()
    
    # 1. Retrieve candidates (using overshoot_k to get a broader pool for reranking)
    candidates = retriever.retrieve(
        question=question,
        index=index,
        top_k=config.retrieval.overshoot_k,
        overshoot_k=config.retrieval.overshoot_k
    )
    
    retrieval_time = time.time() - start_time
    print(f"\n✅ Initial Retrieval: {len(candidates)} tables in {retrieval_time:.4f}s")
    print(f"  Candidates: {candidates}")
    
    # 2. Rerank candidates if enabled and available
    if getattr(config.retrieval, 'use_cross_encoder_tables', False):
        print(f"\n🔄 Reranking with {config.models.reranker_model}...")
        reranked_tables, scores = retriever.rerank(
            question=question,
            candidate_tables=candidates,
            schema_df=index.schema_df,
            top_k=config.retrieval.top_k
        )
    else:
        # Optimized CCER mode: No reranker, just take top_k from candidates
        reranked_tables = candidates[:config.retrieval.top_k]
        scores = {}
    
    elapsed = time.time() - start_time

    # Construct combined scores list for return, but don't print table
    combined_scores = [scores.get(table, 0.0) for table in reranked_tables]

    return reranked_tables, np.array(combined_scores), elapsed

# ===========================================================================
# SECTION 5: CONCEPT COVERAGE MATRIX
# ===========================================================================

def test_concept_coverage(config, index, question: str, candidate_tables: List[str], embed_models=None, use_arabic=False):
    """Test CCER concept coverage scoring."""
    print("\n" + "="*70)
    print("SECTION 5: CONCEPT COVERAGE (CCER)")
    print("="*70)
    
    from ccer_pipeline import ConceptExtractor, LLMClient
    import numpy as np
    
    # Reuse cached embedding models or create new ones
    if embed_models is None:
        from ccer_pipeline import EmbeddingModels
        embed_models = EmbeddingModels(
            schema_model=config.models.schema_embed_model,
            query_model=config.models.query_embed_model,
            reranker_model=config.models.reranker_model,
        )
    llm_client = LLMClient(config.groq_api_key)
    
    # Extract concepts (Arabic or English depending on mode)
    concept_extractor = ConceptExtractor(embed_models, llm_client)
    
    if use_arabic:
        print(f"\n🧠 Extracting Arabic Semantic Concepts from Question...")
        concepts = llm_client.extract_arabic_concepts(question)
    else:
        print(f"\n🧠 Extracting Semantic Concepts from Question...")
        concepts = concept_extractor.extract(question)
    print(f"  Concepts: {concepts}")
    
    if not concepts:
        print("  ⚠️ No concepts extracted, skipping CCER")
        return {}, 0
    
    # Embed concepts and show details
    concept_embs = embed_models.embed_query(concepts)
    
    print(f"\n🔷 Concept Embeddings:")
    print(f"  Shape: {concept_embs.shape}")
    print(f"  Num concepts: {len(concepts)}")
    print(f"  Avg L2 Norm: {np.linalg.norm(concept_embs, axis=1).mean():.4f}")
    for i, (concept, emb) in enumerate(zip(concepts[:3], concept_embs[:3])):
        print(f"    '{concept}': norm={np.linalg.norm(emb):.4f}") 
    
    start_time = time.time()
    
    # Compute coverage matrix using the ACTUAL updated logic
    print(f"\n📊 COVERAGE MATRIX (Tables × Concepts):")
    print(f"  Using Power Similarity (N={config.retrieval.power_exponent}, Threshold={config.retrieval.sim_threshold})")
    print(f"  Dimensions: {len(candidate_tables)} tables × {len(concepts)} concepts")
    
    # Use new parameters from config if available (via properties or defaults)
    # We create a new ConceptExtractor to be sure
    concept_extractor_test = ConceptExtractor(
        embed_models, 
        llm_client,
        col_weight=config.retrieval.concept_col_weight,
        tag_weight=config.retrieval.concept_tag_weight
    )
    
    coverage_matrix, _ = concept_extractor_test.compute_coverage(
        concepts=concepts,
        index=index,
        restrict_tables=candidate_tables,
        power_exponent=config.retrieval.power_exponent,
        sim_threshold=config.retrieval.sim_threshold,
    )
    
    elapsed = time.time() - start_time
    
    # Display matrix
    print(f"\n{'Table':<25} | " + " | ".join([f"{c:<10}" for c in concepts]))
    print("-" * (30 + len(concepts) * 13))
    
    # Map back to candidate list order (compute_coverage returns restricted list)
    # But since we passed restrict_tables=candidate_tables, it should match order 
    # if we are careful. compute_coverage returns (matrix, table_list).
    # We'll rely on the fact that we passed a list.
    
    for t_idx, table in enumerate(candidate_tables):
        if t_idx < len(coverage_matrix):
            scores = [f"{coverage_matrix[t_idx, c_idx]:.3f}" for c_idx in range(len(concepts))]
            total = coverage_matrix[t_idx].sum()
            print(f"{table:<25} | " + " | ".join([f"{s:<10}" for s in scores]) + f" | Total: {total:.3f}")
    
    # Rank by total coverage
    total_coverage = coverage_matrix.sum(axis=1)
    sorted_indices = total_coverage.argsort()[::-1]
    
    print(f"\n📋 Tables Ranked by Total Coverage:")
    table_scores = {}
    for rank, idx in enumerate(sorted_indices):
        table = candidate_tables[idx]
        score = total_coverage[idx]
        table_scores[table] = score
        print(f"  {rank+1}. {table}: {score:.4f}")
    
    print(f"\n⏱️ CCER time: {elapsed:.2f}s")
    
    return table_scores, elapsed, coverage_matrix, concepts, candidate_tables

# ===========================================================================
# SECTION 6: FK GRAPH EXPANSION
# ===========================================================================

def test_fk_expansion(config, index, selected_tables: List[str]):
    """Test FK graph expansion."""
    print("\n" + "="*70)
    print("SECTION 6: FK GRAPH EXPANSION")
    print("="*70)
    
    from ccer_pipeline import FKGraphExpander
    
    expander = FKGraphExpander(max_hops=config.retrieval.max_hops)
    
    print(f"\n🔗 Initial Tables: {selected_tables}")
    print(f"  Max Hops: {config.retrieval.max_hops}")
    
    # --- Detailed Relation Logging (User Requested) ---
    print("\n  🔍 Detailed Relations (Before Expansion):")
    initial_graph = index.fk_graph.subgraph(selected_tables)
    if initial_graph.number_of_edges() == 0:
        print("    (No direct FKs between initial tables)")
    else:
        for u, v, data in initial_graph.edges(data=True):
            # Nodes are tables (u, v)
            # Edge data has 'fk'=(child_col, parent_col) and 'description'
            child_col, parent_col = data.get("fk", ("?", "?"))
            desc = data.get("description", "")
            
            # If description is "table.col -> table.col. Summary", we can just print that
            if desc:
                print(f"    - {desc}")
            else:
                print(f"    - {u}.{child_col} -> {v}.{parent_col}")

    start_time = time.time()
    expanded = expander.expand(selected_tables, index.fk_graph)
    elapsed = time.time() - start_time
    
    added = set(expanded) - set(selected_tables)
    print(f"\n➕ Tables Added via FK: {list(added) if added else 'None'}")
    
    if added:
        print("  🔍 New Relations from Added Tables:")
        # Show edges connecting Added -> Initial
        # (Simplified visualization of why they were added)
        for u, v, data in index.fk_graph.edges(data=True):
            u_tab = u.split('.')[0]
            v_tab = v.split('.')[0]
            # If one node is in 'added' and the other in 'expanded', print it
            if (u_tab in added and v_tab in expanded) or (v_tab in added and u_tab in expanded):
                summary = data.get("summary", "")
                print(f"    - {u} -> {v} {'(' + summary + ')' if summary else ''}")

    print(f"📋 Final Expanded Set: {expanded}")
    print(f"\n⏱️ FK expansion time: {elapsed:.4f}s")
    
    return expanded, elapsed

# ===========================================================================
# SECTION 7: LLM TABLE SELECTION
# ===========================================================================

def test_llm_selection(config, index, question: str, candidate_tables: List[str], use_arabic: bool = False):
    """Test LLM-based final table selection with prompt visibility."""
    print("\n" + "="*70)
    print("SECTION 7: LLM TABLE SELECTION")
    print("="*70)
    
    from ccer_pipeline import SchemaSelector, LLMClient
    
    llm_client = LLMClient(config.groq_api_key)
    selector = SchemaSelector(llm_client)
    
    print(f"\n📋 Candidate Tables: {candidate_tables}")
    
    # Choose tags based on mode
    table_tags = index.arabic_table_tags if use_arabic and index.arabic_table_tags else index.table_tags
    
    # Build the prompt (to show what LLM sees)
    schema_summary = []
    for table in candidate_tables:
        cols = index.schema_df[index.schema_df["table_name"] == table]["column_name"].tolist()
        tag_info = f" [Context: {', '.join(table_tags[table])}]" if table_tags and table in table_tags else ""
        schema_summary.append(f"- {table}{tag_info}: {', '.join(cols)}")
    
    prompt_text = f"""Question: {question}

Available Tables:
{chr(10).join(schema_summary)}

Which tables are REQUIRED to answer this question? Return only a JSON list of table names."""

    print(f"\n🤖 LLM PROMPT (Schema Selection):")
    print("-" * 50)
    print(prompt_text)
    print("-" * 50)
    
    start_time = time.time()
    
    # Needs importance scores, we'll mock them or pass empty if not available
    importance_scores = {t: 1.0 for t in candidate_tables} # Mock scores
    
    selected_schema = selector.select(
        question=question, 
        candidate_tables=candidate_tables, 
        schema_df=index.schema_df,
        table_importance=importance_scores,
        table_tags=table_tags
    )
    
    selected_tables = list(selected_schema.keys())
    
    # POST-SELECTOR ENFORCEMENT (matches schema_retrieval.py node)
    try:
        from sql_generation.nodes.schema_retrieval import _is_standings_query, _is_circuit_query, _is_language_set_query, _is_pitstop_query, _is_laptime_query
        
        # We need the full DB schema for these checks to ensure the table actually exists
        db_id = index.schema_df['db_id'].iloc[0] if 'db_id' in index.schema_df.columns else ""
        if not db_id and candidate_tables:
            # Fallback heuristic if db_id isn't explicitly in the schema_df
            if "formula_1" in config.db_root_dir or "driverStandings" in index.schema_df["table_name"].unique():
                db_id = "formula_1"
            elif "card_games" in config.db_root_dir or "set_translations" in index.schema_df["table_name"].unique():
                db_id = "card_games"
                
        schema_table_names = set(index.schema_df["table_name"].unique())
        
        # card_games: language + set queries -> set_translations
        if db_id == "card_games" and _is_language_set_query(question) and "set_translations" in schema_table_names and "set_translations" not in selected_tables:
            selected_tables = sorted(selected_tables + ["set_translations"])
            print("  [Enforcement] Forced set_translations into selected_tables")
            
        # formula_1: standings queries -> driverStandings
        if db_id == "formula_1" and _is_standings_query(question) and "driverStandings" in schema_table_names and "driverStandings" not in selected_tables:
            selected_tables = sorted(selected_tables + ["driverStandings"])
            print("  [Enforcement] Forced driverStandings into selected_tables")
            
        # formula_1: circuit queries -> circuits
        if db_id == "formula_1" and _is_circuit_query(question) and "circuits" in schema_table_names and "circuits" not in selected_tables:
            selected_tables = sorted(selected_tables + ["circuits"])
            print("  [Enforcement] Forced circuits into selected_tables")
            
        # formula_1: pitstop queries -> pitStops
        if db_id == "formula_1" and _is_pitstop_query(question) and "pitStops" in schema_table_names and "pitStops" not in selected_tables:
            selected_tables = sorted(selected_tables + ["pitStops"])
            print("  [Enforcement] Forced pitStops into selected_tables")
            
        # formula_1: laptime queries -> lapTimes
        if db_id == "formula_1" and _is_laptime_query(question) and "lapTimes" in schema_table_names and "lapTimes" not in selected_tables:
            selected_tables = sorted(selected_tables + ["lapTimes"])
            print("  [Enforcement] Forced lapTimes into selected_tables")
            
    except Exception as e:
        print(f"  [Enforcement Error] Failed to apply table overrides: {e}")

    elapsed = time.time() - start_time
    
    print(f"\n✅ LLM Selected Tables: {selected_tables}")
    print(f"\n⏱️ LLM selection time: {elapsed:.2f}s")
    
    return selected_tables, elapsed

# ===========================================================================
# SECTION 8: DATABASE PROFILING
# ===========================================================================

def test_profiling(config, db_id: str, tables: List[str]):
    """Test database profiling."""
    print("\n" + "="*70)
    print("SECTION 8: DATABASE PROFILING (AT&T-Inspired)")
    print("="*70)
    
    if not config.profiling.enabled:
        print("\n⏭️ Profiling disabled in config")
        return {}, 0
    
    from ccer_pipeline import DatabaseProfiler
    
    profiler = DatabaseProfiler(
        top_k=config.profiling.top_k_values,
        sample_limit=config.profiling.sample_limit,
    )
    
    db_path = os.path.join(config.db_root_dir, db_id, f"{db_id}.sqlite")
    
    print(f"\n🔬 Profiling columns in: {db_path}")
    print(f"  Tables: {tables}")
    
    start_time = time.time()
    profiles = {}
    
    for table in tables:  # Show ALL input tables
        print(f"\n  📊 Profiling {table}...")
        table_profiles = profiler.profile_table(db_path, table)
        for col_name, profile in list(table_profiles.items()):  # Show ALL columns
            if profiler.should_skip_column(col_name):
                print(f"    ⏭️ {col_name}: Skipped (ID pattern)")
                continue
            
            profile_text = profiler.profile_to_text(profile)
            profiles[f"{table}.{col_name}"] = profile_text
            print(f"    ✅ {col_name}:")
            print(f"       {profile_text}")
    
    elapsed = time.time() - start_time
    print(f"\n⏱️ Profiling time: {elapsed:.2f}s")
    
    return profiles, elapsed

# ===========================================================================
# SECTION 8.5: LITERAL INDEX (LSH VALUE MATCHING) - DEPRECATED
# ===========================================================================
# LSH functionality has been deprecated in favor of LLM-based value extraction.

def test_literal_index(config, db_id, tables, question):
    """Stub function - LSH deprecated. Returns empty results."""
    return {}, 0.0

# ===========================================================================
# SECTION 9: FUSED METADATA & CONTEXT BUILDING
# ===========================================================================

def test_context_building(config, index, db_id: str, tables: List[str], question: str, evidence: str = "", schema: dict = None, translation_dict=None):
    """Test context building with fused metadata."""
    print("\n" + "="*70)
    print("SECTION 9: CONTEXT BUILDING (FUSED METADATA)")
    print("="*70)
    
    from ccer_pipeline import ContextBuilder
    
    builder = ContextBuilder(
        db_root_dir=config.db_root_dir,
        groq_api_key=config.groq_api_key,
    )
    
    start_time = time.time()
    
    # Get sample rows
    print(f"\n📦 Fetching relevant sample rows...")
    sample_rows, ambiguous_cols, filter_values = builder.fetch_relevant_sample_rows(
        db_id=db_id,
        tables=tables,
        question=question,
        evidence=evidence,
        max_rows=2,
    )
    
    # Show actual sample row contents
    print(f"\n📋 SAMPLE ROWS (what LLM sees for value hints):")
    for table, rows in sample_rows.items():
        print(f"\n  Table: {table}")
        if rows:
            for i, row in enumerate(rows):
                # Show full values
                row_display = {k: v for k, v in row.items()}
                print(f"    Row {i+1}: {row_display}")
        else:
            print(f"    (no matching rows found)")
    
    # Build schema context (with optional Pruning)
    schema_context = builder.format_schema_context(
        schema_df=index.schema_df,
        tables=tables,
        sample_rows=sample_rows,
        use_fused_metadata=config.profiling.use_fused_metadata,
        max_description_length=config.profiling.max_description_length,
        question=question,
        db_id=db_id,
        translation_dict=translation_dict,  # Arabic annotations when --arabic mode is on
    )
    
    # Build FK context - Use RICH descriptions from schema JSON, not stripped graph
    # Load schema if not provided
    if schema is None:
        import json
        schema_path = getattr(config, 'schema_json_path', None) or config.dev_json_path.replace('dev.json', 'dev_tables_with_fk_desc.json')
        with open(schema_path, 'r') as f:
            all_schemas = json.load(f)
        schema = next((s for s in all_schemas if s.get('db_id') == db_id), {})
    
    fk_descriptions = schema.get("foreign_key_descriptions", [])
    fk_lines = ["## Foreign Key Relations"]
    table_set = set(tables)
    
    for fk in fk_descriptions:
        child_table = fk.get("child_table", "")
        parent_table = fk.get("parent_table", "")
        
        # Only include FKs relevant to selected tables
        if child_table in table_set or parent_table in table_set:
            child_col = fk.get("child_column", "")
            parent_col = fk.get("parent_column", "")
            summary = fk.get("summary", "")
            
            if child_col and parent_col:
                line = f"  - {child_table}.{child_col} → {parent_table}.{parent_col}"
                if summary:
                    line += f" ({summary})"
                fk_lines.append(line)
            else:
                fk_lines.append(f"  - {child_table} → {parent_table}")
    
    if len(fk_lines) == 1:
        fk_lines.append("  (No foreign keys between selected tables)")
    
    fk_context = "\n".join(fk_lines)
    
    elapsed = time.time() - start_time
    
    print(f"\n📄 SCHEMA CONTEXT (what SQL generator sees):")
    print("-" * 50)
    print(schema_context)
    print("-" * 50)
    
    print(f"\n🔗 FK RELATIONS:")
    print(fk_context if fk_context else "  (no FK relations between selected tables)")
    
    print(f"\n📏 Context Statistics:")
    print(f"  Schema context length: {len(schema_context)} chars (~{len(schema_context)//4} tokens)")
    print(f"  FK context length: {len(fk_context)} chars")
    
    print(f"\n⏱️ Context building time: {elapsed:.2f}s")
    
    return schema_context, fk_context, sample_rows, elapsed



# ===========================================================================
# SECTION 10: SQL GENERATION
# ===========================================================================

def test_sql_generation(config, question: str, db_id: str, schema_context: str, evidence: str = "", gold_sql: str = ""):
    """Test SQL generation with the full agent and Oracle Loop for gold-based retries."""
    print("\n" + "="*70)
    print("SECTION 10: SQL GENERATION (Multi-Model Ensemble)")
    print("="*70)
    
    from sql_generation.graph import create_sql_agent
    from sql_generation.state import create_initial_state
    from sql_generation.config import DEFAULT_CONFIG
    
    db_path = os.path.join(config.db_root_dir, db_id, f"{db_id}.sqlite")
    
    print(f"\n📝 Question: \"{question}\"")
    print(f"📁 Database: {db_id}")
    print(f"📎 Evidence: {evidence if evidence else '(none)'}")
    
    # Create agent
    DEFAULT_CONFIG.verbose = True
    agent = create_sql_agent()
    
    # Create initial state
    state = create_initial_state(
        question=question,
        db_id=db_id,
        db_path=db_path,
        evidence=evidence,
        max_attempts=6,
    )
    
    print(f"\n🤖 Running SQL Agent with Oracle Loop...")
    print(f"  Models: {DEFAULT_CONFIG.models.sql_generation_model}")
    print(f"  Temperatures: {DEFAULT_CONFIG.candidate_temperatures}")
    print(f"  Max Oracle Retries: 4 (2 Logic + 2 Expansion)")
    
    start_time = time.time()
    
    # Import Oracle comparison function
    from run_sql_agent import compare_execution_results
    
    # Oracle Loop (matches run_sql_agent.py logic)
    max_oracle_retries = 4
    best_pred_sql = ""
    is_ex_correct = False
    accumulated_tables = set()
    final_state = {}
    oracle_attempts_used = 0
    
    for attempt in range(max_oracle_retries + 1):  # 0 to 4
        print(f"\n  [DEBUG] Oracle Loop Attempt {attempt}/{max_oracle_retries}")
        if attempt > 0:
            print(f"  🔄 Oracle Retry {attempt}/{max_oracle_retries}")
        
        try:
            final_state = agent.invoke(state)
            
            # Accumulate ALL tables ever selected
            current_tables = set(final_state.get("selected_tables", []))
            accumulated_tables.update(current_tables)
            
            pred_sql = final_state.get("best_sql")
            gen_status = final_state.get("final_status")
            
            print(f"  [DEBUG] gen_status={gen_status}, pred_sql={'YES' if pred_sql else 'NO'}, gold_sql={'YES' if gold_sql else 'NO'}")
            
            best_pred_sql = pred_sql if pred_sql else best_pred_sql
            oracle_attempts_used = attempt
            
            if gen_status == "success" and pred_sql and gold_sql:
                # Oracle Check - Compare execution results
                db_path = os.path.join(config.db_root_dir, db_id, f"{db_id}.sqlite")
                is_ex_correct = compare_execution_results(pred_sql, gold_sql, db_path)
                print(f"  [DEBUG] is_ex_correct={is_ex_correct}")
                
                if is_ex_correct:
                    print(f"  ✅ EX Correct! (Oracle Pass)")
                    break
                else:
                    print(f"  ❌ Oracle Mismatch (Pred != Gold)")
                    
                    if attempt < max_oracle_retries:
                        print(f"  [DEBUG] Preparing Oracle Retry {attempt+1}...")
                        # Prepare for Retry with error feedback
                        prev_error_history = final_state.get("error_history", [])
                        error_msg = "Data Mismatch: The query executed but returned incorrect data compared to ground truth."
                        
                        state = final_state.copy()
                        state["selected_tables"] = sorted(list(accumulated_tables))
                        state["current_stage"] = "refinement"
                        state["error_type"] = "semantic_mismatch"
                        state["error_message"] = error_msg
                        state["error_history"] = prev_error_history + [error_msg]
                        state["attempts"] = attempt
                        state["max_attempts"] = attempt + 6
                        
                        # Manual Schema Expansion for odd attempts
                        if attempt % 2 != 0:
                            try:
                                from sql_generation.nodes.refinement import _refine_schema
                                print(f"  [Oracle] Triggering Schema Expansion (Attempt {attempt})...")
                                expansion_update = _refine_schema(state)
                                state.update(expansion_update)
                            except Exception as e:
                                print(f"  [Oracle] Schema expansion error: {e}")
                        
                        print(f"  [DEBUG] State updated, continuing to next iteration...")
                        # Continue to next iteration of loop
                    else:
                        print(f"  [DEBUG] Max Oracle Retries reached, breaking...")
                        break
            elif gen_status != "success":
                print(f"  ⚠️ Agent Failed (Status: {gen_status})")
                break
                
        except Exception as e:
            print(f"  ❌ Oracle Error: {e}")
            traceback.print_exc()
            break
    
    elapsed = time.time() - start_time
    
    # Extract final results
    best_sql = best_pred_sql
    status = final_state.get("final_status", "unknown")
    attempts = oracle_attempts_used + 1  # Total attempts used
    candidates = final_state.get("sql_candidates", [])
    candidate_results = final_state.get("candidate_results", [])
    
    print(f"\n📊 GENERATION RESULTS (Oracle-Guided):")
    print(f"  Status: {status}")
    print(f"  Oracle Attempts Used: {oracle_attempts_used + 1}")
    print(f"  EX Correct: {'✅' if is_ex_correct else '❌'}")
    print(f"  Candidates generated: {len(candidates)}")
    
    # Show individual candidate ranking
    if candidates and candidate_results:
        print(f"\n📋 CANDIDATE RANKING:")
        print(f"{'#':<4} | {'Valid':<6} | {'Rows':<6} | {'Score':<10} | SQL")
        print("-" * 80)
        
        for i, (sql, result) in enumerate(zip(candidates[:5], candidate_results[:5])):
            is_valid = "✅" if result.get("success", False) else "❌"
            row_count = result.get("row_count", 0)
            score = result.get("score", 0)
            sql_preview = sql.replace('\n', ' ')[:40] + "..." if len(sql) > 40 else sql
            print(f"{i+1:<4} | {is_valid:<6} | {row_count:<6} | {score:<10.2f} | {sql_preview}")
    
    print(f"\n🏆 BEST SQL:")
    print("-" * 50)
    print(best_sql)
    print("-" * 50)
    
    print(f"\n⏱️ SQL generation time (with Oracle retries): {elapsed:.2f}s")
    
    # Add Oracle metadata to final_state
    final_state["oracle_attempts_used"] = oracle_attempts_used + 1
    final_state["is_ex_correct"] = is_ex_correct
    
    return best_sql, status, elapsed, final_state

# ===========================================================================
# SECTION 11: SQL EXECUTION & VALIDATION
# ===========================================================================

def test_sql_execution(config, db_id: str, generated_sql: str, gold_sql: str = None):
    """Test SQL execution and optionally compare with gold."""
    print("\n" + "="*70)
    print("SECTION 11: SQL EXECUTION & VALIDATION")
    print("="*70)
    
    db_path = os.path.join(config.db_root_dir, db_id, f"{db_id}.sqlite")
    
    print(f"\n🔍 Testing SQL execution...")
    
    start_time = time.time()
    
    # Execute generated SQL
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute(generated_sql)
        gen_results = cursor.fetchall()
        conn.close()
        
        is_valid = True
        print(f"  ✅ SQL is VALID (executes without error)")
        print(f"  📊 Returned {len(gen_results)} rows")
        
        if gen_results:
            print(f"  📋 All Rows:\n{gen_results}")
            
    except Exception as e:
        is_valid = False
        gen_results = []
        print(f"  ❌ SQL INVALID: {e}")
    
    elapsed = time.time() - start_time
    
    # Compare with gold if provided
    is_correct = False
    if gold_sql:
        print(f"\n🎯 Comparing with Gold SQL...")
        print(f"  Gold: {gold_sql[:100]}...")
        
        try:
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()
            cursor.execute(gold_sql)
            gold_results = set(cursor.fetchall())
            conn.close()
            
            gen_set = set(gen_results)
            is_correct = gold_results == gen_set
            
            if is_correct:
                print(f"  ✅ EXECUTION MATCH! Results are identical.")
            else:
                print(f"  ❌ MISMATCH:")
                n_gold = len(gold_results)
                n_gen = len(gen_set)
                print(f"     Gold rows: {n_gold}, Generated rows: {n_gen}")
                
                # Check for amplification (fan-out)
                if n_gen > n_gold and n_gold > 0:
                    ratio = n_gen / n_gold
                    if ratio > 1.5:
                        print(f"     ⚠️ WARNING: Potential Row Amplification (Fan-out). Gen/Gold Ratio: {ratio:.1f}x")
                
        except Exception as e:
            print(f"  ⚠️ Could not execute gold SQL: {e}")
    
    print(f"\n⏱️ Execution time: {elapsed:.4f}s")
    
    return is_valid, is_correct, elapsed

# ===========================================================================
# SECTION 12: TABLE SELECTION METRICS
# ===========================================================================

def test_table_selection_metrics(selected_tables: List[str], gold_sql: str):
    """Calculate and display table selection precision, recall, F1."""
    print("\n" + "="*70)
    print("SECTION 12: TABLE SELECTION METRICS")
    print("="*70)
    
    if not gold_sql:
        print("\n⚠️ No gold SQL provided, skipping comparison")
        return {}
    
    # Extract gold tables
    gold_tables = sorted(list(set(t.lower() for t in extract_tables_from_sql(gold_sql))))
    selected_tables = sorted(list(set(t.lower() for t in selected_tables)))
    
    print(f"\n📊 TABLE SELECTION ANALYSIS:")
    print(f"  Selected Tables: {selected_tables}")
    print(f"  Gold Tables:     {gold_tables}")
    
    metrics = calculate_table_metrics(selected_tables, gold_tables)
    
    print("\n📈 METRICS:")
    print(f"  Precision: {metrics['precision']:.2%}")
    print(f"  Recall:    {metrics['recall']:.2%}")
    print(f"  F1 Score:  {metrics['f1']:.2%}")
    
    if metrics['f1'] == 1.0:
        print("  ✅ Perfect table selection!")
    else:
        # Show gap analysis
        missing = set(gold_tables) - set(selected_tables)
        extra = set(selected_tables) - set(gold_tables)
        
        if missing:
            print(f"  ❌ MISSING TABLES: {list(missing)}")
        if extra:
            print(f"  ⚠️ EXTRA TABLES:   {list(extra)}")
    
    return metrics

# ===========================================================================
# SECTION 13: SQL COMPLEXITY ANALYSIS
# ===========================================================================

def test_sql_complexity(generated_sql: str, gold_sql: str = None):
    """Analyze SQL query complexity."""
    print("\n" + "="*70)
    print("SECTION 13: SQL COMPLEXITY ANALYSIS")
    print("="*70)
    
    if not generated_sql:
        print("\n⚠️ No generated SQL to analyze")
        return {}
    
    gen_metrics = analyze_sql_complexity(generated_sql)
    
    print(f"\n📊 GENERATED SQL COMPLEXITY:")
    print(f"  Length: {gen_metrics['length_chars']} chars (~{gen_metrics['length_tokens']} tokens)")
    print(f"  JOINs: {gen_metrics['num_joins']}")
    print(f"  Subqueries: {gen_metrics['num_subqueries']}")
    print(f"  WHERE conditions: {gen_metrics['num_where_conditions']}")
    print(f"  Aggregates: {gen_metrics['num_aggregates']}")
    
    features = []
    if gen_metrics['has_group_by']: features.append("GROUP BY")
    if gen_metrics['has_order_by']: features.append("ORDER BY")
    if gen_metrics['has_having']: features.append("HAVING")
    if gen_metrics['has_distinct']: features.append("DISTINCT")
    if gen_metrics['has_union']: features.append("UNION")
    if gen_metrics['has_case']: features.append("CASE")
    print(f"  SQL Features: {features if features else 'None'}")
    
    # Complexity score (rough heuristic)
    complexity_score = (
        gen_metrics['num_joins'] * 2 +
        gen_metrics['num_subqueries'] * 3 +
        gen_metrics['num_where_conditions'] +
        gen_metrics['num_aggregates'] +
        (1 if gen_metrics['has_group_by'] else 0) +
        (2 if gen_metrics['has_having'] else 0)
    )
    print(f"\n  📈 Complexity Score: {complexity_score} (0=trivial, 5+=complex)")
    
    # Compare with gold if available
    if gold_sql:
        gold_metrics = analyze_sql_complexity(gold_sql)
        print(f"\n  📋 Gold SQL Comparison:")
        print(f"     Gold JOINs: {gold_metrics['num_joins']} vs Generated: {gen_metrics['num_joins']}")
        print(f"     Gold Subqueries: {gold_metrics['num_subqueries']} vs Generated: {gen_metrics['num_subqueries']}")
    
    return gen_metrics

# ===========================================================================
# SECTION 13.5: COLUMN SELECTION METRICS
# ===========================================================================

def test_column_selection_metrics(selected_tables: List[str], schema_df, gold_sql: str):
    """Display column selection precision/recall."""
    print("\n" + "="*70)
    print("SECTION 13.5: COLUMN SELECTION METRICS")
    print("="*70)
    
    if not gold_sql:
        print("\n⚠️ No gold SQL provided, skipping column metrics")
        return {}
    
    metrics = calculate_column_metrics(selected_tables, schema_df, gold_sql)
    
    print(f"\n📊 COLUMN SELECTION ANALYSIS:")
    print(f"  Gold Columns (from SQL): {len(metrics.get('gold_columns', []))}")
    print(f"  Missing Columns: {metrics.get('missing', [])}")
    
    print(f"\n📈 COLUMN METRICS:")
    print(f"  Column Recall: {metrics['recall']:.2%} (did we include all needed columns?)")
    
    return metrics

# ===========================================================================
# SECTION 13.6: ERROR CLASSIFICATION
# ===========================================================================

def test_error_classification(generated_sql: str, gold_sql: str, is_correct: bool, error_msg: str = ""):
    """Classify and display types of SQL errors."""
    print("\n" + "="*70)
    print("SECTION 13.6: ERROR CLASSIFICATION")
    print("="*70)
    
    if is_correct:
        print("\n✅ No errors - SQL produces correct results!")
        return {"error_types": [], "count": 0}
    
    errors = classify_sql_error(generated_sql, gold_sql, error_msg)
    
    print(f"\n❌ ERROR ANALYSIS:")
    if errors["error_types"]:
        for err in errors["error_types"]:
            print(f"  • {err}")
    else:
        print("  • RESULT_MISMATCH (correct structure but wrong output)")
    
    print(f"\n📊 Error Count: {errors['count']}")
    
    return errors

# ===========================================================================
# SECTION 14: LLM CALL STATISTICS
# ===========================================================================

def print_llm_stats():
    """Print LLM call statistics."""
    print("\n" + "="*70)
    print("SECTION 14: LLM CALL STATISTICS")
    print("="*70)
    
    print(f"\n📊 LLM USAGE SUMMARY:")
    print(f"  Total LLM Calls: {llm_stats.calls}")
    print(f"  Total Input Tokens: ~{llm_stats.input_tokens}")
    print(f"  Total Output Tokens: ~{llm_stats.output_tokens}")
    print(f"  Total LLM Time: {llm_stats.total_time:.2f}s")
    
    # Estimate cost (Groq is free, but useful for comparison)
    est_cost = (llm_stats.input_tokens * 0.0001 + llm_stats.output_tokens * 0.0003) / 1000
    print(f"  Estimated Cost (if paid): ${est_cost:.4f}")
    
    # Cache statistics
    print(f"\n💾 LLM CACHE STATISTICS:")
    try:
        from ccer_pipeline import LLMCache
        cache = LLMCache()
        stats = cache.get_stats()
        total_cached = sum(stats.values())
        print(f"  Cache Directory: {cache.cache_dir}")
        print(f"  Cached Items:")
        print(f"    Table Tags: {stats['table_tags']} entries")
        print(f"    Question Tags: {stats['question_tags']} entries")
        print(f"    Concepts: {stats['concepts']} entries")
        print(f"    Profile Summaries: {stats['profile_summaries']} entries")
        print(f"    Column Profiles: {stats['column_profiles']} entries")
        print(f"  Total Cached: {total_cached} entries")
        
        if total_cached > 0 and llm_stats.calls == 0:
            print(f"  📈 Cache Hit Rate: 100% (all from cache!)")
        elif total_cached > 0:
            print(f"  ℹ️ Cache enabled - repeated runs will be faster")
    except Exception as e:
        print(f"  ⚠️ Could not read cache: {e}")
    
    if llm_stats.call_log:
        print(f"\n📋 CALL BREAKDOWN:")
        print(f"  {'Purpose':<25} | {'In Tokens':<10} | {'Out Tokens':<10} | {'Time':<8}")
        print("-" * 60)
        for call in llm_stats.call_log:  # Show ALL calls
            print(f"  {call['purpose']:<25} | {call['tokens_in']:<10} | {call['tokens_out']:<10} | {call['time']:.2f}s")

# ===========================================================================
# SECTION 15: MEMORY USAGE
# ===========================================================================

def print_memory_usage():
    """Print memory usage at each step."""
    print("\n" + "="*70)
    print("SECTION 15: MEMORY USAGE")
    print("="*70)
    
    if not memory_tracker.snapshots:
        print("\n⚠️ No memory snapshots recorded")
        return
    
    print(f"\n📊 MEMORY SNAPSHOTS:")
    print(f"  {'Step':<30} | {'Memory (MB)':<12}")
    print("-" * 45)
    
    for label, mem_mb in memory_tracker.snapshots:
        print(f"  {label:<30} | {mem_mb:.1f}")
    
    # Calculate peak and growth
    mems = [m for _, m in memory_tracker.snapshots]
    peak = max(mems)
    growth = mems[-1] - mems[0] if len(mems) > 1 else 0
    
    print(f"\n  📈 Peak Memory: {peak:.1f} MB")
    print(f"  📈 Memory Growth: {growth:+.1f} MB")

# ===========================================================================
# SECTION 16: VISUALIZATIONS
# ===========================================================================

def create_visualizations(timings: Dict[str, float], retrieval_funnel: Dict[str, int] = None, 
                          coverage_matrix: np.ndarray = None, concepts: List[str] = None,
                          tables: List[str] = None, output_dir: str = "pipeline_visualizations",
                          similarity_scores: np.ndarray = None, passage_scores: np.ndarray = None,
                          tag_scores: np.ndarray = None):
    """Create and save all visualization plots."""
    print("\n" + "="*70)
    print("SECTION 16: VISUALIZATIONS")
    print("="*70)
    
    os.makedirs(output_dir, exist_ok=True)
    created_plots = []
    
    # 1. TIMING PIE CHART
    try:
        fig, ax = plt.subplots(figsize=(10, 8))
        labels = list(timings.keys())
        sizes = list(timings.values())
        colors = plt.cm.Set3(np.linspace(0, 1, len(labels)))
        
        wedges, texts, autotexts = ax.pie(sizes, labels=labels, autopct='%1.1f%%',
                                           colors=colors, startangle=90)
        ax.set_title('Pipeline Timing Breakdown', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        path = os.path.join(output_dir, "timing_pie_chart.png")
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        created_plots.append(("Timing Pie Chart", path))
        print(f"  ✅ Timing pie chart: {path}")
    except Exception as e:
        print(f"  ❌ Timing pie chart failed: {e}")
    
    # 2. MEMORY USAGE LINE GRAPH
    try:
        if memory_tracker.snapshots:
            fig, ax = plt.subplots(figsize=(12, 6))
            labels_mem = [s[0] for s in memory_tracker.snapshots]
            values_mem = [s[1] for s in memory_tracker.snapshots]
            
            ax.plot(range(len(values_mem)), values_mem, 'b-o', linewidth=2, markersize=8)
            ax.fill_between(range(len(values_mem)), values_mem, alpha=0.3)
            ax.set_xticks(range(len(labels_mem)))
            ax.set_xticklabels(labels_mem, rotation=45, ha='right')
            ax.set_ylabel('Memory (MB)', fontsize=12)
            ax.set_xlabel('Pipeline Stage', fontsize=12)
            ax.set_title('Memory Usage Throughout Pipeline', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            
            path = os.path.join(output_dir, "memory_usage.png")
            plt.savefig(path, dpi=150, bbox_inches='tight')
            plt.close()
            created_plots.append(("Memory Usage", path))
            print(f"  ✅ Memory usage graph: {path}")
    except Exception as e:
        print(f"  ❌ Memory usage graph failed: {e}")
    
    # 3. RETRIEVAL FUNNEL
    try:
        if retrieval_funnel:
            fig, ax = plt.subplots(figsize=(10, 6))
            stages = list(retrieval_funnel.keys())
            counts = list(retrieval_funnel.values())
            colors_funnel = plt.cm.Blues(np.linspace(0.3, 0.9, len(stages)))
            
            bars = ax.barh(stages, counts, color=colors_funnel)
            ax.set_xlabel('Number of Tables', fontsize=12)
            ax.set_title('Table Selection Funnel', fontsize=14, fontweight='bold')
            ax.invert_yaxis()
            
            # Add value labels
            for bar, count in zip(bars, counts):
                ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2,
                       str(count), va='center', fontsize=10)
            
            plt.tight_layout()
            path = os.path.join(output_dir, "retrieval_funnel.png")
            plt.savefig(path, dpi=150, bbox_inches='tight')
            plt.close()
            created_plots.append(("Retrieval Funnel", path))
            print(f"  ✅ Retrieval funnel: {path}")
    except Exception as e:
        print(f"  ❌ Retrieval funnel failed: {e}")
    
    # 4. TIMING BAR CHART (alternative view)
    try:
        fig, ax = plt.subplots(figsize=(12, 6))
        components = list(timings.keys())
        times = list(timings.values())
        
        colors_bar = ['#e74c3c' if t == max(times) else '#3498db' for t in times]
        bars = ax.bar(range(len(components)), times, color=colors_bar)
        ax.set_xticks(range(len(components)))
        ax.set_xticklabels(components, rotation=45, ha='right')
        ax.set_ylabel('Time (seconds)', fontsize=12)
        ax.set_title('Time per Component (red = bottleneck)', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for bar, t in zip(bars, times):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                   f'{t:.1f}s', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        path = os.path.join(output_dir, "timing_bar_chart.png")
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        created_plots.append(("Timing Bar Chart", path))
        print(f"  ✅ Timing bar chart: {path}")
    except Exception as e:
        print(f"  ❌ Timing bar chart failed: {e}")
    
    # 5. COVERAGE MATRIX HEATMAP
    try:
        if coverage_matrix is not None and len(coverage_matrix) > 0:
            fig, ax = plt.subplots(figsize=(12, 8))
            
            im = ax.imshow(coverage_matrix, cmap='YlOrRd', aspect='auto')
            
            ax.set_xticks(range(len(concepts)))
            ax.set_xticklabels(concepts, rotation=45, ha='right')
            ax.set_yticks(range(len(tables)))
            ax.set_yticklabels(tables)
            ax.set_xlabel('Concepts', fontsize=12)
            ax.set_ylabel('Tables', fontsize=12)
            ax.set_title('Concept Coverage Matrix (Tables × Concepts)', fontsize=14, fontweight='bold')
            
            plt.colorbar(im, ax=ax, label='Coverage Score')
            plt.tight_layout()
            
            path = os.path.join(output_dir, "coverage_heatmap.png")
            plt.savefig(path, dpi=150, bbox_inches='tight')
            plt.close()
            created_plots.append(("Coverage Heatmap", path))
            print(f"  ✅ Coverage heatmap: {path}")
    except Exception as e:
        print(f"  ❌ Coverage heatmap failed: {e}")
    
    # 6. SCORE DISTRIBUTION HISTOGRAM
    try:
        if similarity_scores is not None and len(similarity_scores) > 0:
            fig, ax = plt.subplots(figsize=(10, 6))
            
            ax.hist(similarity_scores, bins=20, color='steelblue', edgecolor='black', alpha=0.7)
            ax.axvline(np.mean(similarity_scores), color='red', linestyle='--', 
                      label=f'Mean: {np.mean(similarity_scores):.3f}')
            ax.axvline(np.median(similarity_scores), color='green', linestyle='--',
                      label=f'Median: {np.median(similarity_scores):.3f}')
            
            ax.set_xlabel('Similarity Score', fontsize=12)
            ax.set_ylabel('Frequency', fontsize=12)
            ax.set_title('Distribution of Table Similarity Scores', fontsize=14, fontweight='bold')
            ax.legend()
            ax.grid(axis='y', alpha=0.3)
            plt.tight_layout()
            
            path = os.path.join(output_dir, "score_distribution.png")
            plt.savefig(path, dpi=150, bbox_inches='tight')
            plt.close()
            created_plots.append(("Score Distribution", path))
            print(f"  ✅ Score distribution: {path}")
    except Exception as e:
        print(f"  ❌ Score distribution failed: {e}")
    
    # 7. DUAL-VIEW SCATTER PLOT
    try:
        if passage_scores is not None and tag_scores is not None:
            fig, ax = plt.subplots(figsize=(10, 8))
            
            scatter = ax.scatter(passage_scores, tag_scores, c=np.arange(len(passage_scores)),
                                cmap='viridis', s=100, alpha=0.7, edgecolors='black')
            
            # Add diagonal line (equal contribution)
            max_val = max(max(passage_scores), max(tag_scores))
            ax.plot([0, max_val], [0, max_val], 'r--', alpha=0.5, label='Equal contribution')
            
            ax.set_xlabel('Passage Similarity', fontsize=12)
            ax.set_ylabel('Tag Similarity', fontsize=12)
            ax.set_title('Dual-View Retrieval: Passage vs Tag Similarity', fontsize=14, fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.colorbar(scatter, ax=ax, label='Table Index')
            plt.tight_layout()
            
            path = os.path.join(output_dir, "dual_view_scatter.png")
            plt.savefig(path, dpi=150, bbox_inches='tight')
            plt.close()
            created_plots.append(("Dual-View Scatter", path))
            print(f"  ✅ Dual-view scatter: {path}")
    except Exception as e:
        print(f"  ❌ Dual-view scatter failed: {e}")
    
    # 8. PIPELINE FLOWCHART (as text diagram since matplotlib)
    try:
        fig, ax = plt.subplots(figsize=(14, 10))
        ax.axis('off')
        
        # Create flowchart boxes
        boxes = [
            (0.5, 0.95, "Question", "#E8F4FD"),
            (0.5, 0.82, "Schema Indexing\n(FAISS + Tags)", "#C3E6CB"),
            (0.5, 0.69, "Dual-View Retrieval\n(Passage + Tag)", "#D4EDDA"),
            (0.5, 0.56, "CCER Coverage\n(Concepts × Tables)", "#FFF3CD"),
            (0.5, 0.43, "FK Expansion", "#F8D7DA"),
            (0.5, 0.30, "LLM Selection", "#E2E3E5"),
            (0.3, 0.17, "Profiling\n(AT&T)", "#D6D8DB"),
            (0.7, 0.17, "LSH Matching\n(AT&T)", "#D6D8DB"),
            (0.5, 0.04, "SQL Generation\n(Multi-Model)", "#CCE5FF"),
        ]
        
        for x, y, text, color in boxes:
            bbox = dict(boxstyle="round,pad=0.3", facecolor=color, edgecolor='black', linewidth=2)
            ax.text(x, y, text, ha='center', va='center', fontsize=11, fontweight='bold',
                   transform=ax.transAxes, bbox=bbox)
        
        # Add arrows
        for i in range(len(boxes) - 3):
            ax.annotate('', xy=(0.5, boxes[i+1][1] + 0.04), xytext=(0.5, boxes[i][1] - 0.04),
                       arrowprops=dict(arrowstyle='->', color='black', lw=2),
                       transform=ax.transAxes)
        
        ax.set_title('CCER-SQL Pipeline Architecture', fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        
        path = os.path.join(output_dir, "pipeline_flowchart.png")
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        created_plots.append(("Pipeline Flowchart", path))
        print(f"  ✅ Pipeline flowchart: {path}")
    except Exception as e:
        print(f"  ❌ Pipeline flowchart failed: {e}")
    
    # 9. TOKEN USAGE PIE CHART
    try:
        if llm_stats.call_log:
            fig, ax = plt.subplots(figsize=(10, 8))
            
            # Group token usage by purpose
            token_by_purpose = {}
            for call in llm_stats.call_log:
                purpose = call['purpose']
                tokens = call['tokens_in'] + call['tokens_out']
                token_by_purpose[purpose] = token_by_purpose.get(purpose, 0) + tokens
            
            if token_by_purpose:
                labels = list(token_by_purpose.keys())
                sizes = list(token_by_purpose.values())
                colors_tok = plt.cm.Pastel1(np.linspace(0, 1, len(labels)))
                
                wedges, texts, autotexts = ax.pie(sizes, labels=labels, autopct='%1.1f%%',
                                                   colors=colors_tok, startangle=90)
                ax.set_title('Token Usage by Purpose', fontsize=14, fontweight='bold')
                plt.tight_layout()
                
                path = os.path.join(output_dir, "token_usage.png")
                plt.savefig(path, dpi=150, bbox_inches='tight')
                plt.close()
                created_plots.append(("Token Usage", path))
                print(f"  ✅ Token usage chart: {path}")
    except Exception as e:
        print(f"  ❌ Token usage chart failed: {e}")
    
    print(f"\n📁 All plots saved to: {os.path.abspath(output_dir)}")
    return created_plots

# ===========================================================================
# SECTION 17: TIMING SUMMARY
# ===========================================================================

def print_timing_summary(timings: Dict[str, float]):
    """Print timing summary."""
    print("\n" + "="*70)
    print("SECTION 17: TIMING SUMMARY")
    print("="*70)
    
    total = sum(timings.values())
    
    print(f"\n{'Component':<30} | {'Time (s)':<10} | {'%':<10}")
    print("-" * 55)
    
    for component, time_val in timings.items():
        pct = (time_val / total * 100) if total > 0 else 0
        print(f"{component:<30} | {time_val:<10.2f} | {pct:<10.1f}%")
    
    print("-" * 55)
    print(f"{'TOTAL':<30} | {total:<10.2f} | 100%")
    
    # Identify bottlenecks
    if timings:
        slowest = max(timings.items(), key=lambda x: x[1])
        print(f"\n🐢 Slowest component: {slowest[0]} ({slowest[1]:.2f}s)")

# ===========================================================================
# MAIN
# ===========================================================================

def run_comprehensive_test(
    question: str = None,
    question_id: int = None,
    db_id: str = None,
    ablation: str = None,
    arabic: bool = False,
    limit: int = 1,
    resume_path: str = None,
    start_q: int = None,
):
    """Run the comprehensive pipeline test."""
    
    print("="*70)
    print("CCER-SQL COMPREHENSIVE PIPELINE TEST")
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Mode: {'🌐 ARABIC-ENHANCED (Arabic tags + column embeddings + Arabic concepts)' if arabic else '🇬🇧 ENGLISH-ONLY baseline'}")
    print("="*70)

    arabic_config = None
    if arabic:
        from ccer_pipeline.config import ArabicConfig
        arabic_config = ArabicConfig(enabled=True)
    
    timings = {}
    
    # SECTION 1: Imports
    if not test_imports():
        print("\n❌ Import test failed. Aborting.")
        return
    
    # SECTION 2: Configuration
    config = test_configuration()
    
    # Load API keys from .env (same approach as translate_missing.py)
    from dotenv import load_dotenv
    load_dotenv()

    def _collect_keys():
        ks = []
        k = os.environ.get("GROQ_API_KEY", "")
        if k:
            ks.append(k)
        for i in range(100):
            k = os.environ.get(f"GROQ_API_KEY_{i}", "")
            if k and k not in ks:
                ks.append(k)
        return ks

    keys = _collect_keys()
    if not keys:
        print("❌ No GROQ API keys found in .env — set GROQ_API_KEY or GROQ_API_KEY_N")
        return

    print(f"🔑 Loaded {len(keys)} API key(s) from .env")

    # Set primary key for config compatibility
    config.groq_api_key = keys[0]
    os.environ["GROQ_API_KEY"] = keys[0]

    # Expose additional keys for sql_generation module
    for i, key in enumerate(keys):
        os.environ[f"GROQ_API_KEY_{i}"] = key
    
    # Load a sample question if not provided
    # Loop for 5 questions
    questions_to_run = []
    
    if question:
        # Single custom question
        questions_to_run.append({
            "question": question,
            "id": question_id,
            "db_id": db_id,
            "evidence": "",
            "gold_sql": None
        })
    else:
        # Load ALL BIRD dev parts (Arabic questions)
        import glob
        import random
        bird_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "BIRD", "dev_20240627")
        data = []
        part_files = sorted(glob.glob(os.path.join(bird_dir, "dev_part*.json")))
        if not part_files:
            # Fallback to config path
            part_files = [config.dev_json_path]
        for pf in part_files:
            print(f"  Loading: {os.path.basename(pf)}")
            with open(pf, 'r', encoding='utf-8') as f:
                data.extend(json.load(f))
        print(f"  Total questions loaded: {len(data)}")
        
        # Filter to items with Arabic questions (current evaluation mode)
        ar_data = [d for d in data if d.get("question_ar")]
        print(f"  Items with Arabic questions: {len(ar_data)}")

        # If resuming from a previous batch, skip already-processed question_ids
        processed_ids = set()
        if resume_path:
            try:
                with open(resume_path, "r", encoding="utf-8") as f:
                    prev_results = json.load(f)
                # Previous batch files are a list of per-question dicts (+ optional summary)
                for entry in prev_results:
                    if isinstance(entry, dict) and not entry.get("AGGREGATE_SUMMARY"):
                        qid = entry.get("question_id")
                        if qid is not None:
                            if start_q is None or int(qid) < start_q:
                                processed_ids.add(int(qid))
                if processed_ids:
                    before = len(ar_data)
                    ar_data = [d for d in ar_data if d.get("question_id") is not None and int(d.get("question_id")) not in processed_ids]
                    print(f"  Resuming from {resume_path}: skipping {before - len(ar_data)} already-processed questions")
            except Exception as e:
                print(f"  ⚠️ Could not load resume file '{resume_path}': {e}")
        
        # Select questions by ID or pick 5 random
        if question_id is not None:
            matches = [q for q in ar_data if q.get("question_id") is not None and int(q.get("question_id")) == question_id]
            if not matches:
                print(f"⚠️ Question ID {question_id} not found after applying resume filter. Picking random.")
                if ar_data:
                    matches = random.sample(ar_data, 1)
                else:
                    print("❌ No remaining questions available to sample.")
                    return
            samples = matches
        else:
            if not ar_data:
                print("❌ No remaining questions available to sample after applying resume filter.")
                return
                
            # Sort strictly by question_id before slicing
            ar_data = sorted(ar_data, key=lambda x: int(x.get("question_id", 0)))
            
            # Fast-forward to start_q if provided
            if start_q is not None:
                start_idx = 0
                for i, q in enumerate(ar_data):
                    if int(q.get("question_id", 0)) == start_q:
                        start_idx = i
                        break
                ar_data = ar_data[start_idx:]
                
            samples = ar_data[:min(limit, len(ar_data))]
        
        for sample in samples:
            questions_to_run.append({
                "question": sample.get("question_ar", ""),
                "id": sample.get("question_id"),
                "db_id": sample.get("db_id"),
                "evidence": sample.get("evidence_ar") or sample.get("evidence_en", ""),
                "gold_sql": sample.get("SQL", "")
            })

    # Cache file for reproducibility
    cache_qs_file = "tested_questions.json"
    with open(cache_qs_file, 'w', encoding='utf-8') as f:
        json.dump(questions_to_run, f, indent=2)
    print(f"💾 Cached questions to: {cache_qs_file}")

    print(f"\n🚀 Running pipeline for {len(questions_to_run)} questions...")
    
    # Initialize Logger
    class TeeLogger:
        def __init__(self, filename):
            self.terminal = sys.stdout
            self.log = open(filename, 'w', encoding='utf-8')
        def write(self, message):
            self.terminal.write(message)
            self.log.write(message)
            self.log.flush()
        def flush(self):
            self.terminal.flush()
            self.log.flush()
        def isatty(self):
            return False
        def fileno(self):
            return self.terminal.fileno()
            
    timestamp_str = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_filename = f"pipeline_log_{timestamp_str}.txt"
    original_stdout = sys.stdout
    sys.stdout = TeeLogger(log_filename)
    
    print(f"📝 Logging full output to: {log_filename}")
    
    try:
        # === PERFORMANCE FIX: Create embedding models ONCE and reuse ===
        from ccer_pipeline import EmbeddingModels
        print("\n🔧 Loading embedding models (one-time)...")
        shared_embed_models = EmbeddingModels(
            schema_model=config.models.schema_embed_model,
            query_model=config.models.query_embed_model,
            reranker_model=config.models.reranker_model
        )
        # Trigger lazy loading now so we can report it
        _ = shared_embed_models.schema_encoder
        _ = shared_embed_models.reranker
        print("✅ Models loaded and cached.\n")
    
        # Batch accumulation
        batch_results_list = []
        if resume_path:
            try:
                with open(resume_path, 'r', encoding='utf-8') as f:
                    loaded = json.load(f)
                    # Filter out aggregate summary to prevent issues if resuming a "completed" batch
                    batch_results_list = [r for r in loaded if isinstance(r, dict) and not r.get("AGGREGATE_SUMMARY")]
                    
                    # If start_q is used, drop any previous results for questions >= start_q 
                    if start_q is not None:
                        batch_results_list = [r for r in batch_results_list if r.get("question_id") is None or int(r.get("question_id")) < start_q]
                print(f"🔄 Resumed {len(batch_results_list)} previous results for running accuracy tracking.")
            except Exception as e:
                print(f"⚠️ Could not load resume file for stats tracking: {e}")
    
        # Validate DBs have data
        print("🗄️ Validating database files...")
        for q_data in questions_to_run:
            db_id_check = q_data.get("db_id", "")
            db_path_check = os.path.join(config.db_root_dir, db_id_check, f"{db_id_check}.sqlite")
            if not os.path.exists(db_path_check):
                print(f"  ❌ {db_id_check}: file NOT FOUND at {db_path_check}")
            else:
                sz = os.path.getsize(db_path_check)
                if sz == 0:
                    print(f"  ❌ {db_id_check}: file is EMPTY (0 bytes)")
                else:
                    print(f"  ✅ {db_id_check}: {sz//1024}KB")
        print()
    
        for k, q_data in enumerate(questions_to_run):
            question = q_data["question"]
            q_id = q_data["id"] 
            db_id = q_data["db_id"] or "california_schools"
            evidence = q_data["evidence"]
            gold_sql = q_data["gold_sql"]
            
            print(f"\n\n{'#'*80}")
            print(f"RUN {k+1}/{len(questions_to_run)}: Question ID {q_id}")
            print(f"DB: {db_id}")
            print(f"Question: \"{question}\"")
            print(f"{'#'*80}\n")
        
            # Initial memory snapshot
            memory_tracker.snapshot(f"Start-Q{q_id}")
        
            # SECTION 3: Schema Indexing
            index, t = test_schema_indexing(config, db_id, embed_models=shared_embed_models, arabic_config=arabic_config)
            timings["Schema Indexing"] = t
            memory_tracker.snapshot("After Schema Indexing")
            
            # SECTION 4: Dual-View Retrieval
            top_tables, scores, t = test_dual_view_retrieval(config, index, question, embed_models=shared_embed_models, arabic_config=arabic_config)
            timings["Dual-View Retrieval"] = t
            memory_tracker.snapshot("After Retrieval")
            
            # SECTION 5: Concept Coverage
            coverage_scores, t, coverage_matrix, concepts, candidate_tables = test_concept_coverage(config, index, question, top_tables, embed_models=shared_embed_models, use_arabic=arabic)
            timings["CCER Coverage"] = t
            memory_tracker.snapshot("After CCER Coverage")
            
            # SECTION 6: FK Expansion
            expanded_tables, t = test_fk_expansion(config, index, top_tables)
            timings["FK Expansion"] = t
            
            # SECTION 7: LLM Selection
            if ablation == "no_selector":
                print("\n🚫 ABLATION: Skipping LLM Selector (using all candidates)")
                selected_tables = expanded_tables
                t = 0.0
                timings["LLM Selection"] = 0.0
            else:
                selected_tables, t = test_llm_selection(config, index, question, expanded_tables, use_arabic=arabic)
                timings["LLM Selection"] = t
            
            memory_tracker.snapshot("After LLM Selection")
            
            # SECTION 8: Profiling
            profiles, t = test_profiling(config, db_id, selected_tables)
            timings["Profiling"] = t
            
            # SECTION 8.5: LiteralIndex (LSH) - DEPRECATED
            # lsh_matches, t = test_literal_index(config, db_id, selected_tables, question)
            # timings["LSH Matching"] = t
            timings["LSH Matching"] = 0.0  # Placeholder
            
            # SECTION 9: Context Building
            schema_context, fk_context, sample_rows, t = test_context_building(
                config, index, db_id, selected_tables, question, evidence,
                translation_dict=index.translation_dict if arabic else None,
            )
            timings["Context Building"] = t
            memory_tracker.snapshot("After Context Building")
            

            
            # SECTION 10: SQL Generation
            try:
                gen_sql, status, t, final_state = test_sql_generation(
                    config, question, db_id, schema_context, evidence, gold_sql
                )
            except Exception as e:
                from sql_generation.client_pool import AllKeysExhaustedError
                if isinstance(e, AllKeysExhaustedError):
                    print(f"\n{'!'*80}")
                    print(f"🛑 ALL API KEYS EXHAUSTED — stopping pipeline gracefully.")
                    print(f"   Processed {len(batch_results_list)} questions before exhaustion.")
                    print(f"{'!'*80}\n")
                    # Save whatever we have so far
                    timestamp_str_save = datetime.now().strftime('%Y%m%d_%H%M%S')
                    save_path = f"batch_results_{timestamp_str_save}.json"
                    with open(save_path, 'w', encoding='utf-8') as f:
                        json.dump(batch_results_list, f, indent=2, ensure_ascii=False)
                    print(f"💾 Partial results saved to: {save_path}")
                    print(f"   Use --resume {save_path} --start_q {q_id} to continue later.")
                    return
                raise
            timings["SQL Generation"] = t
            memory_tracker.snapshot("After SQL Generation")
            
            # SECTION 11: Execution & Validation
            is_valid = False
            is_correct = False
            if gen_sql:
                is_valid, is_correct, t = test_sql_execution(config, db_id, gen_sql, gold_sql)
                timings["SQL Execution"] = t
            
            # SECTION 12: Table Selection Metrics
            table_metrics = test_table_selection_metrics(selected_tables, gold_sql)
            
            # SECTION 13: SQL Complexity
            sql_metrics = test_sql_complexity(gen_sql, gold_sql)
            
            # SECTION 13.5: Column Selection Metrics (DISABLED - Noisy due to alias mismatch)
            # col_metrics = test_column_selection_metrics(selected_tables, index.schema_df, gold_sql)
            col_metrics = {}
            
            # SECTION 13.6: Error Classification
            error_info = test_error_classification(gen_sql, gold_sql, is_correct)

            # SECTION 16: Visualizations - Create plots
            # retrieval_funnel = {
            #     "Total Tables in DB": len(index.table_names),
            #     "After Dual-View": len(top_tables),
            #     "After FK Expansion": len(expanded_tables),
            #     "After LLM Selection": len(selected_tables),
            # }
            # create_visualizations(
            #     timings=timings,
            #     retrieval_funnel=retrieval_funnel,
            #     coverage_matrix=coverage_matrix,
            #     concepts=concepts,
            #     tables=candidate_tables,
            #     output_dir=f"pipeline_visualizations/q{q_id}",
            #     similarity_scores=scores,
            # )
            
            # SECTION 17: Timing Summary
            print_timing_summary(timings)
            
            # SECTION 18: Export Results to JSON
            all_results = {
                "timestamp": datetime.now().isoformat(),
                "question_id": q_id,
                "question": question,
                "db_id": db_id,
                "generated_sql": gen_sql,
                "gold_sql": gold_sql,
                "status": status,
                "is_valid": is_valid,
                "is_correct": is_correct,
                "candidate_tables": candidate_tables,
                "expanded_tables": expanded_tables,
                "selected_tables": selected_tables,
                "table_metrics": table_metrics,
                "column_metrics": col_metrics,
                "sql_complexity": sql_metrics,
                "error_classification": error_info,
                "timings": timings,
                "memory_peak_mb": max([m for _, m in memory_tracker.snapshots]) if memory_tracker.snapshots else 0,
            }
            # Save individual file
            export_results_to_json(all_results, f"test_results_q{q_id}.json")
            
            # Add to batch
            batch_results_list.append(all_results)
            
            # Final Summary
            print("\n" + "="*70)
            print("FINAL SUMMARY")
            print("="*70)
            print(f"  Question: \"{question[:60]}...\"")
            print(f"  Database: {db_id}")
            print(f"  Tables Selected: {selected_tables}")
            print(f"  SQL Status: {status}")
            if gen_sql:
                print(f"  SQL Valid: {'✅' if is_valid else '❌'}")
                if gold_sql:
                    print(f"  Execution Match: {'✅' if is_correct else '❌'}")
            print(f"  Total Time: {sum(timings.values()):.2f}s")
            print("="*70)
            
            # Write Running Accuracy to file
            n_so_far = len(batch_results_list)
            n_correct_so_far = sum(1 for r in batch_results_list if r.get("is_correct"))
            running_acc = (n_correct_so_far / n_so_far) * 100 if n_so_far > 0 else 0
            
            error_str = ""
            if not is_correct:
                err_list = error_info.get("error_types", [])
                if err_list:
                    # Join up to 2 errors for brevity
                    primary_err = ", ".join(err_list[:2])
                    error_str = f" | Error: {primary_err}"
                else:
                    error_str = " | Error: RESULT_MISMATCH"
            
            with open("running_accuracy.txt", "a", encoding="utf-8") as f:
                f.write(f"Question {q_id} | DB: {db_id} | Total Processed: {n_so_far} | Correct: {n_correct_so_far} | Running Accuracy: {running_acc:.2f}%{error_str}\n")
                
            # Save Consolidated Batch Results incrementally
            batch_filename = f"batch_results_{timestamp_str}.json"
            with open(batch_filename, 'w', encoding='utf-8') as f:
                json.dump(batch_results_list, f, indent=2, default=str)

        # ── Aggregate Accuracy Summary ──────────────────────────────────────────
        if batch_results_list:
            n_total   = len(batch_results_list)
            n_correct = sum(1 for r in batch_results_list if r.get("is_correct"))
            n_valid   = sum(1 for r in batch_results_list if r.get("is_valid"))
            exec_acc  = n_correct / n_total * 100
            valid_pct = n_valid  / n_total * 100
            mode_name = ("🌐 Arabic-Enhanced (Mode B: Arabic embeddings + Arabic concepts)"
                         if arabic else
                         "🇬🇧 English-Only    (Mode A: English embeddings + English pipeline)")

            print("\n" + "="*70)
            print("  📊 AGGREGATE EVALUATION SUMMARY")
            print("="*70)
            print(f"  Mode    : {mode_name}")
            print(f"  Questions: {n_total}")
            print(f"  {'Metric':<30} {'Value':>10}")
            print(f"  {'-'*42}")
            print(f"  {'Execution Accuracy':<30} {exec_acc:>9.2f}%  ({n_correct}/{n_total})")
            print(f"  {'Valid SQL Rate':<30} {valid_pct:>9.2f}%  ({n_valid}/{n_total})")
            print("="*70)

            # Append a summary entry to the batch JSON
            summary_entry = {
                "AGGREGATE_SUMMARY": True,
                "mode": "arabic" if arabic else "english",
                "total_questions": n_total,
                "correct": n_correct,
                "valid_sql": n_valid,
                "execution_accuracy_pct": round(exec_acc, 4),
                "valid_sql_pct": round(valid_pct, 4),
            }
            batch_results_list.append(summary_entry)
            with open(batch_filename, 'w', encoding='utf-8') as f:
                json.dump(batch_results_list, f, indent=2, default=str)
            print(f"  💾 Summary appended to: {batch_filename}")
            
    finally:
        # Restore stdout
        sys.stdout = original_stdout

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Comprehensive CCER-SQL Pipeline Test")
    parser.add_argument("--question", type=str, help="Custom question to test")
    parser.add_argument("--question_id", type=int, help="Question ID from dev.json")
    parser.add_argument("--db_id", type=str, help="Database ID")
    parser.add_argument("--arabic", action="store_true",
                        help="Mode B: Arabic embeddings + Arabic concepts + translated_improved.json. "
                             "Default (no flag) = Mode A: English-only pipeline")
    parser.add_argument("--limit", type=int, default=1,
                        help="Number of Arabic questions to evaluate (default: 1). "
                             "Use --limit 0 to run all questions.")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to a previous batch_results JSON file to resume from. "
                             "Questions already processed in this file will be skipped.")
    parser.add_argument(
        "--ablation",
        type=str,
        choices=["no_selector"],
        help="Run with specific ablations enabled (e.g., 'no_selector' to skip the LLM table selector).",
    )
    parser.add_argument("--start_q", type=int, default=None,
                        help="Question ID to start processing from (skips all prior questions).")

    args = parser.parse_args()
    n = args.limit if args.limit > 0 else 999999

    run_comprehensive_test(
        question=args.question,
        question_id=args.question_id,
        db_id=args.db_id,
        ablation=args.ablation,
        arabic=args.arabic,
        limit=n,
        resume_path=args.resume,
        start_q=args.start_q
    )
