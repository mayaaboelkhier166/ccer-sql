# ===========================================
# CCER Pipeline - Main Runner
# ===========================================
"""
Run the CCER pipeline with optional comparison mode.

Usage:
    python run_pipeline.py                    # Normal run with LLM selection
    python run_pipeline.py --no-llm           # Run without LLM selection
    python run_pipeline.py --compare          # Run both modes and compare
    python run_pipeline.py --limit 10         # Test with 10 questions
"""

import gc
import json
import argparse
from typing import Dict, List, Any, Optional
from tqdm.auto import tqdm

from ccer_pipeline import (
    PipelineConfig,
    LLMCache,
    LLMClient,
    EmbeddingModels,
    SchemaIndexer,
    TableRetriever,
    FKGraphExpander,
    ConceptExtractor,
    SchemaSelector,
    ContextBuilder,
    Evaluator,
    RetrievalMetrics,
    ColumnMetrics,
)


class CCERPipeline:
    """
    Main CCER Pipeline orchestrator.
    
    Combines dual-view retrieval, FK graph expansion,
    concept coverage, and optional LLM schema selection.
    """
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        
        # Initialize cache
        self.cache = LLMCache(
            cache_dir=config.cache.cache_dir,
            enabled=config.cache.enabled,
        )
        
        # Initialize components
        self.llm = LLMClient(
            api_key=config.groq_api_key,
            model=config.models.llm_model,
            cache=self.cache,
        )
        
        self.embeddings = EmbeddingModels(
            schema_model=config.models.schema_embed_model,
            query_model=config.models.query_embed_model,
            reranker_model=config.models.reranker_model,
        )
        
        self.indexer = SchemaIndexer(self.embeddings, self.llm)
        self.retriever = TableRetriever(
            self.embeddings, 
            self.llm,
            alpha=config.retrieval.alpha,
        )
        self.expander = FKGraphExpander(max_hops=config.retrieval.max_hops)
        self.concept_extractor = ConceptExtractor(
            self.embeddings,
            self.llm,
            col_weight=config.retrieval.concept_col_weight,
            tag_weight=config.retrieval.concept_tag_weight,
        )
        self.schema_selector = SchemaSelector(self.llm)
        self.context_builder = ContextBuilder(
            db_root_dir=config.db_root_dir,
            llm_client=self.llm
        )
        self.evaluator = Evaluator()
        
        # Schema cache (per DB)
        self._schema_cache: Dict[str, Any] = {}
    
    def process_question(
        self,
        question: str,
        db_id: str,
        schema: Dict[str, Any],
        use_llm_selection: bool = True,
    ) -> Dict[str, Any]:
        """
        Process a single question through the pipeline.
        
        Args:
            question: Natural language question
            db_id: Database identifier
            schema: Database schema dict
            use_llm_selection: Whether to use LLM for final selection
        
        Returns:
            Dict with all pipeline outputs
        """
        # Get or build schema index
        if db_id not in self._schema_cache:
            self._schema_cache[db_id] = self.indexer.build_index(schema)
        index = self._schema_cache[db_id]
        
        cfg = self.config.retrieval
        
        # 1. Dual-view retrieval
        initial_tables = self.retriever.retrieve(
            question=question,
            index=index,
            top_k=cfg.top_k,
            overshoot_k=cfg.overshoot_k,
        )
        
        # 2. Cross-encoder reranking
        initial_tables, cross_encoder_scores = self.retriever.rerank(
            question=question,
            candidate_tables=initial_tables,
            schema_df=index.schema_df,
            top_k=cfg.top_k,
        )
        
        # 3. FK graph expansion
        base_tables = self.expander.expand(
            initial_tables=initial_tables,
            fk_graph=index.fk_graph,
        )
        
        # 4. CCER concept coverage
        concepts = self.concept_extractor.extract(question)
        coverage, table_list = self.concept_extractor.compute_coverage(
            concepts=concepts,
            index=index,
            restrict_tables=base_tables,
            power_exponent=cfg.power_exponent,
            sim_threshold=cfg.sim_threshold,
        )
        
        # 5. Table importance scoring
        base_ranks = {t: i for i, t in enumerate(base_tables)}
        cross_encoder_scores_full = {t: cross_encoder_scores.get(t, 0.0) for t in table_list}
        
        table_importance = self.concept_extractor.score_tables(
            coverage=coverage,
            table_list=table_list,
            cross_encoder_scores=cross_encoder_scores_full,
            base_ranks=base_ranks,
            coverage_weight=cfg.scoring_coverage_weight,
        )
        
        # 6. LLM schema selection (optional)
        if use_llm_selection:
            schema_selection = self.schema_selector.select(
                question=question,
                schema_df=index.schema_df,
                candidate_tables=base_tables,
                table_importance=table_importance,
            )
            if schema_selection:
                retrieved_tables = sorted(schema_selection.keys())
                selected_columns = schema_selection
            else:
                retrieved_tables = sorted(base_tables)
                selected_columns = None
        else:
            retrieved_tables = sorted(base_tables)
            selected_columns = None
            schema_selection = None
        
        # 7. Fetch sample rows (LLM-Enhanced)
        sample_rows, ambiguous_cols, filter_values = self.context_builder.fetch_relevant_sample_rows(
            db_id=db_id,
            tables=retrieved_tables,
            question=question,
            evidence=q.get("evidence", ""),
            max_rows=2,
            use_llm=True
        )
        
        # 8. Build context (with LLM Pruning)
        context_text = self.context_builder.format_schema_context(
            schema_df=index.schema_df,
            tables=retrieved_tables,
            selected_columns=selected_columns,
            sample_rows=sample_rows,
            question=question,
            db_id=db_id,
            llm_filter_values=filter_values
        )
        
        relations_text = self.context_builder.format_fk_relations(
            fk_graph=index.fk_graph,
            tables=retrieved_tables,
        )
        
        return {
            "initial_tables": initial_tables,
            "base_tables": base_tables,
            "retrieved_tables": retrieved_tables,
            "concepts": concepts,
            "table_importance": table_importance,
            "schema_selection": schema_selection,
            "context_text": context_text,
            "relations_text": relations_text,
        }
    
    def run(
        self,
        use_llm_selection: bool = None,
    ) -> tuple:
        """
        Run the full pipeline on dev data.
        
        Args:
            use_llm_selection: Override config setting
        
        Returns:
            Tuple of (RetrievalMetrics, ColumnMetrics)
        """
        cfg = self.config
        use_llm = use_llm_selection if use_llm_selection is not None else cfg.use_llm_selection
        
        # Load data
        with open(cfg.dev_json_path, "r", encoding="utf-8") as f:
            dev_data = json.load(f)
        with open(cfg.schema_json_path, "r", encoding="utf-8") as f:
            schemas = json.load(f)
        
        schema_map = {s["db_id"]: s for s in schemas}
        
        print(f"📚 Loaded {len(dev_data)} questions and {len(schemas)} schemas")
        print(f"🔧 LLM selection: {'ON' if use_llm else 'OFF'}")
        print(f"💾 Cache: {'ON' if cfg.cache.enabled else 'OFF'}")
        
        if cfg.limit:
            dev_data = dev_data[:cfg.limit]
            print(f"⚡ TEST MODE: processing {cfg.limit} questions")
        
        table_metrics = RetrievalMetrics()
        column_metrics = ColumnMetrics()
        results: List[Dict[str, Any]] = []
        
        for q in tqdm(dev_data, desc="Processing Questions"):
            db_id = q["db_id"]
            question = q["question_en"]
            sql = q.get("SQL", "")
            
            schema = schema_map.get(db_id)
            if schema is None:
                print(f"⚠️ Missing schema for {db_id}")
                continue
            
            try:
                output = self.process_question(
                    question=question,
                    db_id=db_id,
                    schema=schema,
                    use_llm_selection=use_llm,
                )
                
                # Get schema index for column extraction
                index = self._schema_cache[db_id]
                
                # --- Table metrics ---
                gold_tables = self.evaluator.extract_gold_tables(
                    sql, 
                    schema["table_names_original"]
                )
                table_hits, table_recall, table_precision = self.evaluator.update_table_metrics(
                    table_metrics,
                    gold_tables,
                    output["retrieved_tables"],
                )
                
                # --- Column metrics ---
                gold_columns = self.evaluator.extract_gold_columns(
                    sql,
                    schema["table_names_original"],
                    schema["column_names_original"],
                )
                retrieved_columns = self.evaluator.get_retrieved_columns(
                    output.get("schema_selection"),
                    output["retrieved_tables"],
                    index.schema_df,
                )
                col_hits, col_recall, col_precision = self.evaluator.update_column_metrics(
                    column_metrics,
                    gold_columns,
                    retrieved_columns,
                )
                
                # Store result
                results.append({
                    "db_id": db_id,
                    "question_id": q["question_id"],
                    "question_en": question,
                    "SQL": sql,
                    "gold_tables": gold_tables,
                    "table_hits": table_hits,
                    "table_recall": table_recall,
                    "table_precision": table_precision,
                    "gold_columns": [list(c) for c in gold_columns],
                    "retrieved_columns": [list(c) for c in retrieved_columns],
                    "column_hits": [list(c) for c in col_hits],
                    "column_recall": col_recall,
                    "column_precision": col_precision,
                    **output,
                })
                
                if cfg.show_debug:
                    print(f"\nDB: {db_id} | Gold tables: {gold_tables}")
                    print(f"Retrieved tables: {output['retrieved_tables']}")
                    print(f"Table Recall: {table_recall:.3f} | Precision: {table_precision:.3f}")
                    print(f"Gold cols: {len(gold_columns)} | Retrieved cols: {len(retrieved_columns)}")
                    print(f"Column Recall: {col_recall:.3f} | Precision: {col_precision:.3f}")
                
            except Exception as e:
                print(f"⚠️ Failed {db_id}: {e}")
                continue
        
        # Save results
        output_path = cfg.output_path
        if not use_llm:
            output_path = output_path.replace(".jsonl", "_no_llm.jsonl")
        
        with open(output_path, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        
        print(f"\n💾 Saved to {output_path}")
        print(f"\n{table_metrics.summary()}")
        print(f"\n{column_metrics.summary()}")
        
        # Cache stats
        if cfg.cache.enabled:
            stats = self.cache.get_stats()
            print(f"\n📦 Cache stats: {stats}")
        
        gc.collect()
        return table_metrics, column_metrics


def run_comparison(config: PipelineConfig) -> None:
    """Run both modes and compare metrics."""
    pipeline = CCERPipeline(config)
    
    print("\n" + "="*70)
    print("🔬 COMPARISON MODE: Running with and without LLM selection")
    print("="*70)
    
    print("\n📊 Running WITHOUT LLM selection...")
    tbl_no_llm, col_no_llm = pipeline.run(use_llm_selection=False)
    
    print("\n📊 Running WITH LLM selection...")
    tbl_llm, col_llm = pipeline.run(use_llm_selection=True)
    
    print("\n" + "="*70)
    print("📊 TABLE-LEVEL COMPARISON")
    print("="*70)
    print(f"\n{'Metric':<25} {'No LLM':>12} {'With LLM':>12} {'Diff':>12}")
    print("-" * 70)
    
    table_comparisons = [
        ("Macro Recall", tbl_no_llm.macro_recall, tbl_llm.macro_recall),
        ("Macro Precision", tbl_no_llm.macro_precision, tbl_llm.macro_precision),
        ("Micro Recall", tbl_no_llm.micro_recall, tbl_llm.micro_recall),
        ("Micro Precision", tbl_no_llm.micro_precision, tbl_llm.micro_precision),
        ("Avg Retrieved/Q", tbl_no_llm.avg_retrieved_per_question, tbl_llm.avg_retrieved_per_question),
    ]
    
    for name, no_llm, with_llm in table_comparisons:
        diff = with_llm - no_llm
        sign = "+" if diff > 0 else ""
        print(f"{name:<25} {no_llm:>12.4f} {with_llm:>12.4f} {sign}{diff:>11.4f}")
    
    print("\n" + "="*70)
    print("📋 COLUMN-LEVEL COMPARISON")
    print("="*70)
    print(f"\n{'Metric':<25} {'No LLM':>12} {'With LLM':>12} {'Diff':>12}")
    print("-" * 70)
    
    col_comparisons = [
        ("Macro Recall", col_no_llm.macro_recall, col_llm.macro_recall),
        ("Macro Precision", col_no_llm.macro_precision, col_llm.macro_precision),
        ("Micro Recall", col_no_llm.micro_recall, col_llm.micro_recall),
        ("Micro Precision", col_no_llm.micro_precision, col_llm.micro_precision),
        ("Avg Retrieved/Q", col_no_llm.avg_retrieved_per_question, col_llm.avg_retrieved_per_question),
    ]
    
    for name, no_llm, with_llm in col_comparisons:
        diff = with_llm - no_llm
        sign = "+" if diff > 0 else ""
        print(f"{name:<25} {no_llm:>12.4f} {with_llm:>12.4f} {sign}{diff:>11.4f}")


def main():
    parser = argparse.ArgumentParser(description="CCER Pipeline Runner")
    parser.add_argument("--no-llm", action="store_true", help="Disable LLM selection")
    parser.add_argument("--compare", action="store_true", help="Run comparison mode")
    parser.add_argument("--limit", type=int, default=None, help="Limit questions")
    parser.add_argument("--no-cache", action="store_true", help="Disable caching")
    parser.add_argument("--debug", action="store_true", help="Show debug output")
    args = parser.parse_args()
    
    # Create config
    config = PipelineConfig(
        limit=args.limit,
        show_debug=args.debug,
        use_llm_selection=not args.no_llm,
    )
    config.cache.enabled = not args.no_cache
    
    if args.compare:
        run_comparison(config)
    else:
        pipeline = CCERPipeline(config)
        pipeline.run()


if __name__ == "__main__":
    main()
