#!/usr/bin/env python
"""
Arabic A/B Evaluation — Full BIRD Dev Set
==========================================
Runs the full evaluation pipeline twice (Arabic ON vs OFF)
and produces a comparison report.

Usage:
    python run_arabic_eval.py                    # Full dev set (1534 questions)
    python run_arabic_eval.py --limit 50         # Quick test (50 questions)
    python run_arabic_eval.py --resume           # Resume from checkpoint
"""

import os
import sys
import json
import time
import argparse
from datetime import datetime

# Force UTF-8 on Windows
os.environ["PYTHONUTF8"] = "1"

class Logger:
    def __init__(self, filename="arabic_eval_v2.log"):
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

sys.stdout = Logger()
sys.stderr = sys.stdout

from ccer_pipeline import PipelineConfig
from ccer_pipeline.config import ArabicConfig


def run_evaluation(config, data, schemas, label, limit=None, resume_from=0):
    """Run CCER pipeline evaluation and return per-question results."""
    from ccer_pipeline import (
        LLMCache, LLMClient, EmbeddingModels,
        SchemaIndexer, TableRetriever, FKGraphExpander,
        ConceptExtractor, SchemaSelector,
    )
    from ccer_pipeline.evaluator import Evaluator, RetrievalMetrics, ColumnMetrics
    from ccer_pipeline.optimizer import compute_recall_at_k, compute_mrr

    # Initialize components
    cache = LLMCache(cache_dir=config.cache.cache_dir, enabled=config.cache.enabled)
    llm = LLMClient(api_key=config.groq_api_key, model=config.models.llm_model, cache=cache)
    embeddings = EmbeddingModels(
        schema_model=config.models.schema_embed_model,
        query_model=config.models.query_embed_model,
        reranker_model=config.models.reranker_model,
    )
    indexer = SchemaIndexer(embeddings, llm)
    retriever = TableRetriever(
        embeddings, llm, alpha=config.retrieval.alpha,
        arabic_config=config.arabic,
    )
    expander = FKGraphExpander(max_hops=config.retrieval.max_hops)
    concept_extractor = ConceptExtractor(
        embeddings, llm,
        col_weight=config.retrieval.concept_col_weight,
        tag_weight=config.retrieval.concept_tag_weight,
    )
    evaluator = Evaluator()

    schema_map = {s["db_id"]: s for s in schemas}
    schema_cache = {}
    results = []
    correct = 0
    total = 0
    errors = 0

    print(f"\n  [Initialization] Eagerly loading AI models into memory to prevent process deadlocks...")
    # Force load PyTorch models before any FAISS/threading occurs
    _ = embeddings.schema_encoder
    _ = embeddings.query_encoder
    if getattr(config.retrieval, 'use_cross_encoder_tables', False):
        _ = embeddings.reranker
    print(f"  [Initialization] Models loaded successfully.\n")

    questions = data[:limit] if limit else data

    print(f"\n{'='*60}")
    print(f"  {label}: Evaluating {len(questions)} questions")
    print(f"  Arabic: {'ENABLED' if config.arabic.enabled else 'DISABLED'}")
    print(f"{'='*60}")

    t0 = time.time()

    for i, q in enumerate(questions):
        if i < resume_from:
            continue

        db_id = q["db_id"]
        question = q.get("question_ar", q.get("question", ""))
        gold_sql = q.get("SQL", "")
        schema = schema_map.get(db_id)

        if schema is None:
            errors += 1
            continue

        try:
            # Build index (cached)
            if db_id not in schema_cache:
                schema_cache[db_id] = indexer.build_index(
                    schema,
                    arabic_config=config.arabic if config.arabic.enabled else None,
                )
            index = schema_cache[db_id]

            # Retrieve
            initial_tables = retriever.retrieve(
                question=question, index=index,
                top_k=config.retrieval.top_k,
                overshoot_k=config.retrieval.overshoot_k,
            )

            # Cross-encoder reranking (if enabled)
            if getattr(config.retrieval, 'use_cross_encoder_tables', False):
                initial_tables, _ = retriever.rerank(
                    question=question,
                    candidate_tables=initial_tables,
                    schema_df=index.schema_df,
                    top_k=config.retrieval.top_k,
                    translation_dict=index.translation_dict,
                )
            else:
                initial_tables = initial_tables[:config.retrieval.top_k]

            # FK expansion
            base_tables = expander.expand(initial_tables, index.fk_graph)

            # Concepts + coverage
            concepts = concept_extractor.extract(question)
            coverage, table_list = concept_extractor.compute_coverage(
                concepts=concepts, index=index, restrict_tables=base_tables,
                power_exponent=getattr(config.retrieval, 'power_exponent', 3.0),
                sim_threshold=getattr(config.retrieval, 'sim_threshold', 0.4),
            )

            # Scoring
            table_importance = concept_extractor.score_tables(
                coverage=coverage, table_list=table_list,
                base_similarity_scores=None,
                coverage_weight=config.retrieval.scoring_coverage_weight,
            )

            ranked = sorted(table_importance.items(), key=lambda x: x[1], reverse=True)
            retrieved_tables = [t[0] for t in ranked]

            # Evaluate
            gold_tables = evaluator.extract_gold_tables(gold_sql, schema["table_names_original"])
            recall = compute_recall_at_k(retrieved_tables, list(gold_tables), k=5)
            mrr = compute_mrr(retrieved_tables, list(gold_tables))

            is_perfect = recall == 1.0
            if is_perfect:
                correct += 1
            total += 1

            print(f"  > Done Q{i} ({db_id}): R@5={recall:.2f}")

            results.append({
                "idx": i,
                "db_id": db_id,
                "recall_at_5": recall,
                "mrr": mrr,
                "perfect": is_perfect,
                "retrieved": retrieved_tables[:8],
                "gold": list(gold_tables),
            })

            # Progress
            if (i + 1) % 10 == 0:
                elapsed = time.time() - t0
                rate = (i + 1) / elapsed
                eta = (len(questions) - i - 1) / rate if rate > 0 else 0
                acc = correct / total if total > 0 else 0
                print(f"  [{i+1}/{len(questions)}] R@5={acc:.3f} "
                      f"({elapsed:.0f}s elapsed, ~{eta:.0f}s remaining)")

        except Exception as e:
            errors += 1
            total += 1
            results.append({
                "idx": i, "db_id": db_id,
                "recall_at_5": 0.0, "mrr": 0.0, "perfect": False,
                "error": str(e),
            })
            if errors <= 5:
                print(f"  ⚠️ Error q{i} ({db_id}): {e}")

    elapsed = time.time() - t0
    avg_recall = sum(r["recall_at_5"] for r in results) / len(results) if results else 0
    avg_mrr = sum(r["mrr"] for r in results) / len(results) if results else 0
    perfect_rate = correct / total if total > 0 else 0

    summary = {
        "label": label,
        "arabic_enabled": config.arabic.enabled,
        "total": total,
        "errors": errors,
        "avg_recall_at_5": avg_recall,
        "avg_mrr": avg_mrr,
        "perfect_recall_rate": perfect_rate,
        "elapsed_seconds": elapsed,
    }

    print(f"\n  ✅ {label} Complete:")
    print(f"     Recall@5:     {avg_recall:.4f}")
    print(f"     MRR:          {avg_mrr:.4f}")
    print(f"     Perfect R@5:  {perfect_rate:.4f} ({correct}/{total})")
    print(f"     Errors:       {errors}")
    print(f"     Time:         {elapsed:.1f}s")

    return summary, results


def main():
    parser = argparse.ArgumentParser(description="Arabic A/B Evaluation on BIRD Dev Set")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit number of questions (default: all)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from checkpoint")
    parser.add_argument("--output", type=str, default="arabic_eval_results.json",
                        help="Output file for results")
    args = parser.parse_args()

    print("=" * 60)
    print("  CCER-SQL Arabic A/B Evaluation")
    print("=" * 60)

    # Load data
    config = PipelineConfig()
    with open(config.dev_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    with open(config.schema_json_path, "r", encoding="utf-8") as f:
        schemas = json.load(f)

    # Filter out missing schemas
    schema_map = {s["db_id"]: s for s in schemas}
    data = [q for q in data if q["db_id"] in schema_map]

    total_q = args.limit or len(data)
    print(f"  Questions: {total_q}")
    print(f"  Output:    {args.output}")
    print("=" * 60)

    # --- Run WITH Arabic ---
    config_on = PipelineConfig()
    config_on.arabic = ArabicConfig(enabled=True)
    summary_on, results_on = run_evaluation(
        config_on, data, schemas, "Arabic-Enhanced", limit=args.limit
    )

    # --- Run WITHOUT Arabic ---
    config_off = PipelineConfig()
    config_off.arabic = ArabicConfig(enabled=False)
    summary_off, results_off = run_evaluation(
        config_off, data, schemas, "English-Only", limit=args.limit
    )

    # --- Comparison ---
    delta_recall = summary_on["avg_recall_at_5"] - summary_off["avg_recall_at_5"]
    delta_mrr = summary_on["avg_mrr"] - summary_off["avg_mrr"]
    delta_perfect = summary_on["perfect_recall_rate"] - summary_off["perfect_recall_rate"]

    print(f"\n{'='*60}")
    print("  📊 COMPARISON: Arabic Enhancement Impact")
    print(f"{'='*60}")
    print(f"  {'Metric':<20} {'English-Only':>14} {'Arabic':>14} {'Delta':>10}")
    print(f"  {'-'*58}")
    print(f"  {'Recall@5':<20} {summary_off['avg_recall_at_5']:>14.4f} {summary_on['avg_recall_at_5']:>14.4f} {delta_recall:>+10.4f}")
    print(f"  {'MRR':<20} {summary_off['avg_mrr']:>14.4f} {summary_on['avg_mrr']:>14.4f} {delta_mrr:>+10.4f}")
    print(f"  {'Perfect R@5':<20} {summary_off['perfect_recall_rate']:>14.4f} {summary_on['perfect_recall_rate']:>14.4f} {delta_perfect:>+10.4f}")
    print(f"{'='*60}")

    # Per-DB breakdown
    if results_on and results_off:
        db_deltas = {}
        for r_on, r_off in zip(results_on, results_off):
            db = r_on.get("db_id", "?")
            if db not in db_deltas:
                db_deltas[db] = {"delta_sum": 0, "count": 0}
            db_deltas[db]["delta_sum"] += r_on.get("recall_at_5", 0) - r_off.get("recall_at_5", 0)
            db_deltas[db]["count"] += 1

        improved = sum(1 for d in db_deltas.values() if d["delta_sum"] > 0)
        degraded = sum(1 for d in db_deltas.values() if d["delta_sum"] < 0)
        neutral = sum(1 for d in db_deltas.values() if d["delta_sum"] == 0)
        print(f"\n  Per-DB: {improved} improved, {degraded} degraded, {neutral} neutral")

    # Save results
    output = {
        "timestamp": datetime.now().isoformat(),
        "total_questions": total_q,
        "english_only": summary_off,
        "arabic_enhanced": summary_on,
        "delta": {
            "recall_at_5": delta_recall,
            "mrr": delta_mrr,
            "perfect_recall_rate": delta_perfect,
        },
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n  💾 Results saved to {args.output}")


if __name__ == "__main__":
    main()
