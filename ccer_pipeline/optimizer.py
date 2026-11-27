# ===========================================
# CCER Pipeline - Hyperparameter Optimizer
# ===========================================

import json
import random
import logging
from datetime import datetime
from typing import Dict, List, Any, Tuple, Optional
from dataclasses import dataclass, field
import numpy as np
from collections import defaultdict

try:
    import optuna
    from optuna.samplers import TPESampler
    from optuna.visualization import (
        plot_optimization_history,
        plot_param_importances,
        plot_parallel_coordinate,
        plot_slice,
        plot_contour,
    )
    # Configure Optuna logging
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False
    print("⚠️ Optuna not installed. Run: pip install optuna")

from .config import PipelineConfig, RetrievalConfig, ArabicConfig


@dataclass
class OptimizationConfig:
    """
    Configuration for hyperparameter optimization.
    
    Publication-quality defaults (Jan 2026):
    - 100 trials for proper TPE convergence
    - 500 questions for statistically significant results
    - Stratified sampling by DB + difficulty
    """
    n_trials: int = 100  # 100+ for publication
    sample_size: int = 500  # 500+ for low variance
    seed: int = 2026  # Reproducibility seed
    
    # === OBJECTIVE FUNCTION ===
    # Options: "fbeta", "recall_at_k", "mrr", "combined"
    # Default: "recall_at_k" (Pure Recall@5)
    # Justification: Retrieving the correct table is a binary prerequisite for success.
    # We avoid arbitrary weights (like 0.7/0.3) by focusing on the primary failure mode.
    objective_type: str = "recall_at_k"
    
    # Recall@K params
    recall_at_k: int = 5  # Standard: can we find the table in top 5?
    
    # Compare mode: run both LLM and no-LLM for comparison
    compare_mode: bool = False
    
    # === RETRIEVAL PARAMETER RANGES ===
    top_k_range: Tuple[int, int] = (4, 12)  # Tables for initial retrieval
    overshoot_k_multiplier_range: Tuple[float, float] = (1.5, 3.0)
    alpha_range: Tuple[float, float] = (0.3, 0.8)  # Dual-view balance
    max_hops_range: Tuple[int, int] = (1, 4)  # FK expansion
    concept_col_weight_range: Tuple[float, float] = (0.4, 0.8)  # Col vs tag
    scoring_coverage_weight_range: Tuple[float, float] = (0.5, 0.9)  # CCER vs base
    
    # Power-similarity parameters (KEY for noise suppression)
    power_exponent_range: Tuple[float, float] = (1.5, 4.0)  # Higher = more aggressive filtering
    sim_threshold_range: Tuple[float, float] = (0.25, 0.55)  # Min similarity cutoff
    
    # Arabic enhancement parameters
    arabic_weight_range: Tuple[float, float] = (0.1, 0.7)  # Blending weight for Arabic signals
    optimize_arabic: bool = False  # Enable Arabic weight optimization


def create_stratified_sample(
    data: List[Dict[str, Any]],
    sample_size: int = 200,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Create a stratified sample balanced by db_id and difficulty.
    
    Strategy:
    1. Group questions by (db_id, difficulty)
    2. Sample proportionally from each group
    3. Ensure all DBs and difficulties are represented
    """
    random.seed(seed)
    np.random.seed(seed)
    
    # Group by (db_id, difficulty)
    groups: Dict[Tuple[str, str], List[Dict]] = defaultdict(list)
    for q in data:
        db_id = q["db_id"]
        difficulty = q.get("difficulty", "simple")
        groups[(db_id, difficulty)].append(q)
    
    # Calculate proportional sample sizes
    total = len(data)
    sample: List[Dict] = []
    
    # First pass: proportional sampling
    for key, questions in groups.items():
        group_size = len(questions)
        group_sample_size = max(1, int(sample_size * group_size / total))
        sampled = random.sample(questions, min(group_sample_size, len(questions)))
        sample.extend(sampled)
    
    # Adjust if we have too few or too many
    if len(sample) < sample_size:
        # Add more from undersampled groups
        remaining = sample_size - len(sample)
        all_remaining = [q for q in data if q not in sample]
        extra = random.sample(all_remaining, min(remaining, len(all_remaining)))
        sample.extend(extra)
    elif len(sample) > sample_size:
        sample = random.sample(sample, sample_size)
    
    # Shuffle
    random.shuffle(sample)
    
    # Log distribution
    db_counts = defaultdict(int)
    diff_counts = defaultdict(int)
    for q in sample:
        db_counts[q["db_id"]] += 1
        diff_counts[q.get("difficulty", "simple")] += 1
    
    print(f"[*] Stratified sample: {len(sample)} questions")
    print(f"    DBs: {dict(db_counts)}")
    print(f"    Difficulties: {dict(diff_counts)}")
    
    return sample


def compute_f1(precision: float, recall: float) -> float:
    """Compute F1 score from precision and recall."""
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)


def compute_fbeta(precision: float, recall: float, beta: float = 1.0) -> float:
    """
    Compute Fβ score from precision and recall.
    
    β > 1: weights recall more than precision
    β = 2: F2 score (recall 2x more important)
    β = 1: F1 score (equal weight)
    β < 1: weights precision more than recall
    """
    if precision + recall == 0:
        return 0.0
    beta_sq = beta * beta
    return (1 + beta_sq) * (precision * recall) / (beta_sq * precision + recall)


def compute_recall_at_k(retrieved: List[str], gold: List[str], k: int = 5) -> float:
    """
    Compute Recall@K: fraction of gold items found in top-K retrieved.
    
    For schema retrieval:
    - retrieved = tables returned by CCER (ordered by score)
    - gold = tables actually needed for the query
    - k = how many top results to consider
    
    Returns 1.0 if ALL gold tables are in top-K, else fraction found.
    """
    if not gold:
        return 1.0  # No gold = trivially correct
    top_k = set(retrieved[:k])
    gold_set = set(gold)
    found = len(top_k & gold_set)
    return found / len(gold_set)


def compute_mrr(retrieved: List[str], gold: List[str]) -> float:
    """
    Compute Mean Reciprocal Rank for the first gold table.
    
    MRR = 1 / rank of first relevant item
    
    For multi-table queries, we average MRR across all gold tables.
    """
    if not gold or not retrieved:
        return 0.0
    
    reciprocal_ranks = []
    for g in gold:
        if g in retrieved:
            rank = retrieved.index(g) + 1  # 1-indexed
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)
    
    return sum(reciprocal_ranks) / len(gold) if reciprocal_ranks else 0.0




class HyperparameterOptimizer:
    """
    Optuna-based hyperparameter optimizer for CCER pipeline.
    
    Optimizes: combined F1 = w_table * Table_F1 + w_col * Column_F1
    """
    
    def __init__(
        self,
        base_config: PipelineConfig,
        opt_config: OptimizationConfig = None,
    ):
        if not HAS_OPTUNA:
            raise ImportError("Optuna required. Install: pip install optuna")
        
        self.base_config = base_config
        self.opt_config = opt_config or OptimizationConfig()
        self.sample_data: Optional[List[Dict]] = None
        self.schemas: Optional[Dict[str, Any]] = None
        self._best_params: Optional[Dict[str, Any]] = None
        self._best_value: float = 0.0
    
    def _load_data(self) -> None:
        """Load and prepare stratified sample."""
        with open(self.base_config.dev_json_path, "r", encoding="utf-8") as f:
            all_data = json.load(f)
        with open(self.base_config.schema_json_path, "r", encoding="utf-8") as f:
            schemas = json.load(f)
        
        self.schemas = {s["db_id"]: s for s in schemas}
        self.sample_data = create_stratified_sample(
            all_data,
            sample_size=self.opt_config.sample_size,
            seed=self.opt_config.seed,
        )
    
    def _create_config_from_trial(self, trial: "optuna.Trial") -> PipelineConfig:
        """Create pipeline config with trial parameters."""
        opt = self.opt_config
        
        # Sample hyperparameters (table retrieval focused)
        top_k = trial.suggest_int("top_k", *opt.top_k_range)
        overshoot_mult = trial.suggest_float("overshoot_mult", *opt.overshoot_k_multiplier_range)
        alpha = trial.suggest_float("alpha", *opt.alpha_range)
        max_hops = trial.suggest_int("max_hops", *opt.max_hops_range)
        concept_col_weight = trial.suggest_float("concept_col_weight", *opt.concept_col_weight_range)
        scoring_cov_weight = trial.suggest_float("scoring_coverage_weight", *opt.scoring_coverage_weight_range)
        
        # Power-similarity parameters
        power_exponent = trial.suggest_float("power_exponent", *opt.power_exponent_range)
        sim_threshold = trial.suggest_float("sim_threshold", *opt.sim_threshold_range)
        
        # Arabic weight (optional)
        arabic_weight = None
        if opt.optimize_arabic:
            arabic_weight = trial.suggest_float("arabic_weight", *opt.arabic_weight_range)
        
        # Create config
        config = PipelineConfig(
            groq_api_key=self.base_config.groq_api_key,
            dev_json_path=self.base_config.dev_json_path,
            schema_json_path=self.base_config.schema_json_path,
            db_root_dir=self.base_config.db_root_dir,
            output_path=self.base_config.output_path,
            use_llm_selection=True,
            show_debug=False,
            limit=None,
        )
        
        # Override retrieval config
        config.retrieval = RetrievalConfig(
            top_k=top_k,
            overshoot_k=int(top_k * overshoot_mult),
            alpha=alpha,
            max_hops=max_hops,
            concept_col_weight=concept_col_weight,
            concept_tag_weight=1.0 - concept_col_weight,
            scoring_coverage_weight=scoring_cov_weight,
            power_exponent=power_exponent,
            sim_threshold=sim_threshold,
        )
        
        # Override Arabic config if optimizing
        if arabic_weight is not None:
            config.arabic = ArabicConfig(
                enabled=True,
                arabic_weight=arabic_weight,
            )
        
        return config
    
    def _objective(self, trial: "optuna.Trial") -> float:
        """
        Optuna objective function - supports multiple objective types.
        
        Objective Types:
        - "fbeta": Fβ(table) - λ * FPR (legacy, recall-weighted F-score)
        - "recall_at_k": Pure Recall@K (best for retrieval)
        - "mrr": Mean Reciprocal Rank (rewards correct ranking)
        - "combined": α * Recall@K + (1-α) * MRR (RECOMMENDED for publication)
        
        TPE models P(x|y) where y is the objective value.
        Combined objective captures both "did we find it?" (Recall) and "was it ranked high?" (MRR).
        """
        from .evaluator import RetrievalMetrics, ColumnMetrics, Evaluator
        
        config = self._create_config_from_trial(trial)
        opt = self.opt_config
        
        # Run pipeline and get per-question results
        table_metrics, column_metrics, per_question_results = self._run_pipeline_on_sample_detailed(config, use_llm=False)
        
        # Compute objective based on type
        if opt.objective_type == "fbeta":
            # Legacy: F-beta with FPR penalty
            table_fbeta = compute_fbeta(
                table_metrics.macro_precision, 
                table_metrics.macro_recall,
                beta=opt.table_beta,
            )
            objective = table_fbeta - opt.fpr_penalty * table_metrics.false_positive_rate
            obj_name = f"Fβ={table_fbeta:.3f}"
            
        elif opt.objective_type == "recall_at_k":
            # Pure Recall@K
            recall_scores = [
                compute_recall_at_k(r["retrieved"], r["gold"], k=opt.recall_at_k)
                for r in per_question_results
            ]
            objective = sum(recall_scores) / len(recall_scores) if recall_scores else 0
            obj_name = f"R@{opt.recall_at_k}={objective:.3f}"
            
        elif opt.objective_type == "mrr":
            # Pure MRR
            mrr_scores = [
                compute_mrr(r["retrieved"], r["gold"])
                for r in per_question_results
            ]
            objective = sum(mrr_scores) / len(mrr_scores) if mrr_scores else 0
            obj_name = f"MRR={objective:.3f}"
            
        elif opt.objective_type == "combined":
            # RECOMMENDED: α * Recall@K + (1-α) * MRR
            recall_scores = [
                compute_recall_at_k(r["retrieved"], r["gold"], k=opt.recall_at_k)
                for r in per_question_results
            ]
            mrr_scores = [
                compute_mrr(r["retrieved"], r["gold"])
                for r in per_question_results
            ]
            avg_recall = sum(recall_scores) / len(recall_scores) if recall_scores else 0
            avg_mrr = sum(mrr_scores) / len(mrr_scores) if mrr_scores else 0
            objective = opt.recall_weight * avg_recall + opt.mrr_weight * avg_mrr
            obj_name = f"R@{opt.recall_at_k}={avg_recall:.3f}, MRR={avg_mrr:.3f}"
            
            # Store component metrics
            trial.set_user_attr("recall_at_k", avg_recall)
            trial.set_user_attr("mrr", avg_mrr)
        else:
            raise ValueError(f"Unknown objective_type: {opt.objective_type}")
        
        # Log progress
        print(f"  Trial {trial.number}: "
              f"Tbl[R={table_metrics.macro_recall:.3f} P={table_metrics.macro_precision:.3f}] "
              f"{obj_name} -> {objective:.4f}")
        
        # Store all metrics for analysis
        trial.set_user_attr("table_recall", table_metrics.macro_recall)
        trial.set_user_attr("table_precision", table_metrics.macro_precision)
        trial.set_user_attr("table_f1", compute_f1(table_metrics.macro_precision, table_metrics.macro_recall))
        trial.set_user_attr("table_fpr", table_metrics.false_positive_rate)
        trial.set_user_attr("avg_tables_per_q", table_metrics.avg_retrieved_per_question)
        trial.set_user_attr("column_recall", column_metrics.macro_recall)
        trial.set_user_attr("column_precision", column_metrics.macro_precision)
        
        return objective

    
    def _run_pipeline_on_sample(
        self, 
        config: PipelineConfig,
        use_llm: bool = True,
    ) -> Tuple[Any, Any]:
        """Run pipeline on sample data and return metrics."""
        # Import pipeline components
        from .cache import LLMCache
        from .llm_client import LLMClient
        from .embeddings import EmbeddingModels
        from .schema_indexer import SchemaIndexer
        from .retriever import TableRetriever
        from .graph_expander import FKGraphExpander
        from .concept_extractor import ConceptExtractor
        from .schema_selector import SchemaSelector
        from .context_builder import ContextBuilder
        from .evaluator import Evaluator, RetrievalMetrics, ColumnMetrics
        
        # Initialize components (reuse cache)
        cache = LLMCache(
            cache_dir=config.cache.cache_dir,
            enabled=config.cache.enabled,
        )
        llm = LLMClient(
            api_key=config.groq_api_key,
            model=config.models.llm_model,
            cache=cache,
        )
        embeddings = EmbeddingModels(
            schema_model=config.models.schema_embed_model,
            query_model=config.models.query_embed_model,
            reranker_model=config.models.reranker_model,
        )
        indexer = SchemaIndexer(embeddings, llm)
        retriever = TableRetriever(embeddings, llm, alpha=config.retrieval.alpha)
        expander = FKGraphExpander(max_hops=config.retrieval.max_hops)
        concept_extractor = ConceptExtractor(
            embeddings, llm,
            col_weight=config.retrieval.concept_col_weight,
            tag_weight=config.retrieval.concept_tag_weight,
        )
        schema_selector = SchemaSelector(llm)  # Simplified: selects tables, includes all columns
        context_builder = ContextBuilder(
            db_root_dir=config.db_root_dir,
            llm_client=llm
        )
        evaluator = Evaluator()
        
        # Metrics
        table_metrics = RetrievalMetrics()
        column_metrics = ColumnMetrics()
        
        # Schema cache
        schema_cache = {}
        success_count = 0
        error_count = 0
        
        for q in self.sample_data:
            db_id = q["db_id"]
            question = q["question_en"]
            sql = q.get("SQL", "")
            schema = self.schemas.get(db_id)
            
            if schema is None:
                continue
            
            try:
                # Get or build schema index
                if db_id not in schema_cache:
                    schema_cache[db_id] = indexer.build_index(schema)
                index = schema_cache[db_id]
                
                # 1. Retrieval
                initial_tables = retriever.retrieve(
                    question=question,
                    index=index,
                    top_k=config.retrieval.top_k,
                    overshoot_k=config.retrieval.overshoot_k,
                )
                
                # 2. SKIP cross-encoder for tables (CCER performs better)
                # Cross-encoder is still available for column pruning if needed
                
                # 3. FK expansion
                base_tables = expander.expand(initial_tables, index.fk_graph)
                
                # 4. Concepts
                concepts = concept_extractor.extract(question)
                
                # 5. Coverage with optimized CCER (power-similarity)
                coverage, table_list = concept_extractor.compute_coverage(
                    concepts=concepts,
                    index=index,
                    restrict_tables=base_tables,
                    power_exponent=config.retrieval.power_exponent,
                    sim_threshold=config.retrieval.sim_threshold,
                )
                
                # 6. Scoring (CCER only, no cross-encoder)
                table_importance = concept_extractor.score_tables(
                    coverage=coverage,
                    table_list=table_list,
                    base_similarity_scores=None,  # Pure CCER scoring
                    coverage_weight=config.retrieval.scoring_coverage_weight,
                )
                
                # 7. LLM selection (conditional)
                if use_llm:
                    schema_selection = schema_selector.select(
                        question=question,
                        schema_df=index.schema_df,
                        candidate_tables=base_tables,
                        table_importance=table_importance,
                    )
                    if schema_selection:
                        retrieved_tables = sorted(schema_selection.keys())
                    else:
                        retrieved_tables = sorted(base_tables)
                        schema_selection = None
                else:
                    # No LLM: use all base tables with all columns
                    retrieved_tables = sorted(base_tables)
                    schema_selection = {t: index.schema_df[index.schema_df["table_name"] == t]["column_name"].tolist() for t in base_tables}
                
                # Compute metrics
                gold_tables = evaluator.extract_gold_tables(sql, schema["table_names_original"])
                evaluator.update_table_metrics(table_metrics, gold_tables, retrieved_tables)
                
                gold_columns = evaluator.extract_gold_columns(
                    sql, schema["table_names_original"], schema["column_names_original"]
                )
                retrieved_columns = evaluator.get_retrieved_columns(
                    schema_selection, retrieved_tables, index.schema_df
                )
                evaluator.update_column_metrics(column_metrics, gold_columns, retrieved_columns)
                success_count += 1
                
            except Exception as e:
                error_count += 1
                if error_count <= 3:  # Show first 3 errors
                    print(f"    ⚠️ Error in sample: {e}")
                continue
        
        if error_count > 0:
            print(f"    📊 Processed: {success_count} success, {error_count} errors")
        
        return table_metrics, column_metrics
    
    def _run_pipeline_on_sample_detailed(
        self, 
        config: PipelineConfig,
        use_llm: bool = True,
    ) -> Tuple[Any, Any, List[Dict]]:
        """
        Run pipeline on sample data and return metrics + per-question results.
        
        Returns:
            table_metrics: Aggregate table metrics
            column_metrics: Aggregate column metrics  
            per_question_results: List of dicts with {retrieved: [...], gold: [...]} for each question
        """
        # Import pipeline components
        from tqdm import tqdm
        from .cache import LLMCache
        from .llm_client import LLMClient
        from .embeddings import EmbeddingModels
        from .schema_indexer import SchemaIndexer
        from .retriever import TableRetriever
        from .graph_expander import FKGraphExpander
        from .concept_extractor import ConceptExtractor
        from .schema_selector import SchemaSelector
        from .context_builder import ContextBuilder
        from .evaluator import Evaluator, RetrievalMetrics, ColumnMetrics
        
        # Initialize components (reuse cache)
        cache = LLMCache(
            cache_dir=config.cache.cache_dir,
            enabled=config.cache.enabled,
        )
        llm = LLMClient(
            api_key=config.groq_api_key,
            model=config.models.llm_model,
            cache=cache,
        )
        embeddings = EmbeddingModels(
            schema_model=config.models.schema_embed_model,
            query_model=config.models.query_embed_model,
            reranker_model=config.models.reranker_model,
        )
        indexer = SchemaIndexer(embeddings, llm)
        retriever = TableRetriever(embeddings, llm, alpha=config.retrieval.alpha)
        expander = FKGraphExpander(max_hops=config.retrieval.max_hops)
        concept_extractor = ConceptExtractor(
            embeddings, llm,
            col_weight=config.retrieval.concept_col_weight,
            tag_weight=config.retrieval.concept_tag_weight,
        )
        schema_selector = SchemaSelector(llm)
        context_builder = ContextBuilder(
            db_root_dir=config.db_root_dir,
            llm_client=llm
        )
        evaluator = Evaluator()
        
        # Metrics
        table_metrics = RetrievalMetrics()
        column_metrics = ColumnMetrics()
        per_question_results = []  # For Recall@K and MRR
        
        # Schema cache
        schema_cache = {}
        success_count = 0
        error_count = 0
        
        for q in tqdm(self.sample_data, desc="    Processing", leave=False):
            db_id = q["db_id"]
            question = q["question_en"]
            sql = q.get("SQL", "")
            schema = self.schemas.get(db_id)
            
            if schema is None:
                continue
            
            try:
                # Get or build schema index
                if db_id not in schema_cache:
                    schema_cache[db_id] = indexer.build_index(schema)
                index = schema_cache[db_id]
                
                # 1. Retrieval
                initial_tables = retriever.retrieve(
                    question=question,
                    index=index,
                    top_k=config.retrieval.top_k,
                    overshoot_k=config.retrieval.overshoot_k,
                )
                
                # 2. FK expansion
                base_tables = expander.expand(initial_tables, index.fk_graph)
                
                # 3. Concepts
                concepts = concept_extractor.extract(question)
                
                # 4. Coverage with power-similarity
                coverage, table_list = concept_extractor.compute_coverage(
                    concepts=concepts,
                    index=index,
                    restrict_tables=base_tables,
                    power_exponent=config.retrieval.power_exponent,
                    sim_threshold=config.retrieval.sim_threshold,
                )
                
                # 5. Scoring
                table_importance = concept_extractor.score_tables(
                    coverage=coverage,
                    table_list=table_list,
                    base_similarity_scores=None,
                    coverage_weight=config.retrieval.scoring_coverage_weight,
                )
                
                # 6. Get ranked list (for MRR computation)
                ranked_tables = sorted(
                    table_importance.items(), 
                    key=lambda x: x[1], 
                    reverse=True
                )
                ranked_table_names = [t[0] for t in ranked_tables]
                
                # 7. LLM selection
                if use_llm:
                    schema_selection = schema_selector.select(
                        question=question,
                        schema_df=index.schema_df,
                        candidate_tables=base_tables,
                        table_importance=table_importance,
                    )
                    if schema_selection:
                        retrieved_tables = sorted(schema_selection.keys())
                    else:
                        retrieved_tables = sorted(base_tables)
                        schema_selection = None
                else:
                    retrieved_tables = sorted(base_tables)
                    schema_selection = {t: index.schema_df[index.schema_df["table_name"] == t]["column_name"].tolist() for t in base_tables}
                
                # Compute gold tables
                gold_tables = evaluator.extract_gold_tables(sql, schema["table_names_original"])
                
                # Store per-question results (use ranked list for proper MRR)
                per_question_results.append({
                    "retrieved": ranked_table_names,  # Ranked by score for MRR
                    "gold": list(gold_tables),
                })
                
                # Update aggregate metrics
                evaluator.update_table_metrics(table_metrics, gold_tables, retrieved_tables)
                
                gold_columns = evaluator.extract_gold_columns(
                    sql, schema["table_names_original"], schema["column_names_original"]
                )
                retrieved_columns = evaluator.get_retrieved_columns(
                    schema_selection, retrieved_tables, index.schema_df
                )
                evaluator.update_column_metrics(column_metrics, gold_columns, retrieved_columns)
                success_count += 1
                
            except Exception as e:
                error_count += 1
                if error_count <= 3:
                    print(f"    ⚠️ Error in sample: {e}")
                continue
        
        if error_count > 0:
            print(f"    📊 Processed: {success_count} success, {error_count} errors")
        
        return table_metrics, column_metrics, per_question_results

    
    def optimize(self, output_dir: str = "optimization_results") -> Dict[str, Any]:
        """
        Run optimization and return best parameters.
        
        Saves:
        - best_params.json: Best hyperparameters
        - optimization_history.html: Objective value over trials
        - param_importances.html: Which params matter most
        - parallel_coordinate.html: Param relationships
        - trial_log.json: Detailed log of all trials
        """
        import os
        from datetime import datetime
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        print("🔧 Starting hyperparameter optimization...")
        print(f"   Trials: {self.opt_config.n_trials}")
        print(f"   Sample size: {self.opt_config.sample_size}")
        print(f"   Output: {output_dir}/")
        
        # Load data
        self._load_data()
        
        # Trial history for logging
        self._trial_history: List[Dict] = []
        
        # Create study
        sampler = TPESampler(seed=self.opt_config.seed)
        self._study = optuna.create_study(
            direction="maximize",
            sampler=sampler,
            study_name=f"ccer_optimization_{timestamp}",
        )
        
        # Custom callback for logging
        def logging_callback(study: optuna.Study, trial: optuna.trial.FrozenTrial):
            # Store trial info with detailed metrics
            trial_info = {
                "number": trial.number,
                "value": trial.value,
                "params": trial.params,
                "datetime_start": str(trial.datetime_start),
                "datetime_complete": str(trial.datetime_complete),
                "duration_seconds": (
                    (trial.datetime_complete - trial.datetime_start).total_seconds()
                    if trial.datetime_complete else None
                ),
                # Detailed metrics from user_attrs
                "metrics": {
                    "table_recall": trial.user_attrs.get("table_recall"),
                    "table_precision": trial.user_attrs.get("table_precision"),
                    "table_f1": trial.user_attrs.get("table_f1"),
                    "table_fpr": trial.user_attrs.get("table_fpr"),
                    "column_recall": trial.user_attrs.get("column_recall"),
                    "column_precision": trial.user_attrs.get("column_precision"),
                    "column_fpr": trial.user_attrs.get("column_fpr"),
                    "avg_tables_per_q": trial.user_attrs.get("avg_tables_per_q"),
                    "avg_cols_per_q": trial.user_attrs.get("avg_cols_per_q"),
                },
            }
            self._trial_history.append(trial_info)
            
            # Print best so far
            best_so_far = study.best_value
            is_best = trial.value == best_so_far
            marker = " *" if is_best else ""
            print(f"       Best so far: {best_so_far:.4f}{marker}")
        
        # Optimize with callback
        self._study.optimize(
            self._objective,
            n_trials=self.opt_config.n_trials,
            callbacks=[logging_callback],
            show_progress_bar=False,  # We use custom logging
        )
        
        # Get best params
        self._best_params = self._study.best_params
        self._best_value = self._study.best_value
        
        # Save trial log
        trial_log_path = os.path.join(output_dir, "trial_log.json")
        with open(trial_log_path, "w", encoding="utf-8") as f:
            json.dump({
                "timestamp": timestamp,
                "config": {
                    "n_trials": self.opt_config.n_trials,
                    "sample_size": self.opt_config.sample_size,
                    "seed": self.opt_config.seed,
                    "objective_type": self.opt_config.objective_type,
                },
                "best_value": self._best_value,
                "best_params": self._best_params,
                "trials": self._trial_history,
            }, f, indent=2)
        
        # Generate visualizations
        print("\n📊 Generating visualizations...")
        self._save_visualizations(output_dir)
        
        # Print summary
        print(f"\n{'='*60}")
        print("[OK] OPTIMIZATION COMPLETE")
        print(f"{'='*60}")
        print(f"   Best score (Fbeta - FPR penalty): {self._best_value:.4f}")
        print(f"\n[*] Best Parameters:")
        for k, v in self._best_params.items():
            if isinstance(v, float):
                print(f"    {k}: {v:.4f}")
            else:
                print(f"    {k}: {v}")
        print(f"\n📁 Results saved to: {output_dir}/")
        print(f"   - best_params.json")
        print(f"   - trial_log.json")
        print(f"   - optimization_history.html")
        print(f"   - param_importances.html")
        print(f"   - parallel_coordinate.html")
        
        # Save best params separately
        best_params_path = os.path.join(output_dir, "best_params.json")
        with open(best_params_path, "w", encoding="utf-8") as f:
            json.dump({
                "best_value": self._best_value,
                "best_params": self._best_params,
            }, f, indent=2)
        
        return self._best_params
    
    def _save_visualizations(self, output_dir: str) -> None:
        """Generate and save Optuna visualizations as PNG images."""
        import os
        
        # Set image size
        width = 1200
        height = 800
        
        try:
            # 1. Optimization History
            fig = plot_optimization_history(self._study)
            fig.write_image(os.path.join(output_dir, "optimization_history.png"), width=width, height=height)
            print("   [OK] optimization_history.png")
        except Exception as e:
            print(f"   [X] optimization_history: {e}")
        
        try:
            # 2. Parameter Importances
            fig = plot_param_importances(self._study)
            fig.write_image(os.path.join(output_dir, "param_importances.png"), width=width, height=height)
            print("   [OK] param_importances.png")
        except Exception as e:
            print(f"   [X] param_importances: {e}")
        
        try:
            # 3. Parallel Coordinate
            fig = plot_parallel_coordinate(self._study)
            fig.write_image(os.path.join(output_dir, "parallel_coordinate.png"), width=width, height=height)
            print("   [OK] parallel_coordinate.png")
        except Exception as e:
            print(f"   [X] parallel_coordinate: {e}")
        
        try:
            # 4. Slice Plot (individual param effects)
            fig = plot_slice(self._study)
            fig.write_image(os.path.join(output_dir, "param_slice.png"), width=width, height=height)
            print("   [OK] param_slice.png")
        except Exception as e:
            print(f"   [X] param_slice: {e}")
        
        try:
            # 5. Contour Plot (param interactions)
            fig = plot_contour(self._study)
            fig.write_image(os.path.join(output_dir, "param_contour.png"), width=1400, height=1000)
            print("   [OK] param_contour.png")
        except Exception as e:
            print(f"   [X] param_contour: {e}")
    
    def get_best_config(self) -> PipelineConfig:
        """Get PipelineConfig with best parameters."""
        if self._best_params is None:
            raise ValueError("Run optimize() first")
        
        config = PipelineConfig(
            groq_api_key=self.base_config.groq_api_key,
            dev_json_path=self.base_config.dev_json_path,
            schema_json_path=self.base_config.schema_json_path,
            db_root_dir=self.base_config.db_root_dir,
        )
        
        top_k = self._best_params["top_k"]
        overshoot_mult = self._best_params["overshoot_mult"]
        
        config.retrieval = RetrievalConfig(
            top_k=top_k,
            overshoot_k=int(top_k * overshoot_mult),
            alpha=self._best_params["alpha"],
            max_hops=self._best_params["max_hops"],
            concept_col_weight=self._best_params["concept_col_weight"],
            concept_tag_weight=1.0 - self._best_params["concept_col_weight"],
            scoring_coverage_weight=self._best_params.get("scoring_coverage_weight", 0.71),
            power_exponent=self._best_params.get("power_exponent", 3.0),
            sim_threshold=self._best_params.get("sim_threshold", 0.4),
        )
        
        return config


def main():
    """Run optimization from command line."""
    import argparse
    
    parser = argparse.ArgumentParser(description="CCER Hyperparameter Optimizer")
    parser.add_argument("--trials", type=int, default=50, help="Number of trials")
    parser.add_argument("--sample_size", type=int, default=200, help="Sample size")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output", type=str, default="optimization_results", help="Output directory")
    args = parser.parse_args()
    
    base_config = PipelineConfig()
    opt_config = OptimizationConfig(
        n_trials=args.trials,
        sample_size=args.sample_size,
        seed=args.seed,
    )
    
    optimizer = HyperparameterOptimizer(base_config, opt_config)
    best_params = optimizer.optimize(output_dir=args.output)
    
    # Save best params
    with open(os.path.join(args.output, "best_params.json"), "w") as f:
        json.dump(best_params, f, indent=2)
    print(f"\n💾 Saved best params to {args.output}/best_params.json")


if __name__ == "__main__":
    main()
