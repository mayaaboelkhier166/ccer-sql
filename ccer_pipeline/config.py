# ===========================================
# CCER Pipeline - Configuration
# ===========================================

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class ModelConfig:
    """Embedding and reranking model configuration."""
    schema_embed_model: str = "intfloat/multilingual-e5-base"
    query_embed_model: str = "intfloat/multilingual-e5-base"
    # reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_model: str = "jinaai/jina-reranker-v3"
    llm_model: str = "moonshotai/kimi-k2-instruct-0905"


@dataclass
class RetrievalConfig:
    """Retrieval hyperparameters (optimized via Optuna + manual CCER tuning)."""
    top_k: int = 5
    overshoot_k: int = 15  # ~2.9x multiplier (Optuna)
    alpha: float = 0.60  # structural bias
    max_hops: int = 2
    
    # === OPTIMIZED CCER PARAMETERS (2026-01-25) ===
    # Power-similarity: sim^N favors strong matches over many weak ones
    power_exponent: float = 3.9
    sim_threshold: float = 0.36
    
    # Cross-encoder enabled for table ranking (Arabic reranking shows +22% improvement)
    use_cross_encoder_tables: bool = True
    
    # CCER weights (from optimization)
    concept_col_weight: float = 0.80
    concept_tag_weight: float = 0.20
    
    # Scoring weight (CCER vs base retrieval)
    scoring_coverage_weight: float = 0.85


@dataclass
class CacheConfig:
    """Caching configuration."""
    enabled: bool = True
    cache_dir: str = ".ccer_cache"
    table_tags_file: str = "table_tags.json"
    question_tags_file: str = "question_tags.json"
    concepts_file: str = "concepts.json"


@dataclass
class ProfilingConfig:
    """
    Database profiling configuration (AT&T-inspired enhancements).
    
    IMPORTANT: These features are designed to work within FREE LLM constraints:
    - Groq free tier: 30 req/min, ~6K tokens/request
    - Kimi-K2: 32K context window
    
    All profiling is CACHED to avoid repeated LLM calls.
    """
    
    # Master switch - set to False to disable all profiling
    enabled: bool = True
    
    # --- HYPERPARAMETERS WITH JUSTIFICATIONS ---
    
    # Top-K values to include in profile text
    # Justification: AT&T paper uses top-10; more values = more tokens but better context
    # Trade-off: 10 values ~= 100 extra tokens per column, acceptable for our window
    top_k_values: int = 10
    
    # Max rows to scan per column for profiling
    # Justification: 10K samples gives statistically reliable estimates (99% confidence)
    # while keeping profiling fast (<1s per column on SSD)
    sample_limit: int = 10000
    
    # Fused metadata: combine BIRD description + profile summary
    # Justification: AT&T showed fused metadata outperforms either alone (+3.6% accuracy)
    # Trade-off: Increases context length by ~50 tokens per column
    use_fused_metadata: bool = True
    
    # Max length of fused description before truncation
    # Justification: Average LLM attention span; longer descriptions dilute focus
    # Based on: 200 chars ≈ 50 tokens, times 20 columns = 1000 tokens (acceptable)
    max_description_length: int = 200
    
    # Whether to profile during indexing (vs offline pre-computation)
    # Justification: ON = slower first query but no setup; OFF = requires pre-run
    # For FREE tier: Keep True and rely on caching
    profile_on_demand: bool = True
    
    # --- LLM QUOTA PROTECTION ---
    
    # Max columns to profile per database (to avoid burning quota)
    # Justification: Average BIRD db has ~50 columns; 100 covers most cases
    # Each profile summary = 1 LLM call ≈ 500 tokens
    max_columns_to_profile: int = 100
    
    # Skip profiling for these column patterns (saves LLM calls)
    # Justification: ID columns are self-explanatory; common patterns
    skip_patterns: tuple = ("*_id", "id", "*_pk", "*_fk", "rowid")


@dataclass
class ArabicConfig:
    """
    Arabic language enhancement configuration.
    
    Controls Arabic-language signals for cross-lingual retrieval.
    Toggle each feature independently for A/B testing.
    """
    # Master switch
    enabled: bool = True
    
    # Individual feature toggles
    enable_arabic_tags: bool = True       # Arabic semantic tags for tables
    enable_arabic_concepts: bool = True   # Arabic concept extraction from questions
    enable_arabic_columns: bool = True    # Arabic column name/description translation
    
    # Path to static translation JSON (bypasses LLM translation if file exists)
    static_translation_path: Optional[str] = "translated_improved.json"
    
    # Blending weight for Arabic signals in dual-view retrieval
    # combined = α * passage + (1-α)*(1-arabic_weight) * eng_tags + (1-α)*arabic_weight * ar_tags
    arabic_weight: float = 0.4


@dataclass
class PipelineConfig:
    """Main pipeline configuration."""
    # API - Set GROQ_API_KEY environment variable
    groq_api_key: str = field(
        default_factory=lambda: os.getenv("GROQ_API_KEY", "")
    )
    
    # Paths - Override via BIRD_DEV_JSON, BIRD_SCHEMA_JSON, BIRD_DB_ROOT env vars
    dev_json_path: str = field(
        default_factory=lambda: os.getenv(
            "BIRD_DEV_JSON",
            str(_PROJECT_ROOT / "dev.json")
        )
    )
    schema_json_path: str = field(
        default_factory=lambda: os.getenv(
            "BIRD_SCHEMA_JSON",
            str(_PROJECT_ROOT / "dev_databases" / "dev_tables_with_fk_desc.json")
        )
    )
    db_root_dir: Optional[str] = field(
        default_factory=lambda: os.getenv(
            "BIRD_DB_ROOT",
            str(_PROJECT_ROOT / "dev_databases")
        )
    )
    output_path: str = "ccer_contexts.jsonl"
    
    # Sub-configs
    models: ModelConfig = field(default_factory=ModelConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    profiling: ProfilingConfig = field(default_factory=ProfilingConfig)
    arabic: ArabicConfig = field(default_factory=ArabicConfig)
    
    # Pipeline options
    use_llm_selection: bool = True  # Toggle LLM final filtering
    show_debug: bool = False
    limit: Optional[int] = None  # Limit questions for testing


