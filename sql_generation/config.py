# ===========================================
# SQL Generation Configuration
# ===========================================
"""
Configuration for the SQL generation pipeline.
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class GroqModelConfig:
    """Configuration for Groq model selection per task.
    
    Updated for Dec 2025 - Using STRONG production LLMs:
    - GPT-OSS-120B: OpenAI's open model (production, reliable)
    - Llama 3.3 70B: Meta's best open model (production, fast)
    """
    
    # Schema Linking model (GPT-OSS for reliable entity extraction)
    schema_linking_model: str = "openai/gpt-oss-120b"
    
    # Value extraction model (for identifying filter values from questions)
    value_extraction_model: str = "moonshotai/kimi-k2-instruct-0905"
    
    # SQL generation models (2-MODEL ENSEMBLE - strong & reliable)
    # Each model generates at 3 temperatures → 6 total candidates
    sql_generation_models: List[str] = field(
        default_factory=lambda: [
            # "moonshotai/kimi-k2-instruct-0905",     # Kimi K2 (strong coding)
            "openai/gpt-oss-120b"                  # GPT-OSS 120B (OpenAI, production)
            # "llama-3.3-70b-versatile",              # Llama 3.3 70B (Meta, production)
        ]
    )
    
    # Legacy single model (for backward compatibility)
    sql_generation_model: str = "openai/gpt-oss-120b"
    
    # Verification/ranking model (GPT-OSS for reliable reasoning)
    verification_model: str = "openai/gpt-oss-120b"
    
    # Refinement model (GPT-OSS for reliable corrections)
    refinement_model: str = "openai/gpt-oss-120b"
    
    # Fallback model (if primary fails)
    fallback_model: str = "openai/gpt-oss-120b"


@dataclass
class SQLGenerationConfig:
    """Configuration for the SQL generation pipeline."""
    
    # Model configuration
    models: GroqModelConfig = field(default_factory=GroqModelConfig)
    
    # Generation settings
    num_candidates: int = 4                 # Number of SQL candidates to generate
    candidate_temperatures: List[float] = field(
        default_factory=lambda: [0.0, 0.3, 0.5, 0.7]
    )
    
    # Retry settings (2 logic → expand → 2 logic → expand = 6 total)
    max_attempts: int = 4                   # Maximum refinement attempts
    
    # Ranking weights
    execution_success_weight: float = 50.0
    non_empty_result_weight: float = 20.0
    reasonable_row_count_weight: float = 10.0
    llm_verification_weight: float = 30.0
    
    # Row count thresholds
    min_reasonable_rows: int = 1
    max_reasonable_rows: int = 100
    
    # CCER integration
    use_ccer_for_schema: bool = True
    ccer_fallback_tables: int = 0           # Start conservative
    schema_expansion_per_retry: int = 1     # Add 1 table per retry
    
    # Prompts directory
    prompts_dir: str = "sql_generation/prompts"
    
    # Debug settings
    verbose: bool = False
    log_prompts: bool = False


# Default configuration instance
DEFAULT_CONFIG = SQLGenerationConfig()
