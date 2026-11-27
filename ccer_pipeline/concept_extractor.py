# ===========================================
# CCER Pipeline - Concept Extractor & Coverage
# ===========================================

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

from .embeddings import EmbeddingModels
from .llm_client import LLMClient
from .schema_indexer import SchemaIndex


class ConceptExtractor:
    """
    CCER: Concept-Coverage with Entity-aware Retrieval.
    
    Extracts query concepts and computes coverage scores
    with power-weighted column similarity.
    """
    
    def __init__(
        self,
        embeddings: EmbeddingModels,
        llm_client: LLMClient,
        col_weight: float = 0.6,
        tag_weight: float = 0.4,
    ):
        self.embeddings = embeddings
        self.llm = llm_client
        self.col_weight = col_weight
        self.tag_weight = tag_weight
    
    def extract(self, question: str) -> List[str]:
        """Extract concepts (information needs) from a question."""
        return self.llm.extract_concepts(question)
    
    def compute_coverage(
        self,
        concepts: List[str],
        index: SchemaIndex,
        restrict_tables: List[str],
        power_exponent: float = 3.0,
        sim_threshold: float = 0.4,
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Compute coverage matrix: how well each table covers each concept.
        
        Uses power-similarity to favor strong matches over many weak ones.
        
        Args:
            concepts: List of extracted concepts
            index: SchemaIndex for the database
            restrict_tables: Tables to compute coverage for
            power_exponent: Exponent for power-similarity (sim^N) - higher values favor strong matches
            sim_threshold: Minimum raw similarity to consider (before power transform)
        
        Returns:
            Tuple of (coverage matrix [tables x concepts], table list)
        """
        if not concepts or len(restrict_tables) == 0:
            return np.zeros((0, len(concepts)), dtype="float32"), []
        
        # Embed concepts
        concept_texts = [f"concept: {c}" for c in concepts]
        concept_embs = self.embeddings.embed_query(concept_texts)
        
        # Map table names to indices
        name_to_idx = {t: i for i, t in enumerate(index.table_names)}
        table_list = [t for t in restrict_tables if t in name_to_idx]
        
        num_tables = len(table_list)
        num_concepts = len(concepts)
        coverage = np.zeros((num_tables, num_concepts), dtype="float32")
        
        # Threshold after power transform
        powered_threshold = np.power(sim_threshold, power_exponent)
        
        for i, t in enumerate(table_list):
            full_idx = name_to_idx[t]
            
            # Column-based similarity with power-similarity
            idxs = index.table_to_col_idx.get(t, None)
            if idxs is not None and len(idxs) > 0:
                sub_cols = index.col_embs[idxs]
                sims_cols = sub_cols @ concept_embs.T
                
                # Apply power-similarity: sim^N (favor depth over breadth)
                sims_cols = np.power(np.maximum(sims_cols, 0), power_exponent)
                sims_cols[sims_cols < powered_threshold] = 0
                
                # Max pooling (no clustering penalty - every column counts equally)
                sim_col_vec = sims_cols.max(axis=0)
            else:
                sim_col_vec = np.zeros(num_concepts, dtype="float32")
            
            # Tag-based similarity with power transform
            sim_tag_vec = index.table_tag_embs[full_idx] @ concept_embs.T
            sim_tag_vec = np.power(np.maximum(sim_tag_vec, 0), power_exponent)
            sim_tag_vec[sim_tag_vec < powered_threshold] = 0
            
            # Combine
            coverage[i, :] = self.col_weight * sim_col_vec + self.tag_weight * sim_tag_vec
        
        return coverage, table_list
    
    def score_tables(
        self,
        coverage: np.ndarray,
        table_list: List[str],
        base_similarity_scores: Dict[str, float] = None,
        coverage_weight: float = 0.63,
    ) -> Dict[str, float]:
        """
        Compute final table importance scores.
        
        Combines CCER coverage scores with base retrieval similarity.
        Cross-encoder is no longer used for table scoring.
        
        Args:
            coverage: Coverage matrix from compute_coverage
            table_list: List of table names
            base_similarity_scores: Optional base retrieval scores for ensemble
            coverage_weight: Weight for coverage (0.63 from optimization)
        """
        if not table_list:
            return {}
        
        # Coverage sums
        if coverage.size > 0:
            coverage_sums = coverage.sum(axis=1)
            coverage_scores = {t: float(coverage_sums[i]) for i, t in enumerate(table_list)}
        else:
            coverage_scores = {t: 0.0 for t in table_list}
        
        # Normalize coverage
        cov = np.array([coverage_scores.get(t, 0.0) for t in table_list], dtype="float32")
        cov_norm = cov / (cov.max() + 1e-6) if cov.size and cov.max() > 0 else cov
        
        # If no base scores, return pure coverage
        if base_similarity_scores is None:
            return {t: float(cov_norm[i]) for i, t in enumerate(table_list)}
        
        # Combine with base similarity
        base = np.array([base_similarity_scores.get(t, 0.0) for t in table_list], dtype="float32")
        base_norm = base / (base.max() + 1e-6) if base.size and base.max() > 0 else base
        
        combined = coverage_weight * cov_norm + (1.0 - coverage_weight) * base_norm
        combined = combined / (combined.max() + 1e-6) if combined.size and combined.max() > 0 else combined
        
        return {t: float(combined[i]) for i, t in enumerate(table_list)}
