# ===========================================
# CCER Pipeline - Table Retriever
# ===========================================

from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd

from .embeddings import EmbeddingModels
from .llm_client import LLMClient
from .schema_indexer import SchemaIndex


class TableRetriever:
    """
    Dual-view table retrieval with optional cross-encoder reranking.
    
    View 1: Table passage similarity (structural)
    View 2: Tag similarity (semantic, English)
    View 3: Arabic tag similarity (semantic, Arabic) [optional]
    """
    
    def __init__(
        self,
        embeddings: EmbeddingModels,
        llm_client: LLMClient,
        alpha: float = 0.5,
        arabic_config=None,
    ):
        self.embeddings = embeddings
        self.llm = llm_client
        self.alpha = alpha  # Balance between passage and tag similarity
        self.arabic_config = arabic_config
    
    def retrieve(
        self,
        question: str,
        index: SchemaIndex,
        top_k: int = 8,
        overshoot_k: int = 16,
    ) -> List[str]:
        """
        Dual-view retrieval: combines passage, English tag, and Arabic tag similarity.
        
        Args:
            question: Natural language question (Arabic)
            index: Pre-computed SchemaIndex for the database
            top_k: Number of tables to return
            overshoot_k: Candidates to consider before final selection
        
        Returns:
            List of table names (top_k)
        """
        # Generate question tags (cached)
        q_tags = self.llm.generate_query_tags(question)
        q_tags_str = ", ".join(q_tags)
        
        # Embed question
        q_emb = self.embeddings.embed_query([f"query: {question}"])
        
        # FAISS search (View 1: passage similarity)
        k1 = min(max(overshoot_k, top_k), len(index.table_names))
        sims1, idxs1 = index.faiss_index.search(q_emb, k1)
        candidate_idxs = idxs1[0]
        candidate_main_sims = sims1[0]
        
        # Tag similarity (View 2: English)
        q_tag_emb = self.embeddings.embed_query([f"query: tags: {q_tags_str}"])[0]
        cand_tag_embs = index.table_tag_embs[candidate_idxs]
        tag_sims = cand_tag_embs @ q_tag_emb
        
        # Arabic tag similarity (View 3: Arabic) — optional
        ar_tag_sims = np.zeros_like(tag_sims)
        use_arabic = (
            self.arabic_config
            and self.arabic_config.enabled
            and self.arabic_config.enable_arabic_tags
            and index.arabic_table_tag_embs is not None
        )
        
        if use_arabic:
            # Generate Arabic query tags
            ar_q_tags = self.llm.generate_arabic_query_tags(question)
            ar_q_tags_str = ", ".join(ar_q_tags)
            ar_q_tag_emb = self.embeddings.embed_query([f"query: tags: {ar_q_tags_str}"])[0]
            ar_cand_tag_embs = index.arabic_table_tag_embs[candidate_idxs]
            ar_tag_sims = ar_cand_tag_embs @ ar_q_tag_emb
        
        # Combine scores:
        # combined = α * passage + (1-α) * tag_blend
        # tag_blend = (1-ar_weight) * eng_tags + ar_weight * ar_tags
        tag_weight = 1.0 - self.alpha
        if use_arabic:
            ar_weight = self.arabic_config.arabic_weight
            tag_blend = (1.0 - ar_weight) * tag_sims + ar_weight * ar_tag_sims
        else:
            tag_blend = tag_sims
        
        combined = self.alpha * candidate_main_sims + tag_weight * tag_blend
        
        # DEBUG: Print ranking components for top candidate
        if len(candidate_idxs) > 0:
            top_idx = np.argmax(combined)
            print(f" DEBUG: T={index.table_names[candidate_idxs[top_idx]]} | P={candidate_main_sims[top_idx]:.3f} | E_Tag={tag_sims[top_idx]:.3f} | A_Tag={ar_tag_sims[top_idx]:.3f} | Final={combined[top_idx]:.3f}")
        
        # Select top_k
        k_final = min(top_k, len(candidate_idxs))
        best_order = np.argsort(-combined)[:k_final]
        best_indices = candidate_idxs[best_order]
        
        return [index.table_names[i] for i in best_indices]
    
    def rerank(
        self,
        question: str,
        candidate_tables: List[str],
        schema_df: pd.DataFrame,
        top_k: int,
        max_cols_preview: int = 25,
        translation_dict: Optional[Dict] = None,
    ) -> Tuple[List[str], Dict[str, float]]:
        """
        Re-rank tables using cross-encoder.
        When Arabic translations are available, uses Arabic column names/descriptions.
        
        Returns:
            Tuple of (reranked tables, score map)
        """
        if not candidate_tables:
            return [], {}
        
        if self.embeddings.reranker is None:
            return candidate_tables[:top_k], {}
        
        # Determine if Arabic reranking should be used
        use_arabic = (
            self.arabic_config
            and self.arabic_config.enabled
            and self.arabic_config.enable_arabic_columns
            and translation_dict
        )
        
        # Build query-table pairs
        pairs: List[Tuple[str, str]] = []
        for t in candidate_tables:
            sub = schema_df[schema_df["table_name"] == t]
            cols = sub["column_name"].tolist()[:max_cols_preview]
            
            if use_arabic and t in translation_dict:
                # Use Arabic column names and descriptions alongside English names for better cross-encoder matching
                trans = translation_dict[t]
                ar_cols = []
                for c in cols:
                    if c in trans.columns:
                        entry = trans.columns[c]
                        col_str = f"{c} ({entry.arabic_name})"
                        if entry.arabic_desc:
                            col_str += f" - {entry.arabic_desc}"
                        ar_cols.append(col_str)
                    else:
                        ar_cols.append(c)
                schema_snippet = ", ".join(ar_cols)
                schema_text = f"جدول {trans.arabic_table_name} بأعمدة: {schema_snippet}"
            else:
                schema_snippet = ", ".join(cols)
                schema_text = f"Table {t} with columns: {schema_snippet}"
            
            pairs.append((question, schema_text))
        
        # Score and rank
        scores = self.embeddings.rerank(pairs)
        if len(scores) == 0:
            return candidate_tables[:top_k], {}
        
        order = np.argsort(-scores)
        ordered_tables = [candidate_tables[i] for i in order[:min(top_k, len(candidate_tables))]]
        score_map = {candidate_tables[i]: float(scores[i]) for i in range(len(candidate_tables))}
        
        return ordered_tables, score_map

