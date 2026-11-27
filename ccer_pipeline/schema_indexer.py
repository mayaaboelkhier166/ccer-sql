# ===========================================
# CCER Pipeline - Schema Indexer
# ===========================================

from dataclasses import dataclass, field
from typing import Dict, List, Any, Tuple, Optional
import numpy as np
import pandas as pd
import networkx as nx
import faiss

import os
import pickle
import gc
from .embeddings import EmbeddingModels
from .llm_client import LLMClient
from .profiler import DatabaseProfiler
from .arabic_translator import ArabicTranslator, TableTranslation


@dataclass
class SchemaIndex:
    """
    Pre-computed resources for a single database.
    Contains all embeddings, indexes, and graphs needed for retrieval.
    """
    db_id: str
    schema_df: pd.DataFrame
    fk_graph: nx.Graph
    table_names: np.ndarray
    faiss_index: faiss.IndexFlatIP
    table_tag_embs: np.ndarray
    col_embs: np.ndarray
    table_to_col_idx: Dict[str, np.ndarray]
    table_tags: Dict[str, List[str]] = None
    # Arabic enhancement fields (optional)
    arabic_col_embs: Optional[np.ndarray] = None
    arabic_table_tag_embs: Optional[np.ndarray] = None
    arabic_table_tags: Optional[Dict[str, List[str]]] = None
    translation_dict: Optional[Dict[str, TableTranslation]] = None
    
    def save(self, directory: str) -> None:
        """
        Save index to disk using Split-File Strategy.
        - index.faiss: The C++ FAISS object
        - index.pkl: All python metadata
        """
        os.makedirs(directory, exist_ok=True)
        
        # 1. Save FAISS index using native writer
        faiss_path = os.path.join(directory, "index.faiss")
        faiss.write_index(self.faiss_index, faiss_path)
        
        # 2. Save Python metadata using Pickle
        # Exclude faiss_index from pickle manifest
        meta_path = os.path.join(directory, "index.pkl")
        metadata = {
            "db_id": self.db_id,
            "schema_df": self.schema_df,
            "fk_graph": self.fk_graph,
            "table_names": self.table_names,
            "table_tag_embs": self.table_tag_embs,
            "col_embs": self.col_embs,
            "table_to_col_idx": self.table_to_col_idx,
            "table_tags": self.table_tags,
            # Arabic fields
            "arabic_col_embs": self.arabic_col_embs,
            "arabic_table_tag_embs": self.arabic_table_tag_embs,
            "arabic_table_tags": self.arabic_table_tags,
            # Note: translation_dict not pickled (reconstructed from cache)
        }
        with open(meta_path, "wb") as f:
            pickle.dump(metadata, f)
            
    @classmethod
    def load(cls, directory: str) -> Optional['SchemaIndex']:
        """
        Load index from disk if incomplete.
        Returns None if files are missing.
        """
        faiss_path = os.path.join(directory, "index.faiss")
        meta_path = os.path.join(directory, "index.pkl")
        
        if not (os.path.exists(faiss_path) and os.path.exists(meta_path)):
            return None
            
        try:
            # 1. Load FAISS (native)
            index = faiss.read_index(faiss_path)
            
            # 2. Load Metadata (pickle)
            with open(meta_path, "rb") as f:
                meta = pickle.load(f)
                
            return cls(
                db_id=meta["db_id"],
                schema_df=meta["schema_df"],
                fk_graph=meta["fk_graph"],
                table_names=meta["table_names"],
                faiss_index=index,
                table_tag_embs=meta["table_tag_embs"],
                col_embs=meta["col_embs"],
                table_to_col_idx=meta["table_to_col_idx"],
                table_tags=meta["table_tags"],
                # Arabic fields (may be missing in old caches)
                arabic_col_embs=meta.get("arabic_col_embs"),
                arabic_table_tag_embs=meta.get("arabic_table_tag_embs"),
                arabic_table_tags=meta.get("arabic_table_tags"),
            )
        except Exception as e:
            print(f"⚠️ Failed to load cached index: {e}")
            return None


class SchemaIndexer:
    """
    Builds SchemaIndex resources for each database.
    Handles embedding generation, FAISS indexing, and FK graph construction.
    """
    
    def __init__(
        self,
        embeddings: EmbeddingModels,
        llm_client: LLMClient,
    ):
        self.embeddings = embeddings
        self.llm = llm_client
    
    def build_index(
        self, 
        schema: Dict[str, Any], 
        profiler: Optional[DatabaseProfiler] = None,
        db_path: str = "",
        arabic_config=None,
    ) -> SchemaIndex:
        """
        Build a complete SchemaIndex for one database.
        
        Args:
            schema: Database schema dict
            profiler: Optional DatabaseProfiler for enhanced metadata
            db_path: Path to database file (required for profiling)
            arabic_config: Optional ArabicConfig for Arabic enhancement
        
        Returns:
            SchemaIndex with all pre-computed resources
        """
        # --- CACHING LOGIC (New) ---
        db_id = schema.get("db_id", "unknown")
        
        # Determine cache path
        # If db_path is provided, put .index folder next to it
        # Otherwise use local .ccer_cache/indices/{db_id}
        if db_path:
            cache_dir = os.path.join(os.path.dirname(db_path), f".index_{db_id}")
        else:
            cache_dir = os.path.join(".ccer_cache", "indices", db_id)
            
        # Try to load existing index
        cached_index = SchemaIndex.load(cache_dir)
        if cached_index:
            # CHECK: If Arabic is requested but missing from cache, we MUST rebuild
            if arabic_config and arabic_config.enabled:
                if cached_index.arabic_table_tag_embs is None:
                    print(f"  [Indexer] Cache for {db_id} found but missing Arabic data. Rebuilding...")
                else:
                    return cached_index
            else:
                return cached_index
            
        # --- FALLBACK: Build from scratch ---
        
        tables: List[str] = schema["table_names_original"]
        columns = schema["column_names_original"]
        col_descs_all = schema.get("column_descriptions", [""] * len(columns))
        fk_descs = schema.get("foreign_key_descriptions", [])
        
        # Build set of PK column indices (handle composite keys which are lists)
        primary_keys = set()
        for pk in schema.get("primary_keys", []):
            if isinstance(pk, list):
                primary_keys.update(pk)  # Composite key - add all columns
            else:
                primary_keys.add(pk)
        
        # Build set of FK column indices
        foreign_keys = set()
        for fk_pair in schema.get("foreign_keys", []):
            foreign_keys.add(fk_pair[0])  # Child column is FK
        
        # ----- Build schema DataFrame with is_key flag -----
        schema_rows = []
        column_profiles: List[Optional['ColumnProfile']] = []
        for i, (tbl_idx, col_name) in enumerate(columns):
            if tbl_idx == -1:
                continue
            table_name = tables[tbl_idx]
            col_desc = col_descs_all[i] if i < len(col_descs_all) else ""
            
            # Check if this column is a PK or FK
            is_key = (i in primary_keys) or (i in foreign_keys)
            
            # Get profile summary if enabled
            profile_summary = ""
            col_profile = None
            if profiler and db_path:
                try:
                    # 1. Profile column (cached raw stats)
                    col_profile = profiler.profile_column(db_path, table_name, col_name)
                    
                    # 2. Summarize with LLM (cached summary)
                    if col_profile:
                        profile_text = profiler.profile_to_text(col_profile)
                        profile_summary = self.llm.summarize_column_profile(
                            table_name=table_name,
                            column_name=col_name,
                            bird_description=col_desc,
                            profile_text=profile_text
                        )
                except Exception as e:
                    # Fail gracefully on profiling errors
                    pass
            
            schema_rows.append({
                "table_name": table_name,
                "column_name": col_name,
                "column_description": col_desc,
                "is_key": is_key,
                "profile_summary": profile_summary,
            })
            # Store profile for minhash comparison later
            column_profiles.append(col_profile)
            
        schema_df = pd.DataFrame(schema_rows)
        
        # ----- Build FK graph -----
        fk_graph = nx.DiGraph()
        for t in tables:
            fk_graph.add_node(t)
        
        relation_semantics: Dict[Tuple[str, str], str] = {}
        for desc in fk_descs:
            child_table = desc["child_table"]
            parent_table = desc["parent_table"]
            child_column = desc["child_column"]
            parent_column = desc["parent_column"]
            summary = desc.get("summary", "")
            
            rel_text = f"{child_table}.{child_column} → {parent_table}.{parent_column}. {summary}"
            relation_semantics[(child_table, child_column)] = rel_text
            
            fk_graph.add_edge(
                child_table,
                parent_table,
                fk=(child_column, parent_column),
                description=rel_text,
            )
            
        # ----- Implicit FK Discovery via Minhash -----
        if profiler and db_path:
            # 1. Filter out profiles with valid minhash signatures
            # Require minimum 10 distinct values to avoid boolean/enum false positives
            valid_profiles = [
                p for p in column_profiles 
                if p and p.minhash_signature and p.distinct_count >= 10
            ]
            
            # 2. Compare every column to every other column O(N^2)
            for i, p1 in enumerate(valid_profiles):
                for j in range(i + 1, len(valid_profiles)):
                    p2 = valid_profiles[j]
                    
                    # Skip if same table
                    if p1.table_name == p2.table_name:
                        continue
                        
                    # Calculate Jaccard resemblance
                    sig1 = p1.minhash_signature
                    sig2 = p2.minhash_signature
                    if len(sig1) != len(sig2) or len(sig1) == 0:
                        continue
                        
                    matches = sum(1 for a, b in zip(sig1, sig2) if a == b)
                    resemblance = matches / len(sig1)
                    
                    # Column name similarity bonus: if names share a root, lower threshold
                    name1 = p1.column_name.lower().replace("_", "").replace(" ", "")
                    name2 = p2.column_name.lower().replace("_", "").replace(" ", "")
                    name_similar = (name1 in name2 or name2 in name1 or 
                                    name1 == name2)
                    
                    # Use 0.4 threshold for name-similar columns, 0.8 for others
                    threshold = 0.4 if name_similar else 0.8
                    
                    if resemblance > threshold:
                        # High overlap found! We discovered an implicit join
                        # Decide direction: parent has more or equal distinct values
                        if p1.distinct_count >= p2.distinct_count:
                            parent_p, child_p = p1, p2
                        else:
                            parent_p, child_p = p2, p1
                            
                        # Avoid adding if an explicit FK already exists
                        if not fk_graph.has_edge(child_p.table_name, parent_p.table_name):
                            rel_text = f"{child_p.table_name}.{child_p.column_name} → {parent_p.table_name}.{parent_p.column_name}. [IMPLICIT JOIN discovered via AT&T Minhash overlap ({resemblance*100:.1f}%)]"
                            relation_semantics[(child_p.table_name, child_p.column_name)] = rel_text
                            
                            fk_graph.add_edge(
                                child_p.table_name,
                                parent_p.table_name,
                                fk=(child_p.column_name, parent_p.column_name),
                                description=rel_text,
                                implicit=True
                            )
                            print(f"  [Minhash] Discovered implicit join: {child_p.table_name}.{child_p.column_name} -> {parent_p.table_name}.{parent_p.column_name} ({resemblance*100:.0f}%)")
        
        # ----- Per-table passages and tags -----
        table_names_unique = schema_df["table_name"].unique()
        table_passages: List[str] = []
        table_tag_texts: List[str] = []
        table_tags_map: Dict[str, List[str]] = {}
        
        for t in table_names_unique:
            sub = schema_df[schema_df["table_name"] == t]
            cols = sub["column_name"].tolist()
            col_descs = sub["column_description"].tolist()
            col_list = ", ".join(cols)
            
            # FK relations for this table
            rels = [txt for (src, _), txt in relation_semantics.items() if src == t]
            rel_text = " ".join(rels) if rels else ""
            
            table_passages.append(f"passage: Table {t}. Columns: {col_list}. {rel_text}")
            
            # Generate tags via LLM (cached)
            tags = self.llm.generate_table_tags(
                table_name=t,
                columns=cols,
                column_descriptions=col_descs,
            )
            table_tags_map[t] = tags
            table_tag_texts.append(f"passage: tags: {', '.join(tags)}")
        
        # ----- Embeddings -----
        # Table passage embeddings
        table_embs = self.embeddings.embed_schema(table_passages)
        dim = table_embs.shape[1]
        
        # FAISS index
        index = faiss.IndexFlatIP(dim)
        index.add(table_embs)
        
        # Table tag embeddings
        table_tag_embs = self.embeddings.embed_schema(table_tag_texts)
        
        # Column embeddings
        col_texts = [
            f"{row.table_name}.{row.column_name}: {row.column_description or '-'}"
            for _, row in schema_df.iterrows()
        ]
        col_embs = self.embeddings.embed_schema(col_texts)
        

        
        # ----- Table to column index mapping -----
        table_to_col_idx: Dict[str, np.ndarray] = {}
        table_vals = schema_df["table_name"].values
        for t in table_names_unique:
            idxs = np.where(table_vals == t)[0]
            table_to_col_idx[t] = idxs
        
        # ----- Arabic Enhancement -----
        arabic_col_embs = None
        arabic_table_tag_embs_arr = None
        arabic_table_tags_map = None
        translation_dict = None
        
        if arabic_config and arabic_config.enabled:
            try:
                # 1. Translate column names/descriptions
                translator = ArabicTranslator(llm_client=self.llm, cache=self.llm.cache)
                
                if arabic_config.enable_arabic_columns:
                    translation_dict = translator.translate_database(db_id, schema_df, arabic_config)
                    
                    # 2. Build Arabic column embeddings
                    ar_col_texts = []
                    for _, row in schema_df.iterrows():
                        ar_text = translator.get_arabic_column_text(
                            row.table_name, row.column_name, translation_dict
                        )
                        ar_col_texts.append(ar_text)
                    arabic_col_embs = self.embeddings.embed_schema(ar_col_texts)
                
                # 3. Generate Arabic table tags
                if arabic_config.enable_arabic_tags:
                    arabic_table_tags_map = {}
                    ar_tag_texts = []
                    
                    for t in table_names_unique:
                        sub = schema_df[schema_df["table_name"] == t]
                        cols = sub["column_name"].tolist()
                        col_descs = sub["column_description"].tolist()
                        
                        # Get Arabic column names if translation available
                        ar_cols = None
                        ar_descs = None
                        if translation_dict and t in translation_dict:
                            trans = translation_dict[t]
                            ar_cols = [trans.columns[c].arabic_name if c in trans.columns else c for c in cols]
                            ar_descs = [trans.columns[c].arabic_desc if c in trans.columns else d for c, d in zip(cols, col_descs)]
                        
                        ar_tags = self.llm.generate_arabic_table_tags(
                            table_name=t,
                            columns=cols,
                            arabic_columns=ar_cols,
                            column_descriptions=col_descs,
                            arabic_descriptions=ar_descs,
                        )
                        arabic_table_tags_map[t] = ar_tags
                        ar_tag_texts.append(f"passage: tags: {', '.join(ar_tags)}")
                    
                    arabic_table_tag_embs_arr = self.embeddings.embed_schema(ar_tag_texts)
                    
            except Exception as e:
                print(f"⚠️ Arabic enhancement failed (proceeding without): {e}")
        
        final_index = SchemaIndex(
            db_id=db_id,
            schema_df=schema_df,
            fk_graph=fk_graph,
            table_names=table_names_unique,
            faiss_index=index,
            table_tag_embs=table_tag_embs,
            col_embs=col_embs,
            table_to_col_idx=table_to_col_idx,
            table_tags=table_tags_map,
            # Arabic fields
            arabic_col_embs=arabic_col_embs,
            arabic_table_tag_embs=arabic_table_tag_embs_arr,
            arabic_table_tags=arabic_table_tags_map,
            translation_dict=translation_dict,
        )
        
        
        # Save to cache after building
        # Explicitly clean up old memory before saving to be safe
        gc.collect()
        
        final_index.save(cache_dir)
        return final_index
