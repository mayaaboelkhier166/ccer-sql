# ===========================================
# CCER Pipeline - Embedding Models
# ===========================================

from typing import List, Tuple
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder


import torch
import threading

class EmbeddingModels:
    """
    Manages embedding and reranking models.
    Lazy loading to avoid initialization until first use.
    Implements a thread-safe Multiton pattern to ensure identical model configs
    share the same memory footprint across the entire application.
    """
    
    _instances = {}
    _lock = threading.Lock()

    def __new__(
        cls,
        schema_model: str = "intfloat/multilingual-e5-base",
        query_model: str = None,
        reranker_model: str = "jinaai/jina-reranker-v3",
    ):
        query_model_resolved = query_model or schema_model
        key = (schema_model, query_model_resolved, reranker_model)
        
        with cls._lock:
            if key not in cls._instances:
                instance = super().__new__(cls)
                instance._initialized = False
                cls._instances[key] = instance
            return cls._instances[key]
    
    def __init__(
        self,
        schema_model: str = "intfloat/multilingual-e5-base",
        query_model: str = None,
        reranker_model: str = "jinaai/jina-reranker-v3",  # Matches config.py
    ):
        if getattr(self, '_initialized', False):
            return
            
        self.schema_model_name = schema_model
        self.query_model_name = query_model or schema_model
        self.reranker_model_name = reranker_model
        
        # Lazy loaded
        self._schema_encoder = None
        self._query_encoder = None
        self._reranker = None
        
        self._initialized = True
    
    @property
    def schema_encoder(self) -> SentenceTransformer:
        """Get schema embedding model (lazy load, thread-safe)."""
        if self._schema_encoder is None:
            with self._lock:
                if self._schema_encoder is None:
                    self._schema_encoder = SentenceTransformer(
                        self.schema_model_name,
                        model_kwargs={"torch_dtype": torch.float16, "low_cpu_mem_usage": True},
                    )
        return self._schema_encoder
    
    @property
    def query_encoder(self) -> SentenceTransformer:
        """Get query embedding model (lazy load, thread-safe)."""
        if self._query_encoder is None:
            with self._lock:
                if self._query_encoder is None:
                    if self.query_model_name == self.schema_model_name:
                        self._query_encoder = self.schema_encoder
                    else:
                        self._query_encoder = SentenceTransformer(
                            self.query_model_name,
                            model_kwargs={"torch_dtype": torch.float16, "low_cpu_mem_usage": True},
                        )
        return self._query_encoder
    
    @property
    def reranker(self):
        """Get reranker model (lazy load, thread-safe, may be None if loading fails)."""
        if self._reranker is None:
            with self._lock:
                if self._reranker is None:
                    try:
                        # Simplified BGE loader: use standard from_pretrained (matches manual test)
                        if "bge-reranker-v2-m3" in self.reranker_model_name:
                            print(f"[Loading] {self.reranker_model_name} (standard from_pretrained)...")
                            from transformers import AutoModelForSequenceClassification, AutoTokenizer
                            import torch
                            import os as _os
                            _hf_token = _os.environ.get("HF_TOKEN", None)

                            class BGEWrapper:
                                def __init__(self, model_name):
                                    kw = {"token": _hf_token} if _hf_token else {}
                                    self.tokenizer = AutoTokenizer.from_pretrained(model_name, **kw)
                                    self.device = "cuda" if torch.cuda.is_available() else "cpu"
                                    self.model = AutoModelForSequenceClassification.from_pretrained(
                                        model_name,
                                        torch_dtype=torch.float16,
                                        low_cpu_mem_usage=True,
                                        **kw
                                    ).to(self.device).eval()
                                    print(f"  [OK] Loaded reranker from {model_name} (standard loader)")
                                
                                def predict(self, pairs):
                                    with torch.no_grad():
                                        inputs = self.tokenizer(
                                            pairs,
                                            padding=True,
                                            truncation=True,
                                            return_tensors="pt",
                                            max_length=512,
                                        ).to(self.device)
                                        scores = self.model(**inputs).logits.view(-1,).float()
                                        return scores.cpu().numpy()

                            self._reranker = BGEWrapper(self.reranker_model_name)
                        elif "jina-reranker" in self.reranker_model_name:
                            # Jina rerankers require trust_remote_code=True
                            import os as _os
                            _os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "0")
                            import sys
                            print(f"[Loading] Reranker: {self.reranker_model_name} (Jina model, may download on first use)...", flush=True)
                            sys.stdout.flush()
                            try:
                                self._reranker = CrossEncoder(
                                    self.reranker_model_name,
                                    trust_remote_code=True,
                                    automodel_args={"torch_dtype": "auto"},
                                )
                                
                                # Fix for Jina V3 batch_size > 1 padding error
                                # The tokenizer has pad_token_id but the model config doesn't, causing ValueError.
                                self._reranker.model.config.pad_token_id = self._reranker.tokenizer.eos_token_id
                                self._reranker.tokenizer.pad_token = self._reranker.tokenizer.eos_token
                                self._reranker.tokenizer.pad_token_id = self._reranker.tokenizer.eos_token_id
                                self._reranker.tokenizer.padding_side = "right"
                                
                                print(f"  [OK] Reranker loaded: {self.reranker_model_name}", flush=True)
                            except Exception as jina_err:
                                print(f"  [WARN] Jina reranker failed: {jina_err}", flush=True)
                                print(f"  [FALLBACK] Loading cross-encoder/ms-marco-MiniLM-L-6-v2...", flush=True)
                                self._reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
                                print(f"  [OK] Fallback reranker loaded.", flush=True)
                        else:
                            # Enable HuggingFace download progress bars
                            import os as _os
                            _os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "0")
                            import sys
                            print(f"[Loading] Reranker: {self.reranker_model_name} (this may download on first use)...", flush=True)
                            sys.stdout.flush()
                            self._reranker = CrossEncoder(self.reranker_model_name)
                            print(f"  [OK] Reranker loaded: {self.reranker_model_name}", flush=True)
                    except Exception as e:
                        print(f"[WARN] Could not load reranker '{self.reranker_model_name}': {e}")
                        print(f"  [FALLBACK] Loading cross-encoder/ms-marco-MiniLM-L-6-v2...")
                        try:
                            self._reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
                            print(f"  [OK] Fallback reranker loaded.")
                        except Exception:
                            self._reranker = False  # Mark as failed
        return self._reranker if self._reranker is not False else None
    
    def embed_schema(
        self,
        texts: List[str],
        normalize: bool = True,
    ) -> np.ndarray:
        """Embed schema texts (tables, columns)."""
        return self.schema_encoder.encode(
            texts,
            normalize_embeddings=normalize,
            convert_to_numpy=True,
        ).astype("float32")
    
    def embed_query(
        self,
        texts: List[str],
        normalize: bool = True,
    ) -> np.ndarray:
        """Embed query texts."""
        return self.query_encoder.encode(
            texts,
            normalize_embeddings=normalize,
            convert_to_numpy=True,
        ).astype("float32")
    
    def rerank(
        self,
        pairs: List[Tuple[str, str]],
    ) -> np.ndarray:
        """Rerank query-document pairs. Returns scores or empty array if no reranker."""
        if self.reranker is None:
            return np.array([])
        scores = self.reranker.predict(pairs)
        return np.asarray(scores, dtype="float32")



