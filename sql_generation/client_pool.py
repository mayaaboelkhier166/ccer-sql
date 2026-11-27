# ===========================================
# Groq Client Pool with API Key Rotation
# ===========================================
"""
Manages multiple Groq API keys with rotation to avoid rate limits.
Supports automatic retry with fallback to next key on rate limit errors.
"""

import os
import threading
import time
from typing import List, Optional, Callable, Any, Dict
from dataclasses import dataclass


@dataclass
class RateLimitInfo:
    """Tracks rate limit state for an API key."""
    key_index: int
    reset_time: float = 0.0
    is_limited: bool = False


class GroqClientPool:
    """
    Pool of Groq API keys with round-robin rotation.
    
    Features:
    - Automatic rotation between multiple API keys
    - Thread-safe key selection
    - Retry with fallback on rate limit errors
    - Tracks rate limit state per key
    
    Usage:
        pool = GroqClientPool([key1, key2, key3])
        api_key = pool.get_key()
        # Use api_key with langchain-groq
    """
    
    def __init__(self, api_keys: Optional[List[str]] = None):
        """
        Initialize the client pool.
        
        Args:
            api_keys: List of Groq API keys. If None, reads from environment.
        """
        if api_keys is None:
            # Try to load from environment
            api_keys = self._load_keys_from_env()
        
        # Filter out None/empty keys
        self.keys = [k for k in api_keys if k and k.strip()]
        
        if not self.keys:
            raise ValueError(
                "No valid Groq API keys provided. "
                "Set GROQ_API_KEY or GROQ_API_KEY_1, GROQ_API_KEY_2, etc."
            )
        
        self._current_idx = 0
        self._lock = threading.Lock()
        self._rate_limits: List[RateLimitInfo] = [
            RateLimitInfo(key_index=i) for i in range(len(self.keys))
        ]
        
        # Cache for LangChain ChatGroq instances 
        # Key: (api_key, model, temperature)
        self._client_cache: Dict[tuple, Any] = {}
    
    def _load_keys_from_env(self) -> List[str]:
        """Load API keys from environment variables only."""
        keys = []
        
        # Try single key first
        single_key = os.getenv("GROQ_API_KEY")
        if single_key:
            keys.append(single_key)
        
        # Try numbered keys (GROQ_API_KEY_1, GROQ_API_KEY_2, etc.) up to 99
        for i in range(1, 100):
            key = os.getenv(f"GROQ_API_KEY_{i}")
            if key:
                keys.append(key)
        
        return keys
    
    def get_key(self) -> str:
        """
        Get the next available API key using round-robin rotation.
        
        Thread-safe implementation.
        
        Returns:
            API key string
        """
        with self._lock:
            # Find next available key (not rate limited)
            for _ in range(len(self.keys)):
                idx = self._current_idx
                self._current_idx = (self._current_idx + 1) % len(self.keys)
                
                # Check if this key is rate limited
                if self._rate_limits[idx].is_limited:
                    if time.time() > self._rate_limits[idx].reset_time:
                        # Rate limit expired
                        self._rate_limits[idx].is_limited = False
                    else:
                        # Still limited, try next key
                        continue
                
                return self.keys[idx]
            
            # All keys are rate limited, return first one anyway
            return self.keys[0]
            
    def get_client(self, model: str, temperature: float = 0.0) -> Any:
        """
        Get a cached ChatGroq client using the next available API key.
        This maximizes connection pooling and prevents thrashing.
        """
        key = self.get_key()
        return self.get_client_for_key(key, model, temperature)
    
    def get_client_for_key(self, key: str, model: str, temperature: float = 0.0) -> Any:
        """
        Get a cached ChatGroq client for a SPECIFIC key (no rotation).
        """
        from langchain_groq import ChatGroq
        
        cache_key = (key, model, temperature)
        
        with self._lock:
            if cache_key not in self._client_cache:
                self._client_cache[cache_key] = ChatGroq(
                    api_key=key, 
                    model=model, 
                    temperature=temperature
                )
            return self._client_cache[cache_key]
    
    def mark_rate_limited(self, key: str, retry_after: float = 60.0):
        """
        Mark a key as rate limited.
        
        Args:
            key: The API key that hit rate limit
            retry_after: Seconds until retry (default 60s)
        """
        with self._lock:
            try:
                idx = self.keys.index(key)
                self._rate_limits[idx].is_limited = True
                self._rate_limits[idx].reset_time = time.time() + retry_after
            except ValueError:
                pass  # Key not in pool
    
    def call_with_retry(
        self, 
        func: Callable, 
        *args, 
        max_retries: int = 3,
        **kwargs
    ) -> Any:
        """
        Call a function with automatic retry on rate limit errors.
        
        Args:
            func: Function to call (should accept api_key as first arg)
            *args: Additional arguments
            max_retries: Maximum retry attempts
            **kwargs: Additional keyword arguments
            
        Returns:
            Function result
            
        Raises:
            Exception: If all retries exhausted
        """
        last_error = None
        
        for attempt in range(max_retries * len(self.keys)):
            api_key = self.get_key()
            
            try:
                return func(api_key, *args, **kwargs)
            except Exception as e:
                error_str = str(e).lower()
                
                # Check if rate limit error
                if "rate" in error_str and "limit" in error_str:
                    self.mark_rate_limited(api_key)
                    last_error = e
                    continue
                    
                # Not a rate limit error, re-raise
                raise
        
        # All retries exhausted
        raise Exception(f"All API keys rate limited after {max_retries} retries. Last error: {last_error}")
    
    @property
    def num_keys(self) -> int:
        """Number of API keys in the pool."""
        return len(self.keys)
    
    def __len__(self) -> int:
        return len(self.keys)


# Global pool instance (initialized lazily)
_global_pool: Optional[GroqClientPool] = None


def get_groq_pool() -> GroqClientPool:
    """
    Get or create the global Groq client pool.
    
    Returns:
        GroqClientPool instance
    """
    global _global_pool
    
    if _global_pool is None:
        _global_pool = GroqClientPool()
    
    return _global_pool



def reset_groq_pool():
    """Reset the global pool (useful for testing)."""
    global _global_pool
    _global_pool = None


class AllKeysExhaustedError(Exception):
    """Raised when every API key in the pool has been rate-limited."""
    pass


def safe_invoke_groq(prompt: str, model: str, temperature: float = 0.0, max_retries: int = None, verbose: bool = False) -> Any:
    """
    Safe invocation with rate limit handling (429) and key rotation.
    Wrapper around ChatGroq.
    
    Cycles through ALL available keys (2 full rotations) before giving up.
    Properly marks each failing key as rate-limited so it is skipped.
    
    Update: If all keys are exhausted, sleeps for 5 minutes and tries one more full rotation.
    """
    from langchain_groq import ChatGroq
    import time
    
    pool = get_groq_pool()
    
    # Default: try each key twice (2 full rotations through all keys)
    if max_retries is None:
        max_retries = pool.num_keys * 2
    
    last_error = None
    
    # We allow up to 2 "Exhaustion Cycles"
    # An exhaustion cycle is when we've tried max_retries times and still failed.
    # We will sleep for 5 minutes between exhaustion cycles.
    for cycle in range(2):
        for i in range(max_retries):
            # Get the next available key and create client for that specific key
            current_key = pool.get_key()
            
            try:
                llm = pool.get_client_for_key(current_key, model=model, temperature=temperature)
                return llm.invoke(prompt)
                
            except Exception as e:
                last_error = e
                error_str = str(e).lower()
                if any(x in error_str for x in ["429", "rate limit", "rate_limit"]):
                    # Mark this specific key as rate-limited so get_key() skips it
                    pool.mark_rate_limited(current_key)
                    if verbose:
                        print(f"  ⚠️ Rate Limit on key ...{current_key[-6:]}. Marked limited. Rotating... (Attempt {i+1}/{max_retries})")
                    time.sleep(0.5)
                    continue
                elif any(x in error_str for x in ["401", "unauthorized", "expired_api_key", "403"]):
                    # Auth error — mark and rotate
                    pool.mark_rate_limited(current_key)
                    if verbose:
                        print(f"  ⚠️ Auth Error on key ...{current_key[-6:]}. Rotating... (Attempt {i+1}/{max_retries})")
                    continue
                    
                # Not a rate/auth error — re-raise immediately  
                raise e
        
        # If we finished the max_retries loop and haven't returned, we've exhausted all keys
        if cycle == 0:
            print(f"\n[RATE LIMIT] All {pool.num_keys} API keys are currently rate-limited.")
            print(f"[RATE LIMIT] Sleeping for 5 minutes (300s) to allow quota to refresh...")
            time.sleep(300)
            print("[RATE LIMIT] Resuming and retrying...")
        else:
            # All keys exhausted even after a 5-minute wait
            raise AllKeysExhaustedError(
                f"All {pool.num_keys} API keys are STILL rate-limited after 5-minute wait. "
                f"Last error: {last_error}"
            )