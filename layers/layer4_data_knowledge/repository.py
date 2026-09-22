"""
repository.py — Layer 4: Data & Knowledge Store.
Holds raw data caches, extracted claims, metadata, and handles persistence.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional
import time


@dataclass
class CachedDataEntry:
    query: str
    timestamp: float
    raw_so_answers: List[Dict[str, Any]]
    raw_gh_comments: List[Dict[str, Any]]
    extracted_claims: List[Dict[str, Any]]
    metadata: Dict[str, Any] = field(default_factory=dict)


class DataKnowledgeRepository:
    """In-memory and cached repository for raw community data and structured claims."""

    def __init__(self, ttl_seconds: int = 3600):
        self.ttl_seconds = ttl_seconds
        self._cache: Dict[str, CachedDataEntry] = {}

    def get(self, query: str) -> Optional[CachedDataEntry]:
        norm_q = query.strip().lower()
        entry = self._cache.get(norm_q)
        if entry:
            if time.time() - entry.timestamp > self.ttl_seconds:
                del self._cache[norm_q]
                return None
            return entry
        return None

    def store(
        self,
        query: str,
        raw_so_answers: List[Dict[str, Any]],
        raw_gh_comments: List[Dict[str, Any]],
        extracted_claims: List[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> CachedDataEntry:
        norm_q = query.strip().lower()
        entry = CachedDataEntry(
            query=query,
            timestamp=time.time(),
            raw_so_answers=raw_so_answers,
            raw_gh_comments=raw_gh_comments,
            extracted_claims=extracted_claims,
            metadata=metadata or {},
        )
        self._cache[norm_q] = entry
        return entry

    def clear(self):
        self._cache.clear()
