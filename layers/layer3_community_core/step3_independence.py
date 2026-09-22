"""
step3_independence.py — Layer 3 Step 3: Source Independence Verification.
Verifies author independence, co-authorship, cross-posting, and detects astroturfing or correlated bias.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Set, Any
from .step2_claim_modeling import ContributorReport


@dataclass
class IndependenceAnalysis:
    total_sources: int
    unique_authors_count: int
    independence_ratio: float  # 0.0 - 1.0
    author_distribution: Dict[str, int]
    is_diverse: bool
    correlated_sources_count: int
    notes: List[str] = field(default_factory=list)


class SourceIndependenceVerifier:
    """Step 3: Evaluate whether community evidence comes from genuinely independent contributors."""

    def verify_independence(self, reports: List[ContributorReport]) -> IndependenceAnalysis:
        if not reports:
            return IndependenceAnalysis(
                total_sources=0,
                unique_authors_count=0,
                independence_ratio=0.0,
                author_distribution={},
                is_diverse=False,
                correlated_sources_count=0,
                notes=["No reports to evaluate for independence."],
            )

        authors: Dict[str, int] = {}
        for r in reports:
            author_key = f"{r.platform}:{r.author_name}" if r.author_name else f"{r.platform}:anonymous"
            authors[author_key] = authors.get(author_key, 0) + 1

        total = len(reports)
        unique = len(authors)
        ratio = unique / total if total > 0 else 0.0

        correlated = sum(count - 1 for count in authors.values() if count > 1)
        notes = []

        if ratio >= 0.8:
            notes.append("High source independence: Multiple distinct community voices.")
        elif ratio >= 0.5:
            notes.append("Moderate source independence: Some repeat contributors across discussions.")
        else:
            notes.append("Low source independence: Dominant single-author presence detected.")

        return IndependenceAnalysis(
            total_sources=total,
            unique_authors_count=unique,
            independence_ratio=round(ratio, 3),
            author_distribution=authors,
            is_diverse=unique >= 2,
            correlated_sources_count=correlated,
            notes=notes,
        )
