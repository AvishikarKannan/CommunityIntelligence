"""
step5_inference.py — Layer 3 Step 5: Collective Evidence Inference.
Executes consensus clustering, calculates cluster support weights W(C_k), and infers dominant solution paths.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from config import CONSENSUS_MIN_CONTRIBUTORS, SIMILARITY_THRESHOLD
from .step2_claim_modeling import ContributorReport, AtomicClaim


@dataclass
class EvidenceCluster:
    cluster_id: int
    representative_claim: str
    representative_report_id: str
    member_report_ids: List[str] = field(default_factory=list)
    member_claims: List[AtomicClaim] = field(default_factory=list)
    unique_authors: List[str] = field(default_factory=list)
    unique_authors_count: int = 0
    avg_credibility: float = 0.0
    support_weight: float = 0.0  # W(C_k) = avg_credibility * member_count
    is_consensus: bool = False
    has_accepted_solution: bool = False


@dataclass
class CollectiveInferenceResult:
    clusters: List[EvidenceCluster]
    consensus_clusters: List[EvidenceCluster]
    dominant_cluster: Optional[EvidenceCluster]
    total_clusters: int
    top_expert_reports: List[ContributorReport]
    consensus_ratio: float


class CollectiveEvidenceInferenceEngine:
    """Step 5: Perform semantic consensus clustering and collective evidence inference."""

    def infer_consensus(
        self,
        reports: List[ContributorReport],
        reliability_scores: Dict[str, float],
    ) -> CollectiveInferenceResult:
        if not reports:
            return CollectiveInferenceResult(
                clusters=[],
                consensus_clusters=[],
                dominant_cluster=None,
                total_clusters=0,
                top_expert_reports=[],
                consensus_ratio=0.0,
            )

        clusters = self._cluster_reports(reports, reliability_scores)

        consensus_clusters = [c for c in clusters if c.is_consensus]
        dominant_cluster = max(clusters, key=lambda c: c.support_weight) if clusters else None

        # Sort reports by credibility
        sorted_reports = sorted(
            reports,
            key=lambda r: reliability_scores.get(r.report_id, 0.0),
            reverse=True,
        )

        consensus_ratio = len(consensus_clusters) / len(clusters) if clusters else 0.0

        return CollectiveInferenceResult(
            clusters=clusters,
            consensus_clusters=consensus_clusters,
            dominant_cluster=dominant_cluster,
            total_clusters=len(clusters),
            top_expert_reports=sorted_reports[:5],
            consensus_ratio=round(consensus_ratio, 3),
        )

    def _cluster_reports(
        self,
        reports: List[ContributorReport],
        reliability_scores: Dict[str, float],
    ) -> List[EvidenceCluster]:
        texts = [r.full_body for r in reports]
        try:
            vec = TfidfVectorizer(stop_words="english", max_features=3000, ngram_range=(1, 2))
            mat = vec.fit_transform(texts)
            sim = cosine_similarity(mat)
        except Exception:
            sim = np.eye(len(reports))

        assigned = [False] * len(reports)
        clusters: List[EvidenceCluster] = []

        for i, r_i in enumerate(reports):
            if assigned[i]:
                continue

            c_members = [r_i]
            assigned[i] = True

            for j, r_j in enumerate(reports):
                if assigned[j] or i == j:
                    continue
                if sim[i, j] >= SIMILARITY_THRESHOLD:
                    c_members.append(r_j)
                    assigned[j] = True

            # Calculate cluster metrics
            member_ids = [m.report_id for m in c_members]
            all_claims = [cl for m in c_members for cl in m.claims]
            unique_authors = list({m.author_name for m in c_members if m.author_name})
            has_accepted = any(m.is_accepted_or_resolution for m in c_members)

            cred_list = [reliability_scores.get(m.report_id, 0.4) for m in c_members]
            avg_cred = float(np.mean(cred_list)) if cred_list else 0.4
            support_w = avg_cred * len(c_members)

            rep_claim = c_members[0].claims[0].text if c_members[0].claims else c_members[0].full_body[:150]

            is_consensus = len(unique_authors) >= CONSENSUS_MIN_CONTRIBUTORS

            cluster = EvidenceCluster(
                cluster_id=len(clusters),
                representative_claim=rep_claim,
                representative_report_id=r_i.report_id,
                member_report_ids=member_ids,
                member_claims=all_claims,
                unique_authors=unique_authors,
                unique_authors_count=len(unique_authors),
                avg_credibility=round(avg_cred, 3),
                support_weight=round(support_w, 3),
                is_consensus=is_consensus,
                has_accepted_solution=has_accepted,
            )
            clusters.append(cluster)

        # Sort clusters by support weight
        clusters.sort(key=lambda c: c.support_weight, reverse=True)
        return clusters
