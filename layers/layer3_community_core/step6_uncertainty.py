"""
step6_uncertainty.py — Layer 3 Step 6: Uncertainty and Abstention Handling.
Calibrates aggregate confidence, detects contradictions/disagreements, and triggers abstention if evidence is insufficient.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from .step2_claim_modeling import ContributorReport
from .step3_independence import IndependenceAnalysis
from .step5_inference import CollectiveInferenceResult, EvidenceCluster


@dataclass
class UncertaintyEvaluation:
    overall_confidence_score: float  # 0.0 - 1.0
    confidence_level: str  # "High", "Moderate", "Low"
    should_abstain: bool
    abstention_reason: Optional[str]
    contradictions_detected: List[Dict[str, Any]] = field(default_factory=list)
    uncertainty_factors: List[str] = field(default_factory=list)
    caveats: List[str] = field(default_factory=list)


class UncertaintyAbstentionHandler:
    """Step 6: Handle uncertainty, detect conflicting claims, and decide on system abstention."""

    def evaluate(
        self,
        query: str,
        reports: List[ContributorReport],
        independence: IndependenceAnalysis,
        inference: CollectiveInferenceResult,
        reliability_scores: Dict[str, float],
    ) -> UncertaintyEvaluation:
        # Case 1: No reports collected
        if not reports:
            return UncertaintyEvaluation(
                overall_confidence_score=0.0,
                confidence_level="Low",
                should_abstain=True,
                abstention_reason="No community discussions or answers found for this technical query.",
                contradictions_detected=[],
                uncertainty_factors=["Zero community sources available"],
                caveats=["The query may be novel, overly narrow, or non-technical."],
            )

        factors = []
        caveats = []
        contradictions = []

        # Check independence
        if not independence.is_diverse:
            factors.append("Low author diversity (single or heavily skewed contributor base)")

        # Check consensus
        if not inference.consensus_clusters:
            factors.append("No multi-author consensus cluster detected (divergent solutions)")

        # Detect contradictions between top clusters
        if len(inference.clusters) >= 2:
            c1 = inference.clusters[0]
            c2 = inference.clusters[1]
            if c1.support_weight > 0 and c2.support_weight > 0:
                # If the two top clusters have close support weights, there is significant debate
                ratio = min(c1.support_weight, c2.support_weight) / max(c1.support_weight, c2.support_weight)
                if ratio > 0.65:
                    contradictions.append({
                        "type": "Competing Approaches",
                        "description": f"Community is split between Approach A ('{c1.representative_claim[:80]}...') and Approach B ('{c2.representative_claim[:80]}...')",
                        "cluster_a_support": c1.support_weight,
                        "cluster_b_support": c2.support_weight,
                    })
                    factors.append("Strong competing technical paradigms present in community responses")

        # Compute calibrated confidence score
        avg_cred = float(sum(reliability_scores.values()) / len(reliability_scores)) if reliability_scores else 0.3
        consensus_boost = 0.25 if inference.consensus_clusters else 0.0
        diversity_boost = 0.15 if independence.is_diverse else 0.0
        accepted_boost = 0.10 if any(r.is_accepted_or_resolution for r in reports) else 0.0

        raw_conf = (avg_cred * 0.5) + consensus_boost + diversity_boost + accepted_boost
        conf_score = round(min(1.0, max(0.0, raw_conf)), 2)

        if conf_score >= 0.70:
            level = "High"
        elif conf_score >= 0.45:
            level = "Moderate"
        else:
            level = "Low"

        # Abstention decision
        should_abstain = False
        abstention_reason = None

        if len(reports) < 2 and avg_cred < 0.35:
            should_abstain = True
            abstention_reason = "Community evidence is too sparse and low-credibility to guarantee reliable technical advice."
        elif len(reports) == 0:
            should_abstain = True
            abstention_reason = "No data retrieved."

        # Generate caveats
        if factors:
            caveats.extend(factors)
        if not any(r.is_accepted_or_resolution for r in reports):
            caveats.append("None of the collected community answers were marked as accepted solutions by question authors.")

        return UncertaintyEvaluation(
            overall_confidence_score=conf_score,
            confidence_level=level,
            should_abstain=should_abstain,
            abstention_reason=abstention_reason,
            contradictions_detected=contradictions,
            uncertainty_factors=factors,
            caveats=caveats,
        )
