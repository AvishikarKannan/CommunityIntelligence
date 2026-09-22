"""
answer_formatter.py — Layer 5: Structured Evidence & Answer Formatter.
Transforms synthesized data and community analytical outputs into the final evidence-grounded answer:
  - citations
  - supported claims
  - caveats
  - contradictions
  - visual dashboard payloads (decision flowchart, matrix, code blueprints, credibility radar)
"""

from typing import Dict, Any, List, Optional
from layers.layer3_community_core.core_pipeline import CommunityIntelligenceCoreResult
from layers.layer2_routing.router import RoutingDecision


class AnswerFormatter:
    """Layer 5: Answer Formatter producing citation-rich, evidence-grounded responses."""

    def format_community_response(
        self,
        core_result: CommunityIntelligenceCoreResult,
        routing_decision: RoutingDecision,
        synthesized_data: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Format full evidence-grounded answer containing citations, claims, caveats, and contradictions."""

        # 1. Build Citation List
        citations: List[Dict[str, Any]] = []
        for i, report in enumerate(core_result.reports[:10]):
            cred_score = core_result.reliability_scores.get(report.report_id, 0.4)
            tier = "Expert" if cred_score >= 0.75 else "Trusted" if cred_score >= 0.55 else "Regular" if cred_score >= 0.35 else "Novice"
            citations.append({
                "citation_id": f"[{i+1}]",
                "source_title": report.source_title,
                "url": report.source_url,
                "platform": report.platform,
                "author": report.author_name or "Anonymous",
                "author_tier": tier,
                "credibility_score": round(cred_score, 2),
                "is_accepted_or_resolution": report.is_accepted_or_resolution,
            })

        # 2. Extract Supported Claims
        supported_claims: List[Dict[str, Any]] = []
        for cluster in core_result.inference.clusters[:4]:
            supported_claims.append({
                "claim": cluster.representative_claim,
                "support_weight": cluster.support_weight,
                "contributor_count": cluster.unique_authors_count,
                "is_consensus": cluster.is_consensus,
                "has_accepted_solution": cluster.has_accepted_solution,
                "supporting_reports": cluster.member_report_ids,
            })

        # 3. Assemble Contradictions & Caveats
        contradictions = core_result.uncertainty.contradictions_detected
        caveats = core_result.uncertainty.caveats

        # 4. Integrate with Synthesized Dashboard Payloads
        output = dict(synthesized_data)

        output["routing_metadata"] = {
            "routed_to": routing_decision.target_pipeline,
            "escalation_reason": routing_decision.reason,
            "intent": routing_decision.understanding.intent,
            "domain": routing_decision.understanding.domain,
            "entity_types": routing_decision.understanding.entity_types,
            "detected_entities": routing_decision.understanding.detected_entities,
            "routing_confidence": routing_decision.routing_confidence,
        }

        output["evidence_and_citations"] = {
            "citations": citations,
            "supported_claims": supported_claims,
            "contradictions": contradictions,
            "caveats": caveats,
            "source_independence": {
                "unique_authors_count": core_result.independence.unique_authors_count,
                "independence_ratio": core_result.independence.independence_ratio,
                "is_diverse": core_result.independence.is_diverse,
                "notes": core_result.independence.notes,
            },
            "uncertainty_metrics": {
                "confidence_score": core_result.uncertainty.overall_confidence_score,
                "confidence_level": core_result.uncertainty.confidence_level,
                "should_abstain": core_result.uncertainty.should_abstain,
                "abstention_reason": core_result.uncertainty.abstention_reason,
            },
            "provenance_graph": core_result.provenance_graph.to_dict(),
        }

        return output
