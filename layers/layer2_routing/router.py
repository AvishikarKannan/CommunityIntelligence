"""
router.py — Layer 2: Query Router.
Decides whether community intelligence escalation is necessary based on intent, domain, entity type, and technical signals.
"""

from dataclasses import dataclass
from typing import Dict, Any, Optional
from .query_understanding import QueryUnderstandingEngine, QueryUnderstandingResult


@dataclass
class RoutingDecision:
    escalate_to_community_core: bool
    reason: str
    target_pipeline: str  # "community_intelligence_core" or "standard_rag_pipeline"
    understanding: QueryUnderstandingResult
    routing_confidence: float


class QueryRouter:
    """Layer 2: Router checking if community intelligence escalation is necessary."""

    def __init__(self, understanding_engine: Optional[QueryUnderstandingEngine] = None):
        self.understanding_engine = understanding_engine or QueryUnderstandingEngine()

    def route(self, query: str, context: Optional[Dict[str, Any]] = None) -> RoutingDecision:
        understanding = self.understanding_engine.analyze(query, context)

        # Decision heuristics
        # 1. Non-technical queries -> Standard pipeline
        if not understanding.is_technical:
            return RoutingDecision(
                escalate_to_community_core=False,
                reason="Query identified as non-technical/general conversation; community CQA consensus not required.",
                target_pipeline="standard_rag_pipeline",
                understanding=understanding,
                routing_confidence=0.95,
            )

        # 2. Troubleshooting / Error intents or known technical domains -> Escalate to CI
        if understanding.intent in ["Troubleshooting / Error", "Syntax / API Usage", "Architecture / Design"]:
            return RoutingDecision(
                escalate_to_community_core=True,
                reason=f"Technical query with intent '{understanding.intent}' and domain '{understanding.domain}' benefits from multi-contributor community verification.",
                target_pipeline="community_intelligence_core",
                understanding=understanding,
                routing_confidence=0.90,
            )

        # 3. Specific entities detected (Exceptions, CLI commands)
        if understanding.entity_types:
            return RoutingDecision(
                escalate_to_community_core=True,
                reason=f"Detected technical entities ({', '.join(understanding.entity_types)}) requiring peer-reviewed community solutions.",
                target_pipeline="community_intelligence_core",
                understanding=understanding,
                routing_confidence=0.88,
            )

        # Default for general developer questions
        return RoutingDecision(
            escalate_to_community_core=True,
            reason="Developer knowledge query escalated to Community Intelligence Core for consensus analysis.",
            target_pipeline="community_intelligence_core",
            understanding=understanding,
            routing_confidence=0.80,
        )
