"""
routes.py — Layer 1: User Interface Layer Routes.
Wired to execute the 5-layer pipeline:
  Layer 1 (UI/API) -> Layer 2 (Routing) -> Layer 3 (CI Core) -> Layer 4 (Data/Provenance) -> Layer 5 (Synthesis)
"""

from fastapi import APIRouter, HTTPException
from typing import Dict, Any

from .schemas import UnifiedQueryRequest
from layers.layer2_routing.router import QueryRouter
from layers.layer2_routing.standard_pipeline import StandardPipeline
from layers.layer3_community_core.core_pipeline import CommunityIntelligenceCore
from layers.layer4_data_knowledge.repository import DataKnowledgeRepository
from layers.layer5_synthesis.synthesizer import Layer5Synthesizer

router = APIRouter(prefix="/api/v2", tags=["Layered Architecture API"])

# Shared singleton components
global_repo = DataKnowledgeRepository()
query_router = QueryRouter()
ci_core = CommunityIntelligenceCore(repository=global_repo)


@router.post("/query")
async def process_query(req: UnifiedQueryRequest) -> Dict[str, Any]:
    """
    Unified 5-Layer Community Intelligence Endpoint:
    1. Layer 1 receives natural language query
    2. Layer 2 extracts intent/domain and decides escalation routing
    3. If routed to CI: Layer 3 executes the 6-step analytical process
       If not: Layer 2 standard baseline pipeline executes
    4. Layer 4 stores raw data & builds claim-source provenance graph
    5. Layer 5 formats answer with citations, supported claims, caveats, contradictions, and visual dashboards
    """
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    try:
        # ── Layer 2: Query Understanding & Routing ─────────────────────────────
        routing_decision = query_router.route(req.query)

        # Allow explicit override if forced
        if req.force_escalation is not None:
            routing_decision.escalate_to_community_core = req.force_escalation
            routing_decision.target_pipeline = (
                "community_intelligence_core" if req.force_escalation else "standard_rag_pipeline"
            )

        # ── Branch 1: Routed to Standard RAG / General LLM ─────────────────────
        if not routing_decision.escalate_to_community_core:
            standard_pipeline = StandardPipeline(api_key=req.api_key)
            result = standard_pipeline.run(req.query, routing_decision.understanding)
            result["routing_metadata"] = {
                "routed_to": routing_decision.target_pipeline,
                "escalation_reason": routing_decision.reason,
                "intent": routing_decision.understanding.intent,
                "domain": routing_decision.understanding.domain,
                "entity_types": routing_decision.understanding.entity_types,
                "detected_entities": routing_decision.understanding.detected_entities,
                "routing_confidence": routing_decision.routing_confidence,
            }
            return result

        # ── Branch 2: Escalated to Layer 3 Community Intelligence Core ────────
        core_result = ci_core.execute(
            query=req.query,
            platforms=req.platforms,
            gh_token=req.gh_token,
        )

        # ── Layer 5: LLM Synthesis & Response Formatter ────────────────────────
        synthesizer = Layer5Synthesizer(api_key=req.api_key)
        formatted_answer = synthesizer.synthesize(
            core_result=core_result,
            routing_decision=routing_decision,
        )

        return formatted_answer

    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
