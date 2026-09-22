"""
schemas.py — Layer 1: Request & Response Schemas.
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class UnifiedQueryRequest(BaseModel):
    query: str
    platforms: Optional[List[str]] = Field(default=["so", "github"], description="Platforms to query: 'so', 'github'")
    api_key: Optional[str] = Field(default=None, description="Gemini API Key")
    gh_token: Optional[str] = Field(default=None, description="GitHub Personal Access Token")
    force_escalation: Optional[bool] = Field(default=None, description="Force community intelligence core execution")


class RoutingInfo(BaseModel):
    routed_to: str
    escalation_reason: str
    intent: str
    domain: str
    entity_types: List[str]
    detected_entities: List[str]
    routing_confidence: float


class Citation(BaseModel):
    citation_id: str
    source_title: str
    url: str
    platform: str
    author: str
    author_tier: str
    credibility_score: float
    is_accepted_or_resolution: bool


class SupportedClaim(BaseModel):
    claim: str
    support_weight: float
    contributor_count: int
    is_consensus: bool
    has_accepted_solution: bool
    supporting_reports: List[str]


class UnifiedQueryResponse(BaseModel):
    query: str
    routing_metadata: RoutingInfo
    summary: Optional[str] = None
    executive_verdict: Dict[str, Any]
    decision_flowchart: Optional[List[Any]] = []
    solution_matrix: Optional[List[Any]] = []
    code_blueprints: Optional[List[Any]] = []
    credibility_radar: Optional[Dict[str, Any]] = {}
    pitfalls_and_antipatterns: Optional[List[Any]] = []
    evidence_and_citations: Optional[Dict[str, Any]] = None
    source: Optional[str] = None
