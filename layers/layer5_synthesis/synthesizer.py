"""
synthesizer.py — Layer 5: Evidence-Grounded LLM Synthesizer.
Orchestrates prompt generation to Gemini and algorithmic fallback, grounded by Layer 3 evidence.
"""

from typing import Dict, Any, Optional, List
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from gemini_synthesizer import GeminiSynthesizer
from github_synthesizer import GHSynthesizer
from intelligence_engine import IntelligenceEngine, IntelligenceReport
from layers.layer3_community_core.core_pipeline import CommunityIntelligenceCoreResult
from .answer_formatter import AnswerFormatter
from layers.layer2_routing.router import RoutingDecision


class Layer5Synthesizer:
    """Layer 5: LLM Synthesis and Response Generator."""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key
        self.gemini_so_synth = GeminiSynthesizer(api_key=api_key)
        self.gh_synth = GHSynthesizer(api_key=api_key)
        self.formatter = AnswerFormatter()

    def synthesize(
        self,
        core_result: CommunityIntelligenceCoreResult,
        routing_decision: RoutingDecision,
    ) -> Dict[str, Any]:
        """Synthesize structured community evidence into the final visual response."""

        # 1. Adapt core_result to existing legacy dashboard structure for visual components
        intelligence_engine = IntelligenceEngine()
        report = intelligence_engine.analyze(
            query=core_result.query,
            evaluated=core_result.so_evaluated,
            questions=core_result.retrieval.question_urls,
            errors=core_result.retrieval.errors,
        )

        # 2. Feed all Layer 3 analytical evidence and Layer 2 metadata into synthesis
        if core_result.so_evaluated:
            base_synthesis = self.gemini_so_synth.synthesize(
                query=core_result.query,
                report=report,
                evaluated=core_result.so_evaluated,
            )
        elif core_result.gh_evaluated:
            from github_client import GHSearchResult
            gh_res = GHSearchResult(
                comments=core_result.retrieval.gh_comments,
                total_issues_scraped=len(core_result.retrieval.issue_urls),
                issue_urls=core_result.retrieval.issue_urls,
                errors=core_result.retrieval.errors,
            )
            base_synthesis = self.gh_synth.synthesize(
                query=core_result.query,
                result=gh_res,
                evaluated=core_result.gh_evaluated,
            )
        else:
            base_synthesis = self.gemini_so_synth._empty_payload(core_result.query)

        # 3. Generate or refine a comprehensive evidence-grounded executive summary on top
        if not base_synthesis.get("off_topic"):
            comprehensive_summary = self._generate_top_summary(
                core_result=core_result,
                routing_decision=routing_decision,
                base_verdict=base_synthesis.get("executive_verdict", {}),
            )
            if "executive_verdict" not in base_synthesis:
                base_synthesis["executive_verdict"] = {}
            base_synthesis["executive_verdict"]["verdict_summary"] = comprehensive_summary
            base_synthesis["summary"] = comprehensive_summary

        # 4. Apply Answer Formatter (adds citations, supported claims, caveats, contradictions, provenance graph)
        formatted_response = self.formatter.format_community_response(
            core_result=core_result,
            routing_decision=routing_decision,
            synthesized_data=base_synthesis,
        )

        return formatted_response

    def _generate_top_summary(
        self,
        core_result: CommunityIntelligenceCoreResult,
        routing_decision: RoutingDecision,
        base_verdict: Dict[str, Any],
    ) -> str:
        """Constructs an information-dense top executive summary feeding from all layers."""
        # If Gemini already produced a high quality detailed summary, combine with analytical signals
        existing_summary = base_verdict.get("verdict_summary", "")

        # Extract dominant claims
        top_claims = [c.representative_claim for c in core_result.inference.clusters[:2] if c.representative_claim]
        claims_str = " Key consensus solution: " + "; ".join(top_claims) if top_claims else ""

        # Extract author diversity & confidence
        author_stat = f"{core_result.independence.unique_authors_count} independent contributors"
        conf_level = core_result.uncertainty.confidence_level

        if existing_summary and len(existing_summary) > 60:
            return existing_summary

        # Construct algorithmic comprehensive summary if LLM key wasn't active
        rec = base_verdict.get("primary_recommendation", "the standard community approach")
        summary = (
            f"Based on analysis of {len(core_result.reports)} peer-reviewed community posts from {author_stat} "
            f"across {len(core_result.retrieval.question_urls or core_result.retrieval.issue_urls)} discussions, "
            f"the recommended solution is to use {rec}.{claims_str} "
            f"Overall confidence is evaluated as {conf_level} ({int(core_result.uncertainty.overall_confidence_score * 100)}%)."
        )
        return summary

