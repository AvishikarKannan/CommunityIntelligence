"""
core_pipeline.py — Layer 3: Community Intelligence Core Orchestrator.
Executes the explicit 6-step analytical process:
  1. Retrieve community data
  2. Model claim/report structures
  3. Verify source independence
  4. Evaluate reliability signals
  5. Perform collective evidence inference
  6. Handle uncertainty & abstention
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from .step1_retrieval import CommunityDataRetriever, RetrievedCommunityData
from .step2_claim_modeling import ClaimReportModeler, ContributorReport, AtomicClaim
from .step3_independence import SourceIndependenceVerifier, IndependenceAnalysis
from .step4_reliability import ReliabilitySignalEvaluator
from .step5_inference import CollectiveEvidenceInferenceEngine, CollectiveInferenceResult
from .step6_uncertainty import UncertaintyAbstentionHandler, UncertaintyEvaluation
from layers.layer4_data_knowledge.provenance_graph import ProvenanceGraph
from layers.layer4_data_knowledge.repository import DataKnowledgeRepository


@dataclass
class CommunityIntelligenceCoreResult:
    query: str
    retrieval: RetrievedCommunityData
    reports: List[ContributorReport]
    independence: IndependenceAnalysis
    reliability_scores: Dict[str, float]
    inference: CollectiveInferenceResult
    uncertainty: UncertaintyEvaluation
    provenance_graph: ProvenanceGraph
    so_evaluated: list = field(default_factory=list)
    gh_evaluated: list = field(default_factory=list)


class CommunityIntelligenceCore:
    """Layer 3: Community Intelligence Core Orchestrator executing the 6-step analytical process."""

    def __init__(
        self,
        repository: Optional[DataKnowledgeRepository] = None,
    ):
        self.repository = repository or DataKnowledgeRepository()
        self.retriever = CommunityDataRetriever()
        self.claim_modeler = ClaimReportModeler()
        self.independence_verifier = SourceIndependenceVerifier()
        self.reliability_evaluator = ReliabilitySignalEvaluator()
        self.inference_engine = CollectiveEvidenceInferenceEngine()
        self.uncertainty_handler = UncertaintyAbstentionHandler()

    def execute(
        self,
        query: str,
        platforms: Optional[List[str]] = None,
        gh_token: Optional[str] = None,
    ) -> CommunityIntelligenceCoreResult:
        """Execute full 6-step Community Intelligence Core process."""

        # Step 1: Retrieval
        retrieval = self.retriever.retrieve(query=query, platforms=platforms, gh_token=gh_token)

        # Step 2: Claim & Report Modeling
        reports = self.claim_modeler.model_reports(
            so_answers=retrieval.so_answers,
            gh_comments=retrieval.gh_comments,
        )

        # Step 3: Source Independence Verification
        independence = self.independence_verifier.verify_independence(reports)

        # Step 4: Reliability Signal Evaluation
        so_evaluated = self.reliability_evaluator.evaluate_so(retrieval.so_answers)
        gh_evaluated = self.reliability_evaluator.evaluate_gh(retrieval.gh_comments)
        reliability_scores = self.reliability_evaluator.attach_reliability_to_reports(
            reports=reports,
            so_evaluated=so_evaluated,
            gh_evaluated=gh_evaluated,
        )

        # Step 5: Collective Evidence Inference
        inference = self.inference_engine.infer_consensus(
            reports=reports,
            reliability_scores=reliability_scores,
        )

        # Step 6: Uncertainty & Abstention Handling
        uncertainty = self.uncertainty_handler.evaluate(
            query=query,
            reports=reports,
            independence=independence,
            inference=inference,
            reliability_scores=reliability_scores,
        )

        # Build Provenance Graph (Layer 4 integration)
        graph = ProvenanceGraph()
        q_node = graph.add_node(f"query_{query[:20]}", "query", query)

        for report in reports:
            # Source post node
            s_node = graph.add_node(
                report.report_id,
                "source",
                report.source_title or report.source_url,
                {
                    "url": report.source_url,
                    "platform": report.platform,
                    "is_accepted": report.is_accepted_or_resolution,
                    "raw_score": report.raw_score,
                },
            )
            # Author node
            if report.author_name:
                a_id = f"author_{report.platform}_{report.author_name}"
                graph.add_node(
                    a_id,
                    "author",
                    report.author_name,
                    {"credibility": reliability_scores.get(report.report_id, 0.4)},
                )
                graph.add_edge(a_id, s_node.id, "PRODUCED_BY", weight=reliability_scores.get(report.report_id, 0.4))

            # Atomic claims
            for claim in report.claims:
                c_node = graph.add_node(
                    claim.claim_id,
                    "claim",
                    claim.text,
                    {"type": claim.claim_type, "confidence": claim.confidence},
                )
                graph.add_edge(s_node.id, c_node.id, "SUPPORTS", weight=claim.confidence)

        # Store in Layer 4 repository
        self.repository.store(
            query=query,
            raw_so_answers=[{"body": a.body, "score": a.score} for a in retrieval.so_answers],
            raw_gh_comments=[{"body": c.body, "score": c.score} for c in retrieval.gh_comments],
            extracted_claims=[{"id": cl.claim_id, "text": cl.text, "type": cl.claim_type} for r in reports for cl in r.claims],
            metadata={"confidence": uncertainty.overall_confidence_score, "level": uncertainty.confidence_level},
        )

        return CommunityIntelligenceCoreResult(
            query=query,
            retrieval=retrieval,
            reports=reports,
            independence=independence,
            reliability_scores=reliability_scores,
            inference=inference,
            uncertainty=uncertainty,
            provenance_graph=graph,
            so_evaluated=so_evaluated,
            gh_evaluated=gh_evaluated,
        )
