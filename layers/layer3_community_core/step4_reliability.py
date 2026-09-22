"""
step4_reliability.py — Layer 3 Step 4: Reliability Signal Evaluation.
Applies mathematical credibility scoring ($S_{cred}$) across SO and GitHub signals.
"""

from typing import List, Tuple, Dict, Any
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from profile_evaluator import ProfileEvaluator, ContributorScore
from github_evaluator import GHProfileEvaluator, GHContributorScore
from so_client import SOAnswer
from github_client import GHComment
from .step2_claim_modeling import ContributorReport


class ReliabilitySignalEvaluator:
    """Step 4: Evaluates multi-signal log-normalized credibility scores ($S_{cred}$) for contributors."""

    def __init__(self):
        self.so_evaluator = ProfileEvaluator()
        self.gh_evaluator = GHProfileEvaluator()

    def evaluate_so(self, answers: List[SOAnswer]) -> List[Tuple[SOAnswer, ContributorScore]]:
        if not answers:
            return []
        return self.so_evaluator.evaluate(answers)

    def evaluate_gh(self, comments: List[GHComment]) -> List[Tuple[GHComment, GHContributorScore]]:
        if not comments:
            return []
        return self.gh_evaluator.evaluate(comments)

    def attach_reliability_to_reports(
        self,
        reports: List[ContributorReport],
        so_evaluated: List[Tuple[SOAnswer, ContributorScore]],
        gh_evaluated: List[Tuple[GHComment, GHContributorScore]],
    ) -> Dict[str, float]:
        """Compute report reliability lookup dictionary."""
        scores: Dict[str, float] = {}

        so_map = {f"so_{a.answer_id}": s.credibility_score for a, s in so_evaluated}
        gh_map = {f"gh_{c.comment_id}": s.credibility_score for c, s in gh_evaluated}

        for r in reports:
            if r.platform == "stackoverflow":
                scores[r.report_id] = so_map.get(r.report_id, 0.4)
            elif r.platform == "github":
                scores[r.report_id] = gh_map.get(r.report_id, 0.4)
            else:
                scores[r.report_id] = 0.3

            # Also update atomic claim confidence with the author's credibility score
            for cl in r.claims:
                cl.confidence = scores[r.report_id]

        return scores
