"""
intelligence_engine.py — clusters answers and generates community intelligence.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import CONSENSUS_MIN_CONTRIBUTORS, SIMILARITY_THRESHOLD
from so_client import SOAnswer
from profile_evaluator import ContributorScore


@dataclass
class AnswerCluster:
    cluster_id: int
    representative_answer: SOAnswer
    representative_score: ContributorScore
    members: list[tuple[SOAnswer, ContributorScore]] = field(default_factory=list)
    avg_credibility: float = 0.0
    total_votes: int = 0
    unique_contributors: int = 0
    has_accepted: bool = False
    is_consensus: bool = False


@dataclass
class IntelligenceReport:
    query: str
    total_answers_analyzed: int
    questions_covered: list[str]
    consensus_clusters: list[AnswerCluster]
    expert_answers: list[tuple[SOAnswer, ContributorScore]]
    diverse_opinions: list[AnswerCluster]
    accepted_answers: list[tuple[SOAnswer, ContributorScore]]
    all_clusters: list[AnswerCluster] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


class IntelligenceEngine:

    def analyze(
        self,
        query: str,
        evaluated: list[tuple[SOAnswer, ContributorScore]],
        questions: list[str],
        errors: list[str],
    ) -> IntelligenceReport:

        if not evaluated:
            return IntelligenceReport(
                query=query, total_answers_analyzed=0,
                questions_covered=questions, consensus_clusters=[],
                expert_answers=[], diverse_opinions=[],
                accepted_answers=[], errors=errors + ["No answers collected."],
            )

        clusters = self._cluster(evaluated)
        for c in clusters:
            c.is_consensus = c.unique_contributors >= CONSENSUS_MIN_CONTRIBUTORS

        experts   = self._top_experts(evaluated, top_n=5)
        diverse   = clusters[:5]
        accepted  = [(a, s) for a, s in evaluated if a.is_accepted]

        return IntelligenceReport(
            query=query,
            total_answers_analyzed=len(evaluated),
            questions_covered=questions,
            consensus_clusters=[c for c in clusters if c.is_consensus],
            expert_answers=experts,
            diverse_opinions=diverse,
            accepted_answers=accepted[:3],
            all_clusters=clusters,
            errors=errors,
        )

    def _cluster(self, evaluated):
        texts = [a.body for a, _ in evaluated]
        try:
            vec = TfidfVectorizer(stop_words="english", max_features=3000, ngram_range=(1, 2))
            mat = vec.fit_transform(texts)
            sim = cosine_similarity(mat)
        except Exception:
            return self._trivial(evaluated)

        assigned = [False] * len(evaluated)
        clusters = []
        for i, (a_i, s_i) in enumerate(evaluated):
            if assigned[i]: continue
            c = AnswerCluster(cluster_id=len(clusters), representative_answer=a_i, representative_score=s_i, members=[(a_i, s_i)])
            assigned[i] = True
            for j, (a_j, s_j) in enumerate(evaluated):
                if assigned[j] or i == j: continue
                if sim[i, j] >= SIMILARITY_THRESHOLD:
                    c.members.append((a_j, s_j))
                    assigned[j] = True
            self._stats(c)
            clusters.append(c)

        clusters.sort(key=lambda c: c.avg_credibility * len(c.members), reverse=True)
        return clusters

    def _trivial(self, evaluated):
        clusters = []
        for i, (a, s) in enumerate(evaluated):
            c = AnswerCluster(cluster_id=i, representative_answer=a, representative_score=s, members=[(a, s)])
            self._stats(c)
            clusters.append(c)
        return clusters

    @staticmethod
    def _stats(c: AnswerCluster):
        if not c.members: return
        c.avg_credibility    = sum(s.credibility_score for _, s in c.members) / len(c.members)
        c.total_votes        = sum(a.score for a, _ in c.members)
        c.unique_contributors = len({a.author_name for a, _ in c.members})
        c.has_accepted       = any(a.is_accepted for a, _ in c.members)

    @staticmethod
    def _top_experts(evaluated, top_n):
        seen = set()
        result = []
        for a, s in sorted(evaluated, key=lambda x: x[1].credibility_score, reverse=True):
            if a.author_name not in seen:
                result.append((a, s))
                seen.add(a.author_name)
            if len(result) >= top_n: break
        return result
