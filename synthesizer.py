"""synthesizer.py — builds the final evidence-backed answer."""

from dataclasses import dataclass, field
from typing import Optional
from config import CONFIDENCE_HIGH, CONFIDENCE_MEDIUM, MAX_ANSWER_DISPLAY_LENGTH
from intelligence_engine import IntelligenceReport, AnswerCluster
from so_client import SOAnswer
from profile_evaluator import ContributorScore


@dataclass
class Insight:
    insight_type: str
    summary: str
    evidence: str
    confidence: float
    confidence_label: str
    sources: list[dict]


@dataclass
class SynthesizedAnswer:
    query: str
    headline: str
    insights: list[Insight]
    overall_confidence: float
    overall_confidence_label: str
    questions_covered: list[str]
    total_voices: int
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "headline": self.headline,
            "overall_confidence": round(self.overall_confidence, 3),
            "overall_confidence_label": self.overall_confidence_label,
            "questions_covered": self.questions_covered,
            "total_voices": self.total_voices,
            "tags": self.tags,
            "insights": [
                {
                    "type": i.insight_type,
                    "summary": i.summary,
                    "evidence": i.evidence,
                    "confidence": round(i.confidence, 3),
                    "confidence_label": i.confidence_label,
                    "sources": i.sources,
                }
                for i in self.insights
            ],
        }


class Synthesizer:

    def synthesize(self, report: IntelligenceReport) -> SynthesizedAnswer:
        insights = []

        # 1. Accepted answers — highest trust signal on SO
        if report.accepted_answers:
            ins = self._accepted_insight(report.accepted_answers[:2])
            if ins: insights.append(ins)

        # 2. Consensus clusters
        for cluster in report.consensus_clusters[:2]:
            ins = self._consensus_insight(cluster)
            if ins: insights.append(ins)

        # 3. Expert contributors
        if report.expert_answers:
            ins = self._expert_insight(report.expert_answers[:3])
            if ins: insights.append(ins)

        # 4. Diverse opinions
        non_consensus = [c for c in report.diverse_opinions if not c.is_consensus][:3]
        for cluster in non_consensus:
            ins = self._diverse_insight(cluster)
            if ins: insights.append(ins)

        overall = sum(i.confidence for i in insights) / len(insights) if insights else 0.0

        # Collect tags from all answers
        all_tags = []
        for a, _ in report.expert_answers:
            all_tags.extend(a.question_tags)
        unique_tags = list(dict.fromkeys(all_tags))[:8]

        return SynthesizedAnswer(
            query=report.query,
            headline=self._headline(report, insights),
            insights=insights,
            overall_confidence=overall,
            overall_confidence_label=self._label(overall),
            questions_covered=report.questions_covered,
            total_voices=report.total_answers_analyzed,
            tags=unique_tags,
        )

    # ── Insight builders ──────────────────────────────────────────────────────

    def _accepted_insight(self, accepted):
        if not accepted: return None
        ans, score = accepted[0]
        confidence = min(score.credibility_score * 1.1, 1.0)
        summary = (
            f"✅ Accepted answer from {ans.author_name} "
            f"(rep: {ans.author_reputation:,}): "
            f'"{self._trunc(ans.body, 130)}"'
        )
        return Insight(
            insight_type="accepted",
            summary=summary,
            evidence=self._trunc(ans.body, MAX_ANSWER_DISPLAY_LENGTH),
            confidence=confidence,
            confidence_label=self._label(confidence),
            sources=self._sources(accepted[:2]),
        )

    def _consensus_insight(self, cluster: AnswerCluster):
        if not cluster.members: return None
        rep = cluster.representative_answer
        rep_s = cluster.representative_score
        voice_factor = min(cluster.unique_contributors / 5.0, 1.0)
        confidence = cluster.avg_credibility * 0.6 + voice_factor * 0.4
        summary = (
            f"{cluster.unique_contributors} contributors agree "
            f"(total ▲{cluster.total_votes:,} votes): "
            f'"{self._trunc(rep.body, 130)}"'
        )
        return Insight(
            insight_type="consensus",
            summary=summary,
            evidence=self._trunc(rep.body, MAX_ANSWER_DISPLAY_LENGTH),
            confidence=confidence,
            confidence_label=self._label(confidence),
            sources=self._sources(cluster.members[:4]),
        )

    def _expert_insight(self, experts):
        if not experts: return None
        ans, score = experts[0]
        avg_cred = sum(s.credibility_score for _, s in experts) / len(experts)
        names = ", ".join(f"{s.author_name} ({s.tier})" for _, s in experts[:3])
        summary = (
            f"Top-credibility contributors ({names}): "
            f'"{self._trunc(ans.body, 130)}"'
        )
        return Insight(
            insight_type="expert",
            summary=summary,
            evidence=self._trunc(ans.body, MAX_ANSWER_DISPLAY_LENGTH),
            confidence=avg_cred,
            confidence_label=self._label(avg_cred),
            sources=self._sources(experts[:3]),
        )

    def _diverse_insight(self, cluster: AnswerCluster):
        if not cluster.members: return None
        rep = cluster.representative_answer
        confidence = cluster.avg_credibility * 0.75
        summary = (
            f'Alternative approach from {rep.author_name}: '
            f'"{self._trunc(rep.body, 130)}"'
        )
        return Insight(
            insight_type="diverse",
            summary=summary,
            evidence=self._trunc(rep.body, MAX_ANSWER_DISPLAY_LENGTH),
            confidence=confidence,
            confidence_label=self._label(confidence),
            sources=self._sources(cluster.members[:2]),
        )

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _headline(self, report, insights):
        acc = [i for i in insights if i.insight_type == "accepted"]
        con = [i for i in insights if i.insight_type == "consensus"]
        exp = [i for i in insights if i.insight_type == "expert"]
        if acc and report.accepted_answers:
            return f"Accepted SO answer for '{report.query}': {self._trunc(report.accepted_answers[0][0].body, 220)}"
        if con and report.consensus_clusters:
            return f"Community consensus for '{report.query}': {self._trunc(report.consensus_clusters[0].representative_answer.body, 220)}"
        if exp and report.expert_answers:
            return f"Expert answer for '{report.query}': {self._trunc(report.expert_answers[0][0].body, 220)}"
        if report.all_clusters:
            return f"Top answer for '{report.query}': {self._trunc(report.all_clusters[0].representative_answer.body, 220)}"
        return f"No strong answer found for '{report.query}'."

    @staticmethod
    def _sources(members):
        sources = []
        for ans, score in members:
            sources.append({
                "author": ans.author_name,
                "credibility_score": round(score.credibility_score, 3),
                "tier": score.tier,
                "score": ans.score,
                "reputation": ans.author_reputation,
                "gold_badges": ans.author_gold_badges,
                "is_accepted": ans.is_accepted,
                "url": ans.question_url,
                "question": ans.question_title,
                "tags": ans.question_tags,
            })
        return sources

    @staticmethod
    def _trunc(text, length):
        text = text.replace("\n", " ").strip()
        return (text[:length] + "…") if len(text) > length else text

    @staticmethod
    def _label(score):
        if score >= CONFIDENCE_HIGH: return "High"
        if score >= CONFIDENCE_MEDIUM: return "Medium"
        return "Low"
