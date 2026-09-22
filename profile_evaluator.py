"""
profile_evaluator.py — scores Stack Overflow contributor credibility.

Signals used:
  - Answer score (upvotes)        35% — direct peer validation of this answer
  - Reputation                    25% — lifetime community trust score
  - Accepted answer               15% — asker confirmed this solved their problem
  - Gold badges                   10% — deep domain expertise marker
  - Total answers given           10% — experience breadth
  - Silver badges                  5% — secondary expertise signal
"""

import math
from dataclasses import dataclass
from config import (
    PROFILE_WEIGHTS,
    REPUTATION_SATURATION,
    ANSWER_SCORE_SATURATION,
    BADGE_SATURATION,
    USER_ANSWERS_SATURATION,
)
from so_client import SOAnswer


@dataclass
class ContributorScore:
    author_name: str
    answer_id: int

    # Raw signals
    answer_score: int
    reputation: int
    is_accepted: bool
    gold_badges: int
    silver_badges: int
    author_answer_count: int

    # Normalized components (0–1)
    score_component: float
    reputation_component: float
    accepted_component: float
    gold_component: float
    silver_component: float
    answers_component: float

    # Final
    credibility_score: float
    tier: str   # Expert | Trusted | Regular | Novice

    def as_dict(self) -> dict:
        return {
            "author": self.author_name,
            "credibility_score": round(self.credibility_score, 3),
            "tier": self.tier,
            "signals": {
                "answer_score": self.answer_score,
                "reputation": self.reputation,
                "is_accepted": self.is_accepted,
                "gold_badges": self.gold_badges,
                "silver_badges": self.silver_badges,
                "total_answers": self.author_answer_count,
            },
        }


class ProfileEvaluator:

    def evaluate(self, answers: list[SOAnswer]) -> list[tuple[SOAnswer, ContributorScore]]:
        max_score = max((a.score for a in answers), default=1) or 1
        results = [(a, self._score(a, max_score)) for a in answers]
        results.sort(key=lambda x: x[1].credibility_score, reverse=True)
        return results

    def _score(self, answer: SOAnswer, max_score: int) -> ContributorScore:
        w = PROFILE_WEIGHTS

        score_c    = self._log_norm(answer.score,                ANSWER_SCORE_SATURATION)
        rep_c      = self._log_norm(answer.author_reputation,    REPUTATION_SATURATION)
        accepted_c = 1.0 if answer.is_accepted else 0.0
        gold_c     = self._log_norm(answer.author_gold_badges,   BADGE_SATURATION)
        silver_c   = self._log_norm(answer.author_silver_badges, BADGE_SATURATION)
        answers_c  = self._log_norm(answer.author_answer_count,  USER_ANSWERS_SATURATION)

        credibility = (
            w["answer_score"]  * score_c
            + w["reputation"]  * rep_c
            + w["is_accepted"] * accepted_c
            + w["gold_badges"] * gold_c
            + w["silver_badges"] * silver_c
            + w["answer_count"] * answers_c
        )
        credibility = max(0.0, min(1.0, credibility))

        return ContributorScore(
            author_name=answer.author_name,
            answer_id=answer.answer_id,
            answer_score=answer.score,
            reputation=answer.author_reputation,
            is_accepted=answer.is_accepted,
            gold_badges=answer.author_gold_badges,
            silver_badges=answer.author_silver_badges,
            author_answer_count=answer.author_answer_count,
            score_component=score_c,
            reputation_component=rep_c,
            accepted_component=accepted_c,
            gold_component=gold_c,
            silver_component=silver_c,
            answers_component=answers_c,
            credibility_score=credibility,
            tier=self._tier(credibility),
        )

    @staticmethod
    def _log_norm(value: float, saturation: float) -> float:
        if value <= 0 or saturation <= 0:
            return 0.0
        return math.log1p(value) / math.log1p(saturation)

    @staticmethod
    def _tier(score: float) -> str:
        if score >= 0.65: return "Expert"
        if score >= 0.45: return "Trusted"
        if score >= 0.25: return "Regular"
        return "Novice"
