"""
github_evaluator.py
-------------------
Scores GitHub issue comments by contributor credibility.
Mirrors profile_evaluator.py but uses GitHub-specific signals.
"""

import math
from dataclasses import dataclass
from github_client import GHComment
from config import (
    GH_PROFILE_WEIGHTS,
    GH_FOLLOWERS_SATURATION,
    GH_REPOS_SATURATION,
    GH_ACCOUNT_AGE_SATURATION,
)


@dataclass
class GHContributorScore:
    author_name: str
    comment_id: int

    # Raw signals
    comment_score: int          # reaction count
    followers: int
    public_repos: int
    account_age_days: int
    is_resolution: bool

    # Normalized components (0–1)
    score_component: float
    followers_component: float
    repos_component: float
    age_component: float
    resolution_component: float

    # Final
    credibility_score: float
    tier: str   # Expert | Trusted | Regular | Novice

    def as_dict(self) -> dict:
        return {
            "author": self.author_name,
            "credibility_score": round(self.credibility_score, 3),
            "tier": self.tier,
            "signals": {
                "comment_reactions": self.comment_score,
                "followers": self.followers,
                "public_repos": self.public_repos,
                "account_age_days": self.account_age_days,
                "is_resolution": self.is_resolution,
            },
        }


class GHProfileEvaluator:

    def evaluate(
        self, comments: list[GHComment]
    ) -> list[tuple[GHComment, GHContributorScore]]:
        max_score = max((c.score for c in comments), default=1) or 1
        return [(c, self._score(c, max_score)) for c in comments]

    def _score(self, c: GHComment, max_score: int) -> GHContributorScore:
        w = GH_PROFILE_WEIGHTS

        score_comp = min(c.score / max_score, 1.0) if max_score else 0.0

        followers_comp = (
            math.log1p(c.author_followers) / math.log1p(GH_FOLLOWERS_SATURATION)
        )
        followers_comp = min(followers_comp, 1.0)

        repos_comp = (
            math.log1p(c.author_public_repos) / math.log1p(GH_REPOS_SATURATION)
        )
        repos_comp = min(repos_comp, 1.0)

        age_comp = min(c.author_account_age_days / GH_ACCOUNT_AGE_SATURATION, 1.0)

        resolution_comp = 1.0 if c.is_resolution else 0.0

        credibility = (
            w["comment_score"]   * score_comp +
            w["followers"]       * followers_comp +
            w["public_repos"]    * repos_comp +
            w["account_age"]     * age_comp +
            w["is_resolution"]   * resolution_comp
        )

        if credibility >= 0.65:
            tier = "Expert"
        elif credibility >= 0.40:
            tier = "Trusted"
        elif credibility >= 0.20:
            tier = "Regular"
        else:
            tier = "Novice"

        return GHContributorScore(
            author_name=c.author_name,
            comment_id=c.comment_id,
            comment_score=c.score,
            followers=c.author_followers,
            public_repos=c.author_public_repos,
            account_age_days=c.author_account_age_days,
            is_resolution=c.is_resolution,
            score_component=round(score_comp, 3),
            followers_component=round(followers_comp, 3),
            repos_component=round(repos_comp, 3),
            age_component=round(age_comp, 3),
            resolution_component=round(resolution_comp, 3),
            credibility_score=round(credibility, 3),
            tier=tier,
        )
