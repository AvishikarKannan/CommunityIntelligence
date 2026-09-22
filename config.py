"""config.py — tunable constants for the Stack Overflow Intelligence engine."""

import os
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ── API ───────────────────────────────────────────────────────────────────────
SO_API_BASE        = "https://api.stackexchange.com/2.3"
SO_SITE            = "stackoverflow"
QUESTIONS_PER_SEARCH = 8       # questions to pull per search
ANSWERS_PER_QUESTION = 6       # top answers to evaluate per question
REQUEST_DELAY        = 0.5     # seconds between API calls
REQUEST_TIMEOUT      = 12

# ── Profile Evaluation Weights ────────────────────────────────────────────────
PROFILE_WEIGHTS = {
    "answer_score":      0.35,  # upvotes on this specific answer
    "reputation":        0.25,  # owner's SO reputation (log-normalized)
    "is_accepted":       0.15,  # accepted answer badge from asker
    "gold_badges":       0.10,  # gold badge count
    "silver_badges":     0.05,  # silver badge count
    "answer_count":      0.10,  # total answers the user has given
}

# Saturation values for log-normalization
REPUTATION_SATURATION   = 200_000
ANSWER_SCORE_SATURATION = 5_000
BADGE_SATURATION        = 50
USER_ANSWERS_SATURATION = 5_000

# ── Intelligence Analysis ─────────────────────────────────────────────────────
CONSENSUS_MIN_CONTRIBUTORS = 2
SIMILARITY_THRESHOLD       = 0.40

# ── Confidence ────────────────────────────────────────────────────────────────
CONFIDENCE_HIGH   = 0.65
CONFIDENCE_MEDIUM = 0.40

# ── Display ───────────────────────────────────────────────────────────────────
MAX_ANSWER_DISPLAY_LENGTH = 400

# ── Gemini AI Synthesis ───────────────────────────────────────────────────────
GEMINI_MODEL_NAME = "gemini-3.6-flash"
GEMINI_MAX_OUTPUT_TOKENS = 4096
GEMINI_TEMPERATURE = 0.2

# ── GitHub Intelligence ───────────────────────────────────────────────────────
GH_ITEMS_PER_SEARCH    = 8    # issues to pull per search
GH_COMMENTS_PER_ISSUE  = 6    # comments to evaluate per issue
# Credibility weights for GitHub contributors (must sum to 1.0)
GH_PROFILE_WEIGHTS = {
    "comment_score":   0.35,  # reaction count on comment
    "followers":       0.25,  # GitHub followers (log-normalized)
    "public_repos":    0.15,  # total public repos
    "account_age":     0.15,  # account age in days
    "is_resolution":   0.10,  # comment identified as a fix/resolution
}
GH_FOLLOWERS_SATURATION   = 10_000
GH_REPOS_SATURATION       = 500
GH_ACCOUNT_AGE_SATURATION = 3650   # 10 years in days


