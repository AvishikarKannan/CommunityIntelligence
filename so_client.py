"""
so_client.py
------------
Fetches Stack Overflow questions and answers via the public Stack Exchange API.
No API key required. Rate limit: 300 requests/day unauthenticated (plenty for this use case).

Flow:
  1. Search questions by keyword → get top-voted questions
  2. For each question fetch its top answers with author profile data
  3. Strip HTML from answer bodies using BeautifulSoup
"""

import re
import time
import requests
from dataclasses import dataclass, field
from typing import Optional
from bs4 import BeautifulSoup

from config import (
    SO_API_BASE, SO_SITE,
    QUESTIONS_PER_SEARCH, ANSWERS_PER_QUESTION,
    REQUEST_DELAY, REQUEST_TIMEOUT,
)

HEADERS = {"User-Agent": "StackOverflowIntelligence/1.0"}


@dataclass
class SOAnswer:
    """A single Stack Overflow answer with full author profile signals."""
    answer_id: int
    body: str                   # plain text, HTML stripped
    score: int                  # net upvotes
    is_accepted: bool           # accepted by question asker
    author_name: str
    author_reputation: int      # SO reputation score
    author_gold_badges: int
    author_silver_badges: int
    author_bronze_badges: int
    author_answer_count: int    # total answers on their profile
    author_accept_rate: int     # % of their questions with accepted answers
    question_title: str
    question_url: str
    question_score: int
    question_tags: list[str]


@dataclass
class SearchResult:
    """Aggregated answers collected for a query."""
    query: str
    question_urls: list[str] = field(default_factory=list)
    answers: list[SOAnswer] = field(default_factory=list)
    total_questions_scraped: int = 0
    errors: list[str] = field(default_factory=list)


class SOClient:
    """Stack Overflow Intelligence client using the Stack Exchange API."""

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        self._last_request = 0.0

    # ── Public API ────────────────────────────────────────────────────────────

    def search(self, query: str) -> SearchResult:
        result = SearchResult(query=query)

        # Step 1: search for relevant questions
        questions = self._search_questions(query)
        if not questions:
            result.errors.append("No questions found. Try a different query.")
            return result

        result.question_urls = [
            f"https://stackoverflow.com/questions/{q['question_id']}"
            for q in questions
        ]

        # Step 2: for each question, fetch its top answers
        for q in questions:
            try:
                answers = self._fetch_answers(q)
                result.answers.extend(answers)
                result.total_questions_scraped += 1
            except Exception as exc:
                result.errors.append(
                    f"Error fetching answers for question {q.get('question_id')}: {exc}"
                )

        return result

    # ── Questions ─────────────────────────────────────────────────────────────

    def _search_questions(self, query: str) -> list[dict]:
        """Search Stack Overflow questions sorted by votes."""
        params = {
            "order": "desc",
            "sort": "votes",
            "q": query,
            "site": SO_SITE,
            "pagesize": QUESTIONS_PER_SEARCH,
            "filter": "withbody",   # include body text
        }
        data = self._get(f"{SO_API_BASE}/search/advanced", params)
        if not data:
            return []
        items = data.get("items", [])
        # Only questions that actually have answers
        return [q for q in items if q.get("answer_count", 0) > 0]

    # ── Answers ───────────────────────────────────────────────────────────────

    def _fetch_answers(self, question: dict) -> list[SOAnswer]:
        """Fetch top answers for a question with full author profile data."""
        qid = question["question_id"]
        params = {
            "order": "desc",
            "sort": "votes",
            "site": SO_SITE,
            "pagesize": ANSWERS_PER_QUESTION,
            "filter": "withbody",
        }
        data = self._get(f"{SO_API_BASE}/questions/{qid}/answers", params)
        if not data:
            return []

        answers: list[SOAnswer] = []
        for item in data.get("items", []):
            owner = item.get("owner", {})
            badges = owner.get("badge_counts", {}) or {}

            body_html = item.get("body", "")
            body_text = self._strip_html(body_html)

            if len(body_text.strip()) < 20:
                continue

            answers.append(SOAnswer(
                answer_id=item.get("answer_id", 0),
                body=body_text[:1200],
                score=item.get("score", 0),
                is_accepted=item.get("is_accepted", False),
                author_name=owner.get("display_name", "Unknown"),
                author_reputation=owner.get("reputation", 0),
                author_gold_badges=badges.get("gold", 0),
                author_silver_badges=badges.get("silver", 0),
                author_bronze_badges=badges.get("bronze", 0),
                author_answer_count=owner.get("answer_count", 0),
                author_accept_rate=owner.get("accept_rate", 0),
                question_title=question.get("title", ""),
                question_url=f"https://stackoverflow.com/questions/{qid}",
                question_score=question.get("score", 0),
                question_tags=question.get("tags", []),
            ))

        return answers

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _strip_html(html: str) -> str:
        """Convert HTML answer body to clean formatted text while preserving code."""
        soup = BeautifulSoup(html, "html.parser")
        # Format code blocks and inline code cleanly
        for pre in soup.find_all("pre"):
            code_text = pre.get_text()
            pre.replace_with(f"\n```\n{code_text.strip()}\n```\n")
        for code in soup.find_all("code"):
            # If not already inside pre
            if code.parent and code.parent.name != "pre":
                code_text = code.get_text()
                code.replace_with(f" `{code_text.strip()}` ")
        
        text = soup.get_text(separator=" ", strip=True)
        # Collapse excessive whitespace while preserving newlines for code blocks
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def _get(self, url: str, params: dict) -> Optional[dict]:
        """Throttled GET against the Stack Exchange API."""
        elapsed = time.time() - self._last_request
        if elapsed < REQUEST_DELAY:
            time.sleep(REQUEST_DELAY - elapsed)
        try:
            resp = self.session.get(url, params=params, timeout=REQUEST_TIMEOUT)
            self._last_request = time.time()
            if resp.status_code == 429:
                time.sleep(10)
                resp = self.session.get(url, params=params, timeout=REQUEST_TIMEOUT)
            if resp.status_code != 200:
                return None
            return resp.json()
        except Exception:
            self._last_request = time.time()
            return None
