"""
github_client.py
----------------
Fetches GitHub issues and discussions via the public GitHub REST API.
Uses GITHUB_TOKEN from env if available (increases rate limit from 60 to 5000 req/hr).

Flow:
  1. Search issues/PRs by keyword across all public repos
  2. For each result, fetch comments and author profile data
  3. Return a GHSearchResult mirroring the shape of SOClient's SearchResult
"""

import re
import time
import requests
from dataclasses import dataclass, field
from typing import Optional
from bs4 import BeautifulSoup
import os

GITHUB_API_BASE = "https://api.github.com"
GH_ITEMS_PER_SEARCH = 5      # issues to pull per search (keep fast)
GH_COMMENTS_PER_ISSUE = 4    # top comments to evaluate per issue
REQUEST_DELAY = 0.2           # reduced — GH API is faster than SO
REQUEST_TIMEOUT = 10


@dataclass
class GHComment:
    """A single GitHub issue comment or issue body with author signals."""
    comment_id: int
    body: str                       # plain text
    score: int                      # reactions.total_count (thumbs up proxy)
    is_resolution: bool             # comment marked as closing/fixing the issue
    author_name: str
    author_followers: int           # GitHub follower count
    author_public_repos: int        # total public repos
    author_contributions: int       # public_repos as proxy (no contributions API without auth)
    author_account_age_days: int    # days since account created
    issue_title: str
    issue_url: str
    issue_reactions: int            # reactions on the issue itself
    issue_labels: list[str]
    repo_full_name: str             # e.g. "django/django"
    repo_stars: int


@dataclass
class GHSearchResult:
    """Aggregated comments collected for a query."""
    query: str
    issue_urls: list[str] = field(default_factory=list)
    comments: list[GHComment] = field(default_factory=list)
    total_issues_scraped: int = 0
    errors: list[str] = field(default_factory=list)


class GHClient:
    """GitHub Intelligence client using the GitHub REST API."""

    def __init__(self, token: Optional[str] = None):
        self.token = token or os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "CommunityIntelligence/1.0",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        })
        if self.token:
            self.session.headers["Authorization"] = f"Bearer {self.token}"
        self._last_request = 0.0
        self._repo_cache: dict[str, int] = {}

    # ── Public API ────────────────────────────────────────────────────────────

    def search(self, query: str) -> GHSearchResult:
        result = GHSearchResult(query=query)

        # Fast upfront rate-limit check to fail early instead of hanging
        self._check_rate_limit()

        issues = self._search_issues(query)
        if not issues:
            result.errors.append("No GitHub issues found for this query. Try different terms.")
            return result

        result.issue_urls = [i["html_url"] for i in issues]

        for issue in issues:
            try:
                comments = self._fetch_comments(issue)
                result.comments.extend(comments)
                result.total_issues_scraped += 1
            except Exception as exc:
                result.errors.append(
                    f"Error fetching comments for issue #{issue.get('number')}: {exc}"
                )
            # No sleep needed between issues — throttle is inside _get

        return result

    # ── Issues ────────────────────────────────────────────────────────────────

    def _search_issues(self, query: str) -> list[dict]:
        """Search GitHub issues sorted by reactions (most engaged first)."""
        params = {
            "q": f"{query} is:issue is:open",
            "sort": "reactions",
            "order": "desc",
            "per_page": GH_ITEMS_PER_SEARCH,
        }
        data = self._get(f"{GITHUB_API_BASE}/search/issues", params)
        if not data:
            return []
        items = data.get("items", [])
        # Keep only issues with at least 1 comment
        return [i for i in items if i.get("comments", 0) > 0]

    # ── Comments ─────────────────────────────────────────────────────────────

    def _fetch_comments(self, issue: dict) -> list[GHComment]:
        """Fetch top comments for an issue.
        
        Deliberately avoids per-author profile API calls to keep latency low.
        All signals are derived from data already available in search + comment responses.
        """
        repo = issue.get("repository_url", "").replace(f"{GITHUB_API_BASE}/repos/", "")
        issue_number = issue.get("number")
        issue_url = issue.get("html_url", "")
        issue_title = issue.get("title", "")
        issue_labels = [lb["name"] for lb in issue.get("labels", [])]
        issue_reactions = (issue.get("reactions") or {}).get("total_count", 0)

        # Repo stars: use cached value (one call per unique repo, not per comment)
        repo_stars = self._get_repo_stars(repo)

        comments_data = self._get(
            f"{GITHUB_API_BASE}/repos/{repo}/issues/{issue_number}/comments",
            {"per_page": GH_COMMENTS_PER_ISSUE},
        )

        # Build item list: issue body first, then top comments
        items_to_process: list[dict] = []
        if issue.get("body"):
            items_to_process.append({
                "id": issue.get("id", 0),
                "body": issue.get("body", ""),
                "reactions": issue.get("reactions") or {},
                "user": issue.get("user") or {},
            })
        if isinstance(comments_data, list):
            items_to_process.extend(comments_data)

        comments: list[GHComment] = []
        for item in items_to_process[:GH_COMMENTS_PER_ISSUE]:
            user = item.get("user") or {}
            author_name = user.get("login", "unknown")

            reactions = item.get("reactions") or {}
            score = reactions.get("+1", 0) + reactions.get("heart", 0) + reactions.get("hooray", 0)

            raw_body = item.get("body") or ""
            clean_body = self._strip_markdown(raw_body)
            if len(clean_body.strip()) < 15:
                continue

            is_resolution = bool(re.search(
                r"\b(fix(ed|es)?|resolv(ed|es)|clos(ed|es)|solv(ed|es)|workaround)\b",
                raw_body, re.IGNORECASE
            ))

            # Use site_admin as a lightweight authority proxy instead of fetching profile
            is_admin = user.get("site_admin", False)

            comments.append(GHComment(
                comment_id=item.get("id", 0),
                body=clean_body[:1200],
                score=score,
                is_resolution=is_resolution,
                author_name=author_name,
                author_followers=500 if is_admin else 0,   # placeholder; no extra API call
                author_public_repos=0,
                author_contributions=0,
                author_account_age_days=365,               # neutral default
                issue_title=issue_title,
                issue_url=issue_url,
                issue_reactions=issue_reactions,
                issue_labels=issue_labels,
                repo_full_name=repo,
                repo_stars=repo_stars,
            ))

        return comments

    # ── Repo helper ──────────────────────────────────────────────────────────

    def _get_repo_stars(self, repo: str) -> int:
        """Return star count for a repo. Cached per search, returns 0 on error."""
        if repo in self._repo_cache:
            return self._repo_cache[repo]
        try:
            data = self._get(f"{GITHUB_API_BASE}/repos/{repo}", {})
            stars = (data or {}).get("stargazers_count", 0)
        except Exception:
            stars = 0
        self._repo_cache[repo] = stars
        return stars

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _strip_markdown(text: str) -> str:
        """Clean markdown text while preserving code fences and inline code."""
        # Clean HTML if present
        if re.search(r"<[a-zA-Z][^>]*>", text):
            text = BeautifulSoup(text, "html.parser").get_text(separator=" ", strip=True)
        # Remove images and links markdown
        text = re.sub(r"!\[.*?\]\(.*?\)", "", text)
        text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)
        # Collapse excessive whitespace
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def _check_rate_limit(self) -> None:
        """Raise immediately if the core API rate limit is exhausted."""
        try:
            resp = self.session.get(
                f"{GITHUB_API_BASE}/rate_limit", timeout=5
            )
            if resp.status_code == 200:
                core = resp.json().get("resources", {}).get("core", {})
                if core.get("remaining", 1) == 0:
                    raise RuntimeError(
                        "GitHub API rate limit exhausted (60 req/hr unauthenticated). "
                        "Add a GitHub token via the 🔑 button to get 5,000 req/hr. "
                        "Rate limit resets at: "
                        + str(core.get("reset", "unknown"))
                    )
        except RuntimeError:
            raise
        except Exception:
            pass  # If rate_limit check itself fails, proceed and let individual calls handle it

    def _get(self, url: str, params: dict) -> Optional[dict | list]:
        """Throttled GET against the GitHub API."""
        elapsed = time.time() - self._last_request
        if elapsed < REQUEST_DELAY:
            time.sleep(REQUEST_DELAY - elapsed)
        try:
            resp = self.session.get(url, params=params, timeout=REQUEST_TIMEOUT)
            self._last_request = time.time()
            if resp.status_code == 403 or resp.status_code == 429:
                remaining = resp.headers.get("X-RateLimit-Remaining", "?")
                if remaining == "0" or remaining == 0:
                    raise RuntimeError(
                        "GitHub API rate limit exhausted (60 req/hr unauthenticated). "
                        "Add a GITHUB_TOKEN via the 🔑 button to get 5,000 req/hr."
                    )
                reset = int(resp.headers.get("X-RateLimit-Reset", time.time() + 10))
                wait = min(reset - int(time.time()) + 1, 15)
                time.sleep(wait)
                resp = self.session.get(url, params=params, timeout=REQUEST_TIMEOUT)
            if resp.status_code not in (200, 201):
                return None
            return resp.json()
        except RuntimeError:
            raise
        except Exception:
            self._last_request = time.time()
            return None
