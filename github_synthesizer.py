"""
github_synthesizer.py
---------------------
Synthesizes GitHub issue intelligence into the same visual dashboard shape
as GeminiSynthesizer, so the frontend can render both identically.

Uses Gemini if an API key is available; otherwise falls back to an
algorithmic synthesis built directly from GitHub signals.
"""

import os
import json
import re
from typing import Optional, Dict, Any

from config import GEMINI_MODEL_NAME, GEMINI_TEMPERATURE
from github_client import GHComment, GHSearchResult
from github_evaluator import GHContributorScore


class GHSynthesizer:

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = (
            api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
        )

    def synthesize(
        self,
        query: str,
        result: GHSearchResult,
        evaluated: list[tuple[GHComment, GHContributorScore]],
    ) -> Dict[str, Any]:
        """Synthesize GitHub intelligence into a visual dashboard payload."""

        if not evaluated:
            return self._empty_payload(query)

        if self.api_key:
            try:
                gemini_result = self._call_gemini(query, result, evaluated)
                if gemini_result:
                    if gemini_result.get("off_topic"):
                        return self._off_topic_payload(query, gemini_result.get("off_topic_reason", ""))
                    gemini_result["source"] = "GitHub API + Gemini Synthesis"
                    gemini_result["issue_urls"] = result.issue_urls
                    gemini_result["total_issues_scraped"] = result.total_issues_scraped
                    return gemini_result
            except Exception as exc:
                print(f"[GHSynthesizer] Gemini call failed: {exc}. Using algorithmic fallback.")

        if self._is_off_topic(query, evaluated):
            payload = self._off_topic_payload(query)
            payload["source"] = "GitHub API (Off-topic query detected)"
            return payload

        fallback = self._algorithmic_synthesis(query, result, evaluated)
        fallback["source"] = "GitHub API + Intelligence Engine"
        return fallback

    # ── Gemini path ───────────────────────────────────────────────────────────

    def _call_gemini(
        self,
        query: str,
        result: GHSearchResult,
        evaluated: list[tuple[GHComment, GHContributorScore]],
    ) -> Optional[Dict[str, Any]]:
        prompt = self._build_prompt(query, result, evaluated)
        try:
            import google.generativeai as genai
            genai.configure(api_key=self.api_key)
            model = genai.GenerativeModel(
                model_name=GEMINI_MODEL_NAME,
                generation_config={
                    "response_mime_type": "application/json",
                    "temperature": GEMINI_TEMPERATURE,
                },
            )
            response = model.generate_content(prompt)
            return self._parse_json(response.text.strip())
        except Exception:
            return self._call_gemini_rest(prompt)

    def _call_gemini_rest(self, prompt: str) -> Optional[Dict[str, Any]]:
        import requests
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{GEMINI_MODEL_NAME}:generateContent?key={self.api_key}"
        )
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "temperature": GEMINI_TEMPERATURE,
            },
        }
        resp = requests.post(url, json=payload, timeout=25)
        if resp.status_code == 200:
            try:
                text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
                return self._parse_json(text)
            except (KeyError, IndexError):
                return None
        return None

    def _build_prompt(
        self,
        query: str,
        result: GHSearchResult,
        evaluated: list[tuple[GHComment, GHContributorScore]],
    ) -> str:
        summary = []
        for i, (c, score) in enumerate(evaluated[:8], 1):
            summary.append(
                f"--- Comment #{i} ---\n"
                f"Repo: {c.repo_full_name} (⭐{c.repo_stars:,})\n"
                f"Issue: {c.issue_title}\n"
                f"Author: {c.author_name} (Followers: {c.author_followers}, "
                f"Repos: {c.author_public_repos}, Account age: {c.author_account_age_days}d)\n"
                f"Credibility: {score.credibility_score*100:.1f}% (Tier: {score.tier})\n"
                f"Reactions: {c.score} | Is resolution: {c.is_resolution}\n"
                f"Labels: {', '.join(c.issue_labels) or 'none'}\n"
                f"Comment:\n{c.body[:600]}\n"
            )

        prompt = f"""
You are an expert developer intelligence engine analyzing GitHub issues for the query: "{query}".

IMPORTANT: GitHub is a platform for software development projects only.
If the query is NOT related to programming, software development, computer science, or technology,
you MUST respond with ONLY this JSON and nothing else:
{{"off_topic": true, "off_topic_reason": "One sentence explaining this is not a developer topic"}}

Otherwise, analyze the following GitHub issue comments and contributor credibility signals:

{"".join(summary)}

Issues scraped: {result.total_issues_scraped}
Total comments analyzed: {len(evaluated)}

Transform this into a structured visual dashboard JSON payload. Output ONLY valid JSON:

{{
  "executive_verdict": {{
    "headline": "Short, clear 1-sentence answer to the query based on GitHub community discussions",
    "verdict_summary": "Comprehensive, clear natural-language explanation of the solution or workaround written for a human developer. Explain what the resolution is, how to apply it, and why it works in plain, easy-to-understand terms (3-5 sentences).",
    "confidence_rating": "High" | "Medium" | "Low",
    "confidence_score": 0.85,
    "primary_recommendation": "The recommended approach or workaround",
    "community_consensus_status": "Strong Consensus" | "Split Opinion" | "Expert Recommended" | "Open Issue"
  }},
  "decision_flowchart": [
    {{
      "condition": "When/Scenario",
      "recommended_approach": "Approach or code",
      "why": "Brief technical explanation"
    }}
  ],
  "solution_matrix": [
    {{
      "approach_name": "Name",
      "type": "Resolution" | "Workaround" | "Expert Suggestion" | "Community Majority",
      "author": "GitHub username",
      "credibility_tier": "Expert" | "Trusted" | "Regular" | "Novice",
      "upvotes": 42,
      "pros": ["Pro 1"],
      "cons": ["Con 1"],
      "best_for": "Use case"
    }}
  ],
  "code_blueprints": [
    {{
      "title": "Title",
      "language": "python" | "javascript" | "bash" | "yaml" | "other",
      "code": "code snippet",
      "explanation": "How it works",
      "performance_badge": "Community Verified" | "Maintainer Approved" | "Workaround",
      "supported_versions": "Version info"
    }}
  ],
  "credibility_radar": {{
    "summary": "Summary of contributor expertise",
    "top_contributor": "GitHub username",
    "total_rep_represented": 50000,
    "accepted_ratio_signal": "X resolution comments found"
  }},
  "pitfalls_and_antipatterns": [
    {{
      "title": "Pitfall",
      "severity": "Critical" | "Warning" | "Info",
      "description": "What goes wrong",
      "alternative": "What to do instead"
    }}
  ]
}}
"""
        return prompt

    def _parse_json(self, text: str) -> Optional[Dict[str, Any]]:
        text = re.sub(r"^```json\s*", "", text, flags=re.MULTILINE)
        text = re.sub(r"^```\s*", "", text, flags=re.MULTILINE)
        text = text.strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"(\{.*\})", text, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(1))
                except json.JSONDecodeError:
                    pass
        return None

    # ── Algorithmic fallback ──────────────────────────────────────────────────

    def _algorithmic_synthesis(
        self,
        query: str,
        result: GHSearchResult,
        evaluated: list[tuple[GHComment, GHContributorScore]],
    ) -> Dict[str, Any]:
        top_c, top_score = evaluated[0]
        resolution_item = next(
            (item for item in evaluated if item[0].is_resolution), None
        )

        code_blueprints = []
        for c, score in evaluated[:4]:
            # Extract code fences or inline backticks
            blocks = re.findall(r"```(?:[a-zA-Z0-9_-]+)?\n?(.*?)```", c.body, flags=re.DOTALL)
            if blocks:
                code_content = blocks[0].strip()
            else:
                inline_blocks = re.findall(r"`([^`]{4,})`", c.body)
                if inline_blocks:
                    code_content = "\n".join(inline_blocks[:3])
                else:
                    lines = [line.strip() for line in c.body.split("\n") if line.strip()]
                    code_content = "\n".join(lines[:3]) if lines else c.body[:200]

            lang = (
                "python" if "python" in query.lower()
                else "javascript" if any(k in query.lower() for k in ("js", "javascript", "node"))
                else "bash" if any(k in query.lower() for k in ("bash", "shell", "cli"))
                else "code"
            )
            code_blueprints.append({
                "title": f"Approach by @{c.author_name} ({score.tier} Tier)",
                "language": lang,
                "code": code_content,
                "explanation": (
                    f"GitHub contributor with {c.author_followers} followers "
                    f"and {c.author_public_repos} public repos. "
                    f"Reactions: {c.score}. Resolution marker: {c.is_resolution}."
                ),
                "performance_badge": "Resolution" if c.is_resolution else f"👍 {c.score} Reactions",
                "supported_versions": f"Issue: {c.issue_url}",
            })

        matrix = []
        for c, score in evaluated[:4]:
            m_type = (
                "Resolution" if c.is_resolution
                else "Workaround" if score.credibility_score > 0.4
                else "Community Majority"
            )
            matrix.append({
                "approach_name": f"@{c.author_name}'s comment",
                "type": m_type,
                "author": c.author_name,
                "credibility_tier": score.tier,
                "upvotes": c.score,
                "pros": [
                    f"{c.author_followers} followers",
                    f"Repo: {c.repo_full_name} (⭐{c.repo_stars:,})",
                ],
                "cons": ["Verify against latest version"],
                "best_for": c.issue_title[:70],
            })

        decision_tree = [
            {
                "condition": "When looking for a confirmed resolution",
                "recommended_approach": (
                    resolution_item[0].body[:100]
                    if resolution_item
                    else top_c.body[:100]
                ),
                "why": (
                    f"Marked as resolution by @{resolution_item[0].author_name} "
                    f"with {resolution_item[0].score} reactions."
                    if resolution_item
                    else f"Top-scored comment by @{top_c.author_name}."
                ),
            },
            {
                "condition": "When prioritizing most followed contributor",
                "recommended_approach": f"Follow @{top_c.author_name}'s approach",
                "why": (
                    f"@{top_c.author_name} has {top_c.author_followers} followers "
                    f"and {top_c.author_public_repos} public repos."
                ),
            },
        ]

        total_followers = sum(c.author_followers for c, _ in evaluated)
        resolutions = sum(1 for c, _ in evaluated if c.is_resolution)

        # Collect unique labels
        all_labels: list[str] = []
        for c, _ in evaluated:
            all_labels.extend(c.issue_labels)
        label_counts: Dict[str, int] = {}
        for lb in all_labels:
            label_counts[lb] = label_counts.get(lb, 0) + 1
        top_labels = sorted(label_counts, key=lambda k: -label_counts[k])[:5]

        # Build natural language human explanation of the solution
        top_snippet = top_c.body.split("\n")[0] if "\n" in top_c.body else top_c.body[:150]
        gh_summary_explanation = (
            f"The GitHub community recommends the solution from @{top_c.author_name} ({top_score.tier} tier): "
            f"{top_snippet}. "
            f"This workaround was shared in repo '{top_c.repo_full_name}' (⭐{top_c.repo_stars:,}) and received 👍 {top_c.score} reactions. "
            f"{'It was verified as the official issue resolution.' if top_c.is_resolution else 'It represents the most active workaround in the discussion.'}"
        )

        return {
            "query": query,
            "issue_urls": result.issue_urls,
            "total_issues_scraped": result.total_issues_scraped,
            "common_labels": top_labels,
            "resolution_rate": round(resolutions / len(evaluated), 2) if evaluated else 0,
            "executive_verdict": {
                "headline": f"GitHub Resolution for '{query}'",
                "verdict_summary": gh_summary_explanation,
                "confidence_rating": "High" if top_score.credibility_score > 0.6 else "Medium",
                "confidence_score": round(top_score.credibility_score, 2),
                "primary_recommendation": f"@{top_c.author_name}'s approach",
                "community_consensus_status": (
                    "Strong Consensus" if resolutions > 1 else
                    "Resolution Found" if resolution_item else
                    "Expert Recommended" if top_score.tier == "Expert" else
                    "Active Discussion"
                ),
            },
            "decision_flowchart": decision_tree,
            "solution_matrix": matrix,
            "code_blueprints": code_blueprints[:3],
            "credibility_radar": {
                "summary": (
                    f"Aggregated {len(evaluated)} GitHub contributors "
                    f"representing {total_followers:,} total followers."
                ),
                "top_contributor": top_c.author_name,
                "total_rep_represented": total_followers,
                "accepted_ratio_signal": f"{resolutions} resolution comment(s) found",
            },
            "pitfalls_and_antipatterns": [
                {
                    "title": "Unverified workarounds",
                    "severity": "Warning",
                    "description": (
                        "GitHub issue comments may describe workarounds that are not "
                        "official fixes. Always check if the issue was closed by a maintainer."
                    ),
                    "alternative": "Cross-reference with the official changelog or release notes.",
                }
            ],
        }

    def _empty_payload(self, query: str) -> Dict[str, Any]:
        return {
            "query": query,
            "source": "GitHub API",
            "issue_urls": [],
            "total_issues_scraped": 0,
            "common_labels": [],
            "resolution_rate": 0,
            "executive_verdict": {
                "headline": f"No GitHub issues found for '{query}'",
                "verdict_summary": "GitHub returned no matching issues. Try broadening your terms.",
                "confidence_rating": "Low",
                "confidence_score": 0.0,
                "primary_recommendation": "Broaden search terms",
                "community_consensus_status": "No Data",
            },
            "decision_flowchart": [],
            "solution_matrix": [],
            "code_blueprints": [],
            "credibility_radar": {
                "summary": "No contributors found",
                "top_contributor": "N/A",
                "total_rep_represented": 0,
                "accepted_ratio_signal": "N/A",
            },
            "pitfalls_and_antipatterns": [],
        }

    # ── Off-topic detection ───────────────────────────────────────────────────

    _DEV_KEYWORDS = {
        "code", "program", "function", "variable", "class", "object", "api",
        "library", "framework", "algorithm", "database", "sql", "query", "server",
        "client", "http", "request", "response", "error", "exception", "debug",
        "python", "javascript", "java", "typescript", "rust", "golang", "c++",
        "react", "node", "django", "flask", "spring", "docker", "kubernetes",
        "git", "bash", "shell", "linux", "windows", "mac", "terminal", "cli",
        "regex", "json", "xml", "html", "css", "dom", "async", "thread", "memory",
        "loop", "array", "list", "dict", "string", "integer", "boolean", "null",
        "import", "module", "package", "dependency", "install", "deploy", "build",
        "test", "unit", "mock", "lint", "compile", "runtime", "stack", "heap",
        "bug", "issue", "feature", "repo", "repository", "commit", "pull", "push",
        "branch", "merge", "fork", "workflow", "action", "ci", "cd", "pipeline",
        "interface", "inheritance", "refactor", "pattern", "design", "architecture",
        "web", "browser", "npm", "pip", "gradle", "maven", "socket", "stream",
        "auth", "token", "cookie", "session", "cache", "queue", "encrypt",
    }

    _OFFTOPIC_SIGNALS = {
        "car", "cars", "vehicle", "automobile", "food", "recipe", "cook", "sport",
        "movie", "film", "music", "song", "artist", "celebrity", "politics",
        "weather", "travel", "hotel", "flight", "country", "city", "population",
        "history", "war", "president", "election", "fashion", "clothes", "shoe",
        "restaurant", "diet", "health", "medicine", "doctor", "hospital",
        "stock", "crypto", "bitcoin", "investment", "real estate", "mortgage",
    }

    def _is_off_topic(
        self,
        query: str,
        evaluated: list,
    ) -> bool:
        q_lower = query.lower()
        words = set(re.findall(r"\b\w+\b", q_lower))
        if words & self._DEV_KEYWORDS:
            return False
        if words & self._OFFTOPIC_SIGNALS:
            return True
        # If GH returned issues but none have dev-related labels, treat as off-topic
        if evaluated:
            all_labels: list[str] = []
            for c, _ in evaluated:
                all_labels.extend(c.issue_labels)
            dev_labels = {"bug", "enhancement", "feature", "help wanted", "question",
                          "documentation", "performance", "security", "api", "ui", "ux"}
            if all_labels and not (set(lb.lower() for lb in all_labels) & dev_labels):
                return True
        return False

    def _off_topic_payload(self, query: str, reason: str = "") -> Dict[str, Any]:
        default_reason = (
            f"'{query}' does not appear to be a software development topic. "
            "GitHub is a platform for software projects, code, and developer discussions."
        )
        return {
            "query": query,
            "source": "GitHub API",
            "off_topic": True,
            "issue_urls": [],
            "total_issues_scraped": 0,
            "common_labels": [],
            "resolution_rate": 0,
            "executive_verdict": {
                "headline": f"'{query}' is outside the scope of developer communities.",
                "verdict_summary": reason or default_reason,
                "confidence_rating": "N/A",
                "confidence_score": 0.0,
                "primary_recommendation": "Use a general-purpose search engine or domain-specific resource for this topic.",
                "community_consensus_status": "Off-topic Query",
            },
            "decision_flowchart": [],
            "solution_matrix": [],
            "code_blueprints": [],
            "credibility_radar": {
                "summary": "No developer community data available for this topic.",
                "top_contributor": "N/A",
                "total_rep_represented": 0,
                "accepted_ratio_signal": "N/A",
            },
            "pitfalls_and_antipatterns": [],
        }
