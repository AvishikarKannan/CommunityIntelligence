"""
gemini_synthesizer.py — Synthesizes Stack Overflow intelligence using Gemini AI.
Converts raw SO API answers, author credibility metrics, consensus clusters, and accepted answers
into a structured visual dashboard payload.
"""

import os
import json
import re
from typing import Optional, Dict, Any

from config import GEMINI_MODEL_NAME, GEMINI_TEMPERATURE
from intelligence_engine import IntelligenceReport
from profile_evaluator import ContributorScore
from so_client import SOAnswer


class GeminiSynthesizer:
    """Uses Google's Gemini API to generate structured visual intelligence."""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = (
            api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
        )

    def synthesize(
        self,
        query: str,
        report: IntelligenceReport,
        evaluated: list[tuple[SOAnswer, ContributorScore]],
    ) -> Dict[str, Any]:
        """Synthesize SO intelligence into visual dashboard JSON."""

        if not evaluated:
            return self._empty_payload(query)

        # Attempt Gemini call if API key is available
        if self.api_key:
            try:
                gemini_result = self._call_gemini_api(query, report, evaluated)
                if gemini_result:
                    # Check if Gemini flagged the query as off-topic
                    if gemini_result.get("off_topic"):
                        return self._off_topic_payload(query, gemini_result.get("off_topic_reason", ""))
                    gemini_result["source"] = "Stack Exchange API + Gemini Synthesis"
                    return gemini_result
            except Exception as exc:
                print(f"[GeminiSynthesizer] API call failed: {exc}. Falling back to structured engine synthesis.")

        # Algorithmic synthesis fallback — check relevance before synthesizing
        if self._is_off_topic(query, evaluated):
            fallback = self._off_topic_payload(query)
            fallback["source"] = "Stack Exchange API (Off-topic query detected)"
            return fallback

        # Algorithmic synthesis fallback (guarantees dynamic, high-quality visualization)
        fallback = self._algorithmic_synthesis(query, report, evaluated)
        fallback["source"] = "Stack Exchange API + Intelligence Engine"
        return fallback

    def _call_gemini_api(
        self,
        query: str,
        report: IntelligenceReport,
        evaluated: list[tuple[SOAnswer, ContributorScore]],
    ) -> Optional[Dict[str, Any]]:
        """Call Gemini API using google.generativeai or REST endpoint."""
        prompt = self._build_prompt(query, report, evaluated)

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
            text = response.text.strip()
            return self._parse_json(text)
        except Exception as exc:
            # Fallback to direct REST call if SDK call encounters issue
            return self._call_gemini_rest(prompt)

    def _call_gemini_rest(self, prompt: str) -> Optional[Dict[str, Any]]:
        """Fallback direct REST call to Google Gemini endpoint."""
        import requests
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL_NAME}:generateContent?key={self.api_key}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "temperature": GEMINI_TEMPERATURE,
            },
        }
        resp = requests.post(url, json=payload, timeout=20)
        if resp.status_code == 200:
            data = resp.json()
            try:
                text = data["candidates"][0]["content"]["parts"][0]["text"]
                return self._parse_json(text)
            except (KeyError, IndexError):
                return None
        return None

    def _build_prompt(
        self,
        query: str,
        report: IntelligenceReport,
        evaluated: list[tuple[SOAnswer, ContributorScore]],
    ) -> str:
        """Construct detailed prompt with all SO raw data and author credibility scores."""

        answers_summary = []
        for i, (ans, score) in enumerate(evaluated[:8], 1):
            answers_summary.append(
                f"--- Answer #{i} ---\n"
                f"Author: {ans.author_name} (Reputation: {ans.author_reputation:,}, Gold Badges: {ans.author_gold_badges}, Silver: {ans.author_silver_badges})\n"
                f"Calculated Credibility Score: {score.credibility_score*100:.1f}% (Tier: {score.tier})\n"
                f"Upvotes: {ans.score} | Accepted Answer: {ans.is_accepted}\n"
                f"Question Title: {ans.question_title}\n"
                f"Answer Content:\n{ans.body[:800]}\n"
            )

        prompt = f"""
You are an expert developer intelligence engine analyzing Stack Overflow data for the query: "{query}".

IMPORTANT: Stack Overflow is a platform for programming and software development questions only.
If the query is NOT related to programming, software development, computer science, or technology,
you MUST respond with ONLY this JSON and nothing else:
{{"off_topic": true, "off_topic_reason": "One sentence explaining this is not a developer topic"}}

Otherwise, analyze the following scraped Stack Overflow answers and community credibility signals:

{"".join(answers_summary)}

Consensus Stats:
- Total answers analyzed: {report.total_answers_analyzed}
- Unique questions covered: {len(report.questions_covered)}
- Consensus clusters found: {len(report.consensus_clusters)}

Your task is to transform this data into a structured visual dashboard JSON payload for developers.
Do NOT write prose or generic intro text. Output ONLY valid JSON matching this schema:

{{
  "executive_verdict": {{
    "headline": "Short, clear 1-sentence answer to the query",
    "verdict_summary": "Comprehensive, clear natural-language explanation of the solution written for a human developer. Explain what the solution is, how to use it step-by-step, why it works, and any key trade-offs in plain, easy-to-understand terms (3-5 sentences).",
    "confidence_rating": "High" | "Medium" | "Low",
    "confidence_score": 0.92,
    "primary_recommendation": "The recommended approach or function name",
    "community_consensus_status": "Strong Consensus" | "Split Opinion" | "Expert Recommended" | "Evolving Approach"
  }},
  "decision_flowchart": [
    {{
      "condition": "When / Scenario (e.g. For in-place list modification)",
      "recommended_approach": "Method or code snippet",
      "why": "Brief technical explanation"
    }}
  ],
  "solution_matrix": [
    {{
      "approach_name": "Name of method/pattern",
      "type": "Accepted Solution" | "Community Majority" | "Expert Technique" | "Alternative Method",
      "author": "Author Name",
      "credibility_tier": "Expert" | "Trusted" | "Regular" | "Novice",
      "upvotes": 1500,
      "pros": ["Pro 1", "Pro 2"],
      "cons": ["Con 1"],
      "best_for": "Target use case"
    }}
  ],
  "code_blueprints": [
    {{
      "title": "Title of code pattern",
      "language": "python" | "javascript" | "css" | "html" | "sql" | "bash",
      "code": "executable code snippet",
      "explanation": "Key explanation of how code works",
      "performance_badge": "Optimal O(N)" | "In-Place O(1) Memory" | "High Readability",
      "supported_versions": "Version info or standard compatibility"
    }}
  ],
  "credibility_radar": {{
    "summary": "Summary of author expertise in these results",
    "top_contributor": "Top author name",
    "total_rep_represented": 500000,
    "accepted_ratio_signal": "High acceptance rate across questions"
  }},
  "pitfalls_and_antipatterns": [
    {{
      "title": "Pitfall Title",
      "severity": "Critical" | "Warning" | "Info",
      "description": "Explanation of trap or common mistake",
      "alternative": "What to do instead"
    }}
  ]
}}
"""
        return prompt

    def _parse_json(self, text: str) -> Optional[Dict[str, Any]]:
        """Clean and parse JSON output from Gemini response."""
        # Strip markdown code fencing if present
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

    def _algorithmic_synthesis(
        self,
        query: str,
        report: IntelligenceReport,
        evaluated: list[tuple[SOAnswer, ContributorScore]],
    ) -> Dict[str, Any]:
        """Algorithmic fallback that constructs structured visual dashboard data directly from SO signals."""
        top_ans, top_score = evaluated[0]
        accepted_item = next((item for item in evaluated if item[0].is_accepted), None)

        # Detect code snippets inside top answers
        code_blueprints = []
        for ans, score in evaluated[:4]:
            # Try to extract code between ``` or `
            blocks = re.findall(r"```(?:[a-zA-Z0-9_-]+)?\n?(.*?)```", ans.body, flags=re.DOTALL)
            if blocks:
                code_content = blocks[0].strip()
            else:
                inline_blocks = re.findall(r"`([^`]{4,})`", ans.body)
                if inline_blocks:
                    code_content = "\n".join(inline_blocks[:3])
                else:
                    lines = [line.strip() for line in ans.body.split("\n") if line.strip()]
                    code_content = "\n".join(lines[:3]) if lines else ans.body[:200]

            lang = "python" if "python" in query.lower() else ("javascript" if any(k in query.lower() for k in ("javascript", "js", "node")) else "sql" if "sql" in query.lower() else "css" if "css" in query.lower() else "code")
            code_blueprints.append({
                "title": f"Approach by {ans.author_name} ({score.tier} Tier)",
                "language": lang,
                "code": code_content,
                "explanation": f"Author reputation: {ans.author_reputation:,}. Upvotes: {ans.score}. Accepted answer: {ans.is_accepted}.",
                "performance_badge": "Verified SO Peer Signal" if ans.is_accepted else f"▲ {ans.score} Votes",
                "supported_versions": f"SO Answer #{ans.answer_id}"
            })

        matrix = []
        for ans, score in evaluated[:4]:
            m_type = "Accepted Solution" if ans.is_accepted else ("Community Majority" if ans.score > 20 else "Expert Technique")
            matrix.append({
                "approach_name": f"{ans.author_name}'s Solution",
                "type": m_type,
                "author": ans.author_name,
                "credibility_tier": score.tier,
                "upvotes": ans.score,
                "pros": [f"Backing reputation: {ans.author_reputation:,}", f"Gold badges: {ans.author_gold_badges}"],
                "cons": ["Check syntax for modern version compatibility"],
                "best_for": ans.question_title[:70]
            })

        decision_tree = [
            {
                "condition": "When seeking the official accepted solution",
                "recommended_approach": accepted_item[0].body[:100] if accepted_item else top_ans.body[:100],
                "why": f"Verified by question asker with {accepted_item[0].score if accepted_item else top_ans.score} community upvotes."
            },
            {
                "condition": "When prioritizing highest contributor reputation",
                "recommended_approach": f"Follow {top_ans.author_name}'s approach",
                "why": f"Contributor holds {top_ans.author_reputation:,} SO reputation points and {top_ans.author_gold_badges} gold badges."
            }
        ]

        total_rep = sum(a.author_reputation for a, _ in evaluated)

        # Build natural language human explanation of the solution
        top_snippet = top_ans.body.split("\n")[0] if "\n" in top_ans.body else top_ans.body[:150]
        summary_explanation = (
            f"The community consensus recommends using {top_ans.author_name}'s solution. "
            f"To resolve this, {top_snippet}. "
            f"This solution was validated with ▲{top_ans.score} upvotes on Stack Overflow by a {top_score.tier}-tier contributor "
            f"(with {top_ans.author_reputation:,} reputation). "
            f"{'It was verified as the accepted answer by the original question author.' if top_ans.is_accepted else 'It represents the most widely supported approach.'}"
        )

        return {
            "query": query,
            "executive_verdict": {
                "headline": f"Recommended Solution for '{query}'",
                "verdict_summary": summary_explanation,
                "confidence_rating": "High" if top_score.credibility_score > 0.6 else "Medium",
                "confidence_score": round(top_score.credibility_score, 2),
                "primary_recommendation": top_ans.author_name + "'s solution",
                "community_consensus_status": "Strong Consensus" if len(report.consensus_clusters) > 0 else "High Credibility Single Source"
            },
            "decision_flowchart": decision_tree,
            "solution_matrix": matrix,
            "code_blueprints": code_blueprints[:3],
            "credibility_radar": {
                "summary": f"Aggregated {len(evaluated)} community contributors representing {total_rep:,} total reputation.",
                "top_contributor": top_ans.author_name,
                "total_rep_represented": total_rep,
                "accepted_ratio_signal": f"{sum(1 for a, _ in evaluated if a.is_accepted)} accepted answers present"
            },
            "pitfalls_and_antipatterns": [
                {
                    "title": "Watch out for unvoted or obsolete syntax",
                    "severity": "Warning",
                    "description": "Earlier Stack Overflow answers may use legacy APIs. Always verify syntax compatibility.",
                    "alternative": "Use modern language standards."
                }
            ]
        }

    def _empty_payload(self, query: str) -> Dict[str, Any]:
        return {
            "query": query,
            "source": "Stack Exchange API",
            "executive_verdict": {
                "headline": f"No answers found for '{query}'",
                "verdict_summary": "Stack Overflow returned no active questions or answers for this query.",
                "confidence_rating": "Low",
                "confidence_score": 0.0,
                "primary_recommendation": "Try broadening your query terms",
                "community_consensus_status": "No Consensus"
            },
            "decision_flowchart": [],
            "solution_matrix": [],
            "code_blueprints": [],
            "credibility_radar": {
                "summary": "No contributors found",
                "top_contributor": "N/A",
                "total_rep_represented": 0,
                "accepted_ratio_signal": "N/A"
            },
            "pitfalls_and_antipatterns": []
        }

    # ── Off-topic detection ───────────────────────────────────────────────────

    # Keywords that strongly indicate a non-developer query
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
        "test", "unit test", "mock", "lint", "compile", "runtime", "stack", "heap",
        "pointer", "recursion", "sort", "search", "parse", "serialize", "encrypt",
        "auth", "token", "cookie", "session", "cache", "queue", "stream", "socket",
        "web", "browser", "npm", "pip", "gradle", "maven", "cmake", "makefile",
        "interface", "inheritance", "polymorphism", "refactor", "pattern", "design",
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
        evaluated: list[tuple[SOAnswer, ContributorScore]],
    ) -> bool:
        """Return True if the query appears to be unrelated to software development."""
        q_lower = query.lower()
        words = set(re.findall(r"\b\w+\b", q_lower))

        # If any strong dev keyword is in the query, it's on-topic
        if words & self._DEV_KEYWORDS:
            return False

        # If any known off-topic signal word is present, flag it
        if words & self._OFFTOPIC_SIGNALS:
            return True

        # If SO returned results but none of the question tags are dev-related,
        # and the top answer has very low relevance signals, consider it off-topic
        if evaluated:
            all_tags: list[str] = []
            for ans, _ in evaluated:
                all_tags.extend(ans.question_tags)
            tag_set = set(t.lower() for t in all_tags)
            if not (tag_set & self._DEV_KEYWORDS):
                # No dev tags at all — treat as off-topic
                return True

        return False

    def _off_topic_payload(self, query: str, reason: str = "") -> Dict[str, Any]:
        """Return a clean, honest response for non-developer queries."""
        default_reason = (
            f"'{query}' does not appear to be a software development topic. "
            "Stack Overflow and GitHub are developer communities focused on programming, "
            "software engineering, and computer science."
        )
        return {
            "query": query,
            "source": "Stack Exchange API",
            "off_topic": True,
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
