"""
standard_pipeline.py — Layer 2: Standard RAG / General LLM Baseline Pipeline.
Executed when a query does not require community intelligence escalation.
"""

from typing import Dict, Any, Optional
import os
import requests

import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from config import GEMINI_MODEL_NAME, GEMINI_TEMPERATURE
from .query_understanding import QueryUnderstandingResult


class StandardPipeline:
    """Baseline RAG / General LLM pipeline for non-community escalated queries."""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")

    def run(self, query: str, understanding: QueryUnderstandingResult) -> Dict[str, Any]:
        """Generate a standard LLM response without community consensus clustering."""
        if self.api_key:
            try:
                import google.generativeai as genai
                genai.configure(api_key=self.api_key)
                model = genai.GenerativeModel(
                    model_name=GEMINI_MODEL_NAME,
                    generation_config={"temperature": 0.2},
                )
                prompt = (
                    f"Answer the following query concisely and accurately as a standard assistant.\n"
                    f"Query: {query}\n"
                    f"Detected Intent: {understanding.intent}\n"
                    f"Detected Domain: {understanding.domain}"
                )
                resp = model.generate_content(prompt)
                answer_text = resp.text.strip()
            except Exception:
                answer_text = self._direct_rest_call(query, understanding)
        else:
            answer_text = (
                f"Standard Pipeline Response for '{query}':\n\n"
                f"This query was routed to the standard pipeline (Intent: {understanding.intent}, Domain: {understanding.domain}). "
                f"For deep community evidence and credibility consensus, please provide technical developer queries."
            )

        return {
            "query": query,
            "pipeline_type": "standard_llm_rag",
            "summary": answer_text,
            "executive_verdict": {
                "headline": f"Standard Response: {query[:50]}",
                "verdict_summary": answer_text[:200] + "...",
                "confidence_rating": "Moderate",
                "confidence_score": 0.6,
                "primary_recommendation": "Standard factual lookup completed.",
                "community_consensus_status": "Not Applicable (Standard Route)",
            },
            "citations": [],
            "supported_claims": [{"claim": answer_text[:150], "source": "General Knowledge Model", "confidence": 0.6}],
            "caveats": ["Answer generated via standard pipeline without community verification."],
            "contradictions": [],
        }

    def _direct_rest_call(self, query: str, understanding: QueryUnderstandingResult) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL_NAME}:generateContent?key={self.api_key}"
        payload = {
            "contents": [{"parts": [{"text": f"Answer concisely: {query}"}]}],
            "generationConfig": {"temperature": 0.2},
        }
        try:
            r = requests.post(url, json=payload, timeout=15)
            if r.status_code == 200:
                data = r.json()
                return data["candidates"][0]["content"]["parts"][0]["text"]
        except Exception:
            pass
        return f"Standard answer generated for: {query}"
