"""
step1_retrieval.py — Layer 3 Step 1: Community Data Retrieval.
Retrieves raw questions, answers, issues, and discussions from Stack Overflow and GitHub.
"""

from typing import Dict, Any, List, Optional
from dataclasses import dataclass
import sys
import os

# Ensure project root in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from so_client import SOClient, SOAnswer, SearchResult as SOSearchResult
from github_client import GHClient, GHComment, GHSearchResult


@dataclass
class RetrievedCommunityData:
    query: str
    so_answers: List[SOAnswer]
    gh_comments: List[GHComment]
    question_urls: List[str]
    issue_urls: List[str]
    errors: List[str]
    total_sources: int


class CommunityDataRetriever:
    """Step 1: Multi-platform Community Data Retrieval Engine."""

    def __init__(self, so_client: Optional[SOClient] = None, gh_client: Optional[GHClient] = None):
        self.so_client = so_client or SOClient()
        self.gh_client = gh_client

    def retrieve(self, query: str, platforms: Optional[List[str]] = None, gh_token: Optional[str] = None) -> RetrievedCommunityData:
        target_platforms = platforms or ["so", "github"]
        so_answers: List[SOAnswer] = []
        gh_comments: List[GHComment] = []
        q_urls: List[str] = []
        i_urls: List[str] = []
        errors: List[str] = []

        if "so" in target_platforms:
            try:
                so_res = self.so_client.search(query)
                so_answers = so_res.answers
                q_urls = so_res.question_urls
                errors.extend(so_res.errors)
            except Exception as e:
                errors.append(f"SO Retrieval Error: {str(e)}")

        if "github" in target_platforms:
            try:
                gh_client = self.gh_client or GHClient(token=gh_token)
                gh_res = gh_client.search(query)
                gh_comments = gh_res.comments
                i_urls = gh_res.issue_urls
                errors.extend(gh_res.errors)
            except Exception as e:
                errors.append(f"GitHub Retrieval Error: {str(e)}")

        return RetrievedCommunityData(
            query=query,
            so_answers=so_answers,
            gh_comments=gh_comments,
            question_urls=q_urls,
            issue_urls=i_urls,
            errors=errors,
            total_sources=len(so_answers) + len(gh_comments),
        )
