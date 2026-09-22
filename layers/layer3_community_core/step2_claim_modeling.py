"""
step2_claim_modeling.py — Layer 3 Step 2: Claim and Report Modeling.
Structures raw text into atomic claims, technical assertions, code solutions, and contributor reports.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import re
import hashlib


@dataclass
class AtomicClaim:
    claim_id: str
    text: str
    claim_type: str  # "solution", "root_cause", "workaround", "caveat", "recommendation"
    source_platform: str  # "stackoverflow" or "github"
    source_id: str
    source_url: str
    author_name: str
    code_snippets: List[str] = field(default_factory=list)
    confidence: float = 0.5


@dataclass
class ContributorReport:
    report_id: str
    platform: str
    source_title: str
    source_url: str
    author_name: str
    full_body: str
    claims: List[AtomicClaim] = field(default_factory=list)
    is_accepted_or_resolution: bool = False
    raw_score: int = 0
    tags_or_labels: List[str] = field(default_factory=list)


class ClaimReportModeler:
    """Step 2: Model atomic technical claims and contributor reports from raw community posts."""

    def model_reports(self, so_answers: list, gh_comments: list) -> List[ContributorReport]:
        reports: List[ContributorReport] = []

        # Model SO answers
        for ans in so_answers:
            report_id = f"so_{ans.answer_id}"
            claims = self._extract_claims_from_text(
                text=ans.body,
                platform="stackoverflow",
                source_id=report_id,
                source_url=ans.question_url,
                author=ans.author_name,
                is_accepted=ans.is_accepted,
            )
            reports.append(
                ContributorReport(
                    report_id=report_id,
                    platform="stackoverflow",
                    source_title=ans.question_title,
                    source_url=ans.question_url,
                    author_name=ans.author_name,
                    full_body=ans.body,
                    claims=claims,
                    is_accepted_or_resolution=ans.is_accepted,
                    raw_score=ans.score,
                    tags_or_labels=ans.question_tags,
                )
            )

        # Model GitHub comments
        for com in gh_comments:
            report_id = f"gh_{com.comment_id}"
            claims = self._extract_claims_from_text(
                text=com.body,
                platform="github",
                source_id=report_id,
                source_url=com.issue_url,
                author=com.author_name,
                is_accepted=com.is_resolution,
            )
            reports.append(
                ContributorReport(
                    report_id=report_id,
                    platform="github",
                    source_title=com.issue_title,
                    source_url=com.issue_url,
                    author_name=com.author_name,
                    full_body=com.body,
                    claims=claims,
                    is_accepted_or_resolution=com.is_resolution,
                    raw_score=com.score,
                    tags_or_labels=com.issue_labels,
                )
            )

        return reports

    def _extract_claims_from_text(
        self, text: str, platform: str, source_id: str, source_url: str, author: str, is_accepted: bool
    ) -> List[AtomicClaim]:
        claims: List[AtomicClaim] = []
        # Extract code blocks
        code_blocks = re.findall(r"```(?:[a-zA-Z0-9_-]+)?\n?(.*?)```", text, flags=re.DOTALL)
        if not code_blocks:
            code_blocks = re.findall(r"`([^`]+)`", text)

        # Split into paragraphs or sentences
        paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 20]
        if not paragraphs:
            paragraphs = [text[:200]] if text else ["General solution provided."]

        for i, para in enumerate(paragraphs[:4]):
            clean_para = re.sub(r"```.*?```", "", para, flags=re.DOTALL).strip()
            if not clean_para:
                continue

            # Classify claim type
            para_lower = clean_para.lower()
            if any(k in para_lower for k in ["cause", "because", "happens when", "reason"]):
                claim_type = "root_cause"
            elif any(k in para_lower for k in ["warn", "caution", "avoid", "deprecated", "note that", "bug"]):
                claim_type = "caveat"
            elif any(k in para_lower for k in ["workaround", "temporary", "quick fix"]):
                claim_type = "workaround"
            elif any(k in para_lower for k in ["recommend", "best practice", "should use", "prefer"]):
                claim_type = "recommendation"
            else:
                claim_type = "solution"

            claim_hash = hashlib.md5(f"{source_id}_{i}_{clean_para[:40]}".encode()).hexdigest()[:8]
            claim_id = f"claim_{claim_hash}"

            claims.append(
                AtomicClaim(
                    claim_id=claim_id,
                    text=clean_para[:350],
                    claim_type=claim_type,
                    source_platform=platform,
                    source_id=source_id,
                    source_url=source_url,
                    author_name=author,
                    code_snippets=code_blocks[:2],
                    confidence=0.8 if is_accepted else 0.5,
                )
            )

        return claims
