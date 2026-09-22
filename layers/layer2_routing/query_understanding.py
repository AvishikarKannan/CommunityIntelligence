"""
query_understanding.py — Layer 2: Query Understanding.
Captures conversation context and analyzes query details (intent, domain, entity type).
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import re


@dataclass
class QueryUnderstandingResult:
    original_query: str
    intent: str  # "Troubleshooting / Error", "Syntax / API Usage", "Architecture / Design", "General / Conceptual"
    domain: str  # e.g., "Python", "JavaScript", "Docker", "Database", "General SE"
    entity_types: List[str]  # e.g., ["Exception", "Library", "CLI", "Framework"]
    detected_entities: List[str]
    is_technical: bool
    context_tags: List[str] = field(default_factory=list)


class QueryUnderstandingEngine:
    """Layer 2: Extract technical intent, domain, and entity features from natural language queries."""

    DOMAIN_KEYWORDS = {
        "Python": ["python", "pip", "django", "flask", "fastapi", "pandas", "numpy", "asyncio", "pytest"],
        "JavaScript/TypeScript": ["javascript", "js", "typescript", "ts", "react", "node", "npm", "vue", "nextjs", "angular"],
        "Docker/DevOps": ["docker", "docker-compose", "kubernetes", "k8s", "container", "ci/cd", "github actions"],
        "Databases/SQL": ["sql", "postgres", "postgresql", "mysql", "mongodb", "redis", "sqlite", "prisma", "sqlalchemy"],
        "Rust/Go/C++": ["rust", "golang", "go", "c++", "cpp", "cargo", "pointers", "concurrency"],
        "Git/GitHub": ["git", "github", "merge conflict", "rebase", "branch", "commit", "pr"],
    }

    INTENT_PATTERNS = {
        "Troubleshooting / Error": [r"error", r"exception", r"traceback", r"failed", r"crash", r"issue", r"cannot", r"bug", r"undefined", r"not working"],
        "Syntax / API Usage": [r"how to", r"how do i", r"syntax", r"method", r"function", r"example", r"convert", r"parse", r"format"],
        "Architecture / Design": [r"best practice", r"architecture", r"pattern", r"design", r"structure", r"scalability", r"comparison", r"vs"],
    }

    def analyze(self, query: str, context: Optional[Dict[str, Any]] = None) -> QueryUnderstandingResult:
        q_clean = query.strip()
        q_lower = q_clean.lower()

        # Domain classification
        detected_domain = "General SE"
        context_tags = []
        for domain, keywords in self.DOMAIN_KEYWORDS.items():
            for kw in keywords:
                if re.search(rf"\b{re.escape(kw)}\b", q_lower):
                    detected_domain = domain
                    context_tags.append(kw)

        # Intent classification
        detected_intent = "General / Conceptual"
        for intent, patterns in self.INTENT_PATTERNS.items():
            if any(re.search(p, q_lower) for p in patterns):
                detected_intent = intent
                break

        # Entity extraction
        entity_types = []
        detected_entities = []

        # Check for error patterns
        error_match = re.findall(r"([A-Z][a-zA-Z]*(?:Error|Exception|Warning|Fault|Crash))", q_clean)
        if error_match:
            entity_types.append("Exception")
            detected_entities.extend(error_match)

        # Check for CLI commands / flags
        cli_match = re.findall(r"(--[a-zA-Z0-9_-]+|\b(?:pip|npm|docker|git|cargo|kubectl)\s+[a-z]+)", q_clean)
        if cli_match:
            entity_types.append("CLI Command / Flag")
            detected_entities.extend(cli_match)

        # Check if clearly non-technical
        non_technical_phrases = ["weather", "capital of", "recipe", "who is", "president", "tell me a joke", "movie"]
        is_technical = not any(phrase in q_lower for phrase in non_technical_phrases)

        return QueryUnderstandingResult(
            original_query=q_clean,
            intent=detected_intent,
            domain=detected_domain,
            entity_types=list(set(entity_types)),
            detected_entities=list(set(detected_entities)),
            is_technical=is_technical,
            context_tags=list(set(context_tags)),
        )
