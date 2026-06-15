"""
Memory helpers — agent→memory-type mappings, scoring, and formatting utilities.

Architecture reference: Section 9.3 — Semantic Search for Context Enrichment

This module provides:
- AGENT_MEMORY_TYPES: which MemoryType categories each agent searches
- Memory scoring and ranking logic (multi-factor relevance scoring)
- Context formatting for prompt injection
- Validity and freshness utilities
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from app.db.enums import MemoryType

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# AGENT → MEMORY TYPE MAPPINGS
# ═══════════════════════════════════════════════════════════════════════════════

# From architecture Section 9.3 — which memory types each agent retrieves.
# Keys = agent name (matches BaseAgent.name and AgentDefinition.name).
# Values = list of MemoryType string values to filter on.

AGENT_MEMORY_TYPES: dict[str, list[str]] = {
    "spec":       [MemoryType.SPEC_TEMPLATE.value],
    "architect":  [MemoryType.ARCHITECTURE_PATTERN.value, MemoryType.SPEC_TEMPLATE.value],
    "frontend":   [MemoryType.CODE_PATTERN.value],
    "backend":    [MemoryType.CODE_PATTERN.value],
    "reviewer":   [MemoryType.REVIEW_FINDING.value],
    "qa":         [MemoryType.CODE_PATTERN.value, MemoryType.BUG_FIX.value],
    "security":   [MemoryType.REVIEW_FINDING.value],
    "devops":     [MemoryType.DEPLOY_CONFIG.value, MemoryType.ARCHITECTURE_PATTERN.value],
    "debug":      [MemoryType.BUG_FIX.value, MemoryType.CODE_PATTERN.value],
    "docs":       [MemoryType.SPEC_TEMPLATE.value],
    "deploy":     [MemoryType.DEPLOY_CONFIG.value],
    "monitor":    [MemoryType.POST_DEPLOY_ISSUE.value, MemoryType.BUG_FIX.value],
}


# ═══════════════════════════════════════════════════════════════════════════════
# MEMORY VALIDITY WINDOWS — default valid_days per memory type
# ═══════════════════════════════════════════════════════════════════════════════

# How long each memory type remains valid (days). None = forever.
MEMORY_VALIDITY_DAYS: dict[str, int | None] = {
    MemoryType.SPEC_TEMPLATE.value:        None,   # templates are evergreen
    MemoryType.ARCHITECTURE_PATTERN.value:  None,   # arch patterns are stable
    MemoryType.CODE_PATTERN.value:          365,    # code patterns may age
    MemoryType.BUG_FIX.value:              180,    # bug fixes become less relevant
    MemoryType.REVIEW_FINDING.value:        90,     # review findings are contextual
    MemoryType.DEPLOY_CONFIG.value:         180,    # deploy configs change
    MemoryType.POST_DEPLOY_ISSUE.value:     90,     # production issues are time-sensitive
}


# ═══════════════════════════════════════════════════════════════════════════════
# MEMORY RESULT DATACLASS
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class MemoryResult:
    """
    A single memory retrieval result with multi-factor scoring.

    Used internally by MemoryService before converting to dicts for agents.
    """
    memory_id: str
    content: str
    memory_type: str
    metadata: dict = field(default_factory=dict)
    similarity: float = 0.0         # Cosine similarity (0.0–1.0)
    access_count: int = 0
    created_at: datetime | None = None
    last_accessed: datetime | None = None
    project_id: str | None = None

    # Computed scores
    relevance_score: float = 0.0    # Final ranking score
    freshness_score: float = 0.0    # Time-based decay
    popularity_score: float = 0.0   # Usage-based boost

    def to_dict(self) -> dict:
        """Convert to plain dict for agent context injection."""
        return {
            "memory_id": self.memory_id,
            "content": self.content,
            "memory_type": self.memory_type,
            "metadata": self.metadata,
            "similarity": round(self.similarity, 4),
            "relevance_score": round(self.relevance_score, 4),
            "access_count": self.access_count,
            "project_id": self.project_id,
        }


# ═══════════════════════════════════════════════════════════════════════════════
# SCORING AND RANKING
# ═══════════════════════════════════════════════════════════════════════════════

# Score weights — tune these to adjust ranking behaviour
WEIGHT_SIMILARITY: float = 0.70    # Semantic relevance (cosine)
WEIGHT_FRESHNESS: float = 0.15     # Newer = better
WEIGHT_POPULARITY: float = 0.15    # Frequently accessed = better

# Freshness decay half-life in days
FRESHNESS_HALF_LIFE_DAYS: float = 30.0

# Popularity cap — avoid runaway scores on very popular memories
POPULARITY_CAP: int = 50


def compute_freshness_score(created_at: datetime | None) -> float:
    """
    Exponential decay based on age.

    Score = 2^(-age_days / half_life)
    - Created today → 1.0
    - Created 30 days ago → 0.5
    - Created 60 days ago → 0.25
    """
    if created_at is None:
        return 0.5  # Unknown age → neutral score

    now = datetime.now(tz=timezone.utc)
    # Ensure timezone-aware comparison
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)
    age_days = max((now - created_at).total_seconds() / 86400, 0)
    return math.pow(2, -age_days / FRESHNESS_HALF_LIFE_DAYS)


def compute_popularity_score(access_count: int) -> float:
    """
    Logarithmic scaling of access count.

    Score = log2(1 + min(access_count, cap)) / log2(1 + cap)
    - 0 accesses → 0.0
    - 50+ accesses → 1.0
    """
    capped = min(access_count, POPULARITY_CAP)
    if capped == 0:
        return 0.0
    return math.log2(1 + capped) / math.log2(1 + POPULARITY_CAP)


def compute_relevance_score(
    similarity: float,
    freshness: float,
    popularity: float,
) -> float:
    """
    Weighted combination of similarity, freshness, and popularity.

    Returns a score in [0.0, 1.0].
    """
    return (
        WEIGHT_SIMILARITY * similarity
        + WEIGHT_FRESHNESS * freshness
        + WEIGHT_POPULARITY * popularity
    )


def score_and_rank(results: list[MemoryResult]) -> list[MemoryResult]:
    """
    Apply multi-factor scoring and sort by relevance descending.

    This is the main ranking function called by MemoryService after
    the raw cosine similarity search returns candidates.
    """
    for r in results:
        r.freshness_score = compute_freshness_score(r.created_at)
        r.popularity_score = compute_popularity_score(r.access_count)
        r.relevance_score = compute_relevance_score(
            r.similarity, r.freshness_score, r.popularity_score,
        )

    results.sort(key=lambda r: r.relevance_score, reverse=True)
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# CONTEXT FORMATTING
# ═══════════════════════════════════════════════════════════════════════════════

def format_memories_for_prompt(
    memories: list[MemoryResult],
    max_total_chars: int = 12_000,
) -> str:
    """
    Format a list of ranked memories into a string suitable for prompt injection.

    Respects a character budget to avoid exceeding context windows.
    Truncates individual memories if needed to stay within budget.
    """
    if not memories:
        return ""

    sections: list[str] = []
    char_budget = max_total_chars
    header = f"## Relevant Past Context ({len(memories)} memories)\n"
    char_budget -= len(header)

    for i, mem in enumerate(memories, 1):
        prefix = (
            f"### Memory {i} "
            f"(type={mem.memory_type}, "
            f"relevance={mem.relevance_score:.2f}, "
            f"similarity={mem.similarity:.2f})\n"
        )
        content = mem.content
        entry_cost = len(prefix) + len(content) + 2  # +2 for newlines

        if entry_cost > char_budget:
            # Truncate content to fit remaining budget
            available = char_budget - len(prefix) - 50  # reserve for truncation notice
            if available > 100:
                content = content[:available] + "\n... [truncated]"
            else:
                break  # No room for more

        sections.append(prefix + content)
        char_budget -= len(prefix) + len(content) + 2

        if char_budget < 100:
            break

    return header + "\n\n".join(sections)


# ═══════════════════════════════════════════════════════════════════════════════
# DEDUPLICATION HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def is_near_duplicate(
    embedding_a: list[float],
    embedding_b: list[float],
    threshold: float = 0.95,
) -> bool:
    """
    Check if two embeddings are near-duplicates via cosine similarity.

    This is a pure-Python implementation for small-batch deduplication
    in the consolidation job. For large-scale dedup, use pgvector directly.
    """
    if len(embedding_a) != len(embedding_b):
        return False

    dot = sum(a * b for a, b in zip(embedding_a, embedding_b))
    norm_a = math.sqrt(sum(a * a for a in embedding_a))
    norm_b = math.sqrt(sum(b * b for b in embedding_b))

    if norm_a == 0 or norm_b == 0:
        return False

    cosine_sim = dot / (norm_a * norm_b)
    return cosine_sim >= threshold


def pick_best_of_duplicates(
    memories: list[MemoryResult],
) -> MemoryResult:
    """
    Given a group of near-duplicate memories, keep the best one.

    Prefers: higher access_count > newer created_at > longer content.
    """
    return max(
        memories,
        key=lambda m: (
            m.access_count,
            m.created_at or datetime.min.replace(tzinfo=timezone.utc),
            len(m.content),
        ),
    )
