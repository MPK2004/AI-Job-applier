"""
Job Compatibility Scorer.

Scores how compatible a job posting is with the candidate's resume
using a combination of:
    1. Embedding similarity (semantic match)
    2. Keyword overlap (skills match)
    3. Heuristic adjustments (location, experience level)

The score is 0-100, where:
    - 80+: Excellent match, auto-apply
    - 60-79: Good match, worth applying
    - 40-59: Partial match, review manually
    - <40: Poor match, skip
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set

import yaml

from rag.embeddings import EmbeddingEngine
from rag.resume_chunks import ResumeChunker
from utils.logger import get_logger

logger = get_logger(__name__)

KEYWORDS_FILE = Path(__file__).parent.parent / "config" / "job_keywords.yaml"


@dataclass
class CompatibilityResult:
    """Result of scoring a job against the candidate's resume."""

    score: int  # 0-100 overall score
    semantic_score: float  # Cosine similarity (0-1)
    skill_match_score: float  # Keyword overlap ratio (0-1)
    matched_skills: List[str]  # Skills found in both resume and job
    missing_skills: List[str]  # Skills in job but not in resume
    location_match: bool  # Does location match preferences?
    experience_match: bool  # Does experience level match?
    apply_recommendation: str  # "yes", "maybe", "no"
    reasoning: str  # Human-readable explanation


class CompatibilityScorer:
    """
    Scores job compatibility using embeddings + keyword matching.

    This is the Phase 2 scoring engine. In Phase 3+, LLM evaluation
    will be added for deeper analysis.
    """

    def __init__(self):
        self._embedding_engine = EmbeddingEngine()
        self._resume_chunker = ResumeChunker()
        self._resume_embedding = None
        self._resume_skills: Optional[Set[str]] = None
        self._keywords_config = self._load_keywords()

    def _load_keywords(self) -> dict:
        """Load keyword configuration."""
        if not KEYWORDS_FILE.exists():
            return {}
        with open(KEYWORDS_FILE, "r") as f:
            return yaml.safe_load(f) or {}

    def _get_resume_embedding(self):
        """Get or compute the resume embedding (cached)."""
        if self._resume_embedding is None:
            resume_text = self._resume_chunker.get_experience_context()
            if not resume_text:
                logger.warning("No resume content available for embedding")
                return None
            self._resume_embedding = self._embedding_engine.embed_text(resume_text)
            logger.info("Resume embedding computed (dimension: %d)", len(self._resume_embedding))
        return self._resume_embedding

    def _get_resume_skills(self) -> Set[str]:
        """Extract skills mentioned in the resume."""
        if self._resume_skills is None:
            skills_text = self._resume_chunker.get_section("skills") or ""
            experience_text = self._resume_chunker.get_experience_context() or ""
            combined = f"{skills_text} {experience_text}".lower()

            # Collect all known skills from config
            all_skills = set()
            for key in ("required_skills", "preferred_skills"):
                for skill in self._keywords_config.get(key, []):
                    all_skills.add(skill.lower())

            # Check which skills appear in the resume
            self._resume_skills = {
                skill for skill in all_skills if skill in combined
            }
            logger.info("Resume skills detected: %s", self._resume_skills)

        return self._resume_skills

    def _extract_job_skills(self, description: str) -> Set[str]:
        """Extract known skills mentioned in a job description."""
        desc_lower = description.lower()

        all_skills = set()
        for key in ("required_skills", "preferred_skills"):
            for skill in self._keywords_config.get(key, []):
                all_skills.add(skill.lower())

        return {skill for skill in all_skills if skill in desc_lower}

    def _check_location(self, job_location: str) -> bool:
        """Check if job location matches preferences."""
        preferred = self._keywords_config.get("preferred_locations", [])
        if not preferred:
            return True  # No preference = all locations OK

        location_lower = job_location.lower()
        return any(pref.lower() in location_lower for pref in preferred)

    def _check_experience_level(self, description: str) -> bool:
        """Check if the job's experience requirements are acceptable."""
        acceptable = self._keywords_config.get("experience_levels", [])
        if not acceptable:
            return True

        desc_lower = description.lower()

        # Check for excessive experience requirements
        excessive_patterns = [
            r"(\d+)\+?\s*years",
            r"(\d+)\+?\s*yrs",
        ]
        for pattern in excessive_patterns:
            matches = re.findall(pattern, desc_lower)
            for match in matches:
                years = int(match)
                if years > 5:
                    return False

        # Check if any acceptable level is mentioned
        return any(level.lower() in desc_lower for level in acceptable)

    def _clean_description(self, description: str) -> str:
        """Clean HTML and formatting from job description."""
        # Remove HTML tags
        text = re.sub(r"<[^>]+>", " ", description)
        # Remove excessive whitespace
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def score_job(
        self,
        title: str,
        company: str,
        description: str,
        location: str = "",
    ) -> CompatibilityResult:
        """
        Score a job's compatibility with the candidate's resume.

        Args:
            title: Job title.
            company: Company name.
            description: Job description text (can contain HTML).
            location: Job location string.

        Returns:
            CompatibilityResult with score 0-100 and details.
        """
        clean_desc = self._clean_description(description)
        reasoning_parts = []

        # --- 1. Semantic Similarity (40% of score) ---
        semantic_score = 0.0
        resume_emb = self._get_resume_embedding()
        if resume_emb is not None and clean_desc:
            job_text = f"{title} at {company}. {clean_desc[:2000]}"
            job_emb = self._embedding_engine.embed_text(job_text)
            semantic_score = self._embedding_engine.cosine_similarity(resume_emb, job_emb)
            semantic_score = max(0, semantic_score)  # Clamp to [0, 1]
            reasoning_parts.append(
                f"Semantic similarity: {semantic_score:.2f}"
            )
        else:
            reasoning_parts.append("Semantic similarity: N/A (no resume or description)")

        # --- 2. Skill Match (40% of score) ---
        resume_skills = self._get_resume_skills()
        job_skills = self._extract_job_skills(clean_desc)

        matched_skills = list(resume_skills & job_skills)
        missing_skills = list(job_skills - resume_skills)

        if job_skills:
            skill_match_score = len(matched_skills) / len(job_skills)
        else:
            skill_match_score = 0.5  # No skills detected = neutral
        reasoning_parts.append(
            f"Skill match: {len(matched_skills)}/{len(job_skills)} "
            f"({skill_match_score:.0%})"
        )

        # --- 3. Location match (10% of score) ---
        location_match = self._check_location(location)
        location_score = 1.0 if location_match else 0.3
        reasoning_parts.append(
            f"Location: {'match' if location_match else 'no match'} ({location or 'not specified'})"
        )

        # --- 4. Experience level (10% of score) ---
        experience_match = self._check_experience_level(clean_desc)
        experience_score = 1.0 if experience_match else 0.2
        reasoning_parts.append(
            f"Experience level: {'compatible' if experience_match else 'may require too much experience'}"
        )

        # --- Combine scores ---
        weighted_score = (
            semantic_score * 0.40
            + skill_match_score * 0.40
            + location_score * 0.10
            + experience_score * 0.10
        )

        # Scale to 0-100
        final_score = int(min(100, max(0, weighted_score * 100)))

        # Determine recommendation
        if final_score >= 75:
            apply_rec = "yes"
        elif final_score >= 50:
            apply_rec = "maybe"
        else:
            apply_rec = "no"

        reasoning = " | ".join(reasoning_parts)

        result = CompatibilityResult(
            score=final_score,
            semantic_score=semantic_score,
            skill_match_score=skill_match_score,
            matched_skills=sorted(matched_skills),
            missing_skills=sorted(missing_skills),
            location_match=location_match,
            experience_match=experience_match,
            apply_recommendation=apply_rec,
            reasoning=reasoning,
        )

        logger.info(
            "Scored job: %s at %s -> %d (%s) [matched: %s] [missing: %s]",
            title,
            company,
            final_score,
            apply_rec,
            ", ".join(matched_skills[:5]) if matched_skills else "none",
            ", ".join(missing_skills[:5]) if missing_skills else "none",
        )

        return result
