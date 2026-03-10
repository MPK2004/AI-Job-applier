"""
Scraper Manager — Orchestrates all job scrapers.

Responsibilities:
    - Run all scrapers concurrently
    - Deduplicate results by URL
    - Apply keyword filtering
    - Apply freshness filtering
    - Save new jobs to database
    - Score jobs using AI compatibility engine (Phase 2)
"""

import asyncio
import re
from pathlib import Path
from typing import List, Optional, Set

import yaml
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from scrapers.base_scraper import BaseScraper, RawJob
from scrapers.greenhouse_scraper import GreenhouseScraper
from scrapers.lever_scraper import LeverScraper
from scrapers.ashby_scraper import AshbyScraper
from scrapers.smartrecruiters_scraper import SmartRecruitersScraper
from scrapers.oraclecloud_scraper import OracleCloudScraper
from scrapers.google_jobs_scraper import GoogleJobsScraper
from database.models import Job
from ai.compatibility_scorer import CompatibilityScorer
from rag.embeddings import EmbeddingEngine
from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)

KEYWORDS_FILE = Path(__file__).parent.parent / "config" / "job_keywords.yaml"


class ScraperManager:
    """
    Orchestrates all scrapers, filters results, and saves to database.

    Usage:
        manager = ScraperManager()
        new_jobs = await manager.run(db_session)
    """

    def __init__(self):
        self.scrapers: List[BaseScraper] = [
            GreenhouseScraper(),
            LeverScraper(),
            AshbyScraper(),
            SmartRecruitersScraper(),
            OracleCloudScraper(),
            GoogleJobsScraper(),
        ]
        self._keywords_config = self._load_keywords()
        self._scorer = None  # Lazy-loaded compatibility scorer

    def _get_scorer(self) -> CompatibilityScorer:
        """Lazy-load the compatibility scorer (loads ML model on first use)."""
        if self._scorer is None:
            logger.info("Initializing AI compatibility scorer...")
            self._scorer = CompatibilityScorer()
            logger.info("Compatibility scorer ready")
        return self._scorer

    def _load_keywords(self) -> dict:
        """Load keyword configuration from YAML file."""
        if not KEYWORDS_FILE.exists():
            logger.warning("Keywords file not found: %s", KEYWORDS_FILE)
            return {}

        with open(KEYWORDS_FILE, "r") as f:
            config = yaml.safe_load(f) or {}

        logger.info(
            "Loaded keywords: %d roles, %d required skills, %d excluded keywords",
            len(config.get("roles", [])),
            len(config.get("required_skills", [])),
            len(config.get("excluded_keywords", [])),
        )
        return config

    def _matches_keywords(self, job: RawJob) -> bool:
        """
        Check if a job matches the keyword configuration.

        A job matches if:
            - Title matches any target role (fuzzy), AND
            - Description does NOT contain excluded keywords
        """
        roles = [r for r in self._keywords_config.get("roles", []) if r]
        excluded = [e for e in self._keywords_config.get("excluded_keywords", []) if e]

        title_lower = job.title.lower()
        desc_lower = (job.description or "").lower()
        combined = f"{title_lower} {desc_lower}"

        # Check excluded keywords first (fast rejection)
        for keyword in excluded:
            if keyword.lower() in combined:
                return False

        # Check if title matches any target role
        if roles:
            title_match = any(role.lower() in title_lower for role in roles)
            if not title_match:
                return False

        return True

    def _passes_freshness_filter(self, job: RawJob) -> bool:
        """
        Check if a job passes the freshness filter.

        Rules:
            - 0-12 hours: priority (always pass)
            - 12-24 hours: good (pass)
            - 24-48 hours: acceptable (pass)
            - >48 hours: stale (reject)
            - No timestamp: treat as fresh (pass) — fallback rule
        """
        age = job.age_hours
        if age is None:
            # Fallback: no timestamp means treat as fresh
            return True

        max_age = settings.job_max_age_hours
        return age <= max_age

    def _deduplicate(self, jobs: List[RawJob]) -> List[RawJob]:
        """Remove duplicate jobs by URL."""
        seen_urls: Set[str] = set()
        unique_jobs = []

        for job in jobs:
            normalized_url = job.url.rstrip("/").lower()
            if normalized_url not in seen_urls:
                seen_urls.add(normalized_url)
                unique_jobs.append(job)

        duplicates_removed = len(jobs) - len(unique_jobs)
        if duplicates_removed > 0:
            logger.info("Removed %d duplicate jobs", duplicates_removed)

        return unique_jobs

    async def _get_existing_urls(self, session: AsyncSession) -> Set[str]:
        """Get all existing job URLs from the database."""
        result = await session.execute(select(Job.url))
        return {row[0].rstrip("/").lower() for row in result.fetchall()}

    async def _save_jobs(
        self, session: AsyncSession, jobs: List[RawJob], existing_urls: Set[str]
    ) -> List[Job]:
        """Save new jobs to the database, skipping existing ones."""
        new_jobs = []

        for raw_job in jobs:
            normalized_url = raw_job.url.rstrip("/").lower()
            if normalized_url in existing_urls:
                continue

            db_job = Job(
                company=raw_job.company,
                title=raw_job.title,
                url=raw_job.url,
                description=raw_job.description,
                source=raw_job.source,
                posted_at=raw_job.posted_at,
                status="new",
            )
            session.add(db_job)
            new_jobs.append(db_job)
            existing_urls.add(normalized_url)

        if new_jobs:
            await session.commit()
            logger.info("Saved %d new jobs to database", len(new_jobs))

        return new_jobs

    async def _score_jobs(
        self, session: AsyncSession, jobs: List[Job], raw_jobs: List[RawJob]
    ) -> List[Job]:
        """
        Score each job using the AI compatibility engine.

        Updates the Job.score field in the database.
        """
        scorer = self._get_scorer()
        embedding_engine = EmbeddingEngine()

        # Build a lookup from URL to RawJob for descriptions
        raw_lookup = {rj.url.rstrip('/').lower(): rj for rj in raw_jobs}

        scored_count = 0
        for job in jobs:
            try:
                raw = raw_lookup.get(job.url.rstrip('/').lower())
                description = raw.description if raw else (job.description or "")
                location = raw.location if raw else ""

                result = scorer.score_job(
                    title=job.title,
                    company=job.company,
                    description=description,
                    location=location,
                )

                job.score = result.score

                # Store the embedding for future resume reuse (Phase 3)
                if description:
                    job_text = f"{job.title} at {job.company}. {description[:2000]}"
                    emb = embedding_engine.embed_text(job_text)
                    job.embedding = EmbeddingEngine.serialize_embedding(emb)

                scored_count += 1

            except Exception as e:
                logger.warning("Failed to score job %s at %s: %s", job.title, job.company, e)
                job.score = 0.0

        if scored_count > 0:
            await session.commit()
            logger.info("Scored %d/%d jobs", scored_count, len(jobs))

        return jobs

    async def run(self, session: AsyncSession) -> List[Job]:
        """
        Run the full scraping pipeline:
            1. Run all scrapers concurrently
            2. Deduplicate by URL
            3. Filter by keywords
            4. Filter by freshness
            5. Save new jobs to database
            6. Score jobs with AI compatibility engine

        Returns:
            List of newly saved Job objects (with scores).
        """
        logger.info("--- Scraper Manager: Starting run ---")

        # Step 1: Run all scrapers concurrently
        tasks = [scraper.scrape() for scraper in self.scrapers]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        all_jobs: List[RawJob] = []
        for i, result in enumerate(results):
            scraper_name = self.scrapers[i].name
            if isinstance(result, Exception):
                logger.error("Scraper '%s' failed: %s", scraper_name, result)
            else:
                logger.info("Scraper '%s' returned %d jobs", scraper_name, len(result))
                all_jobs.extend(result)

        logger.info("Total raw jobs discovered: %d", len(all_jobs))

        if not all_jobs:
            logger.info("No jobs found across all scrapers")
            return []

        # Step 2: Deduplicate
        unique_jobs = self._deduplicate(all_jobs)
        logger.info("After deduplication: %d jobs", len(unique_jobs))

        # Step 3: Keyword filter
        keyword_filtered = [j for j in unique_jobs if self._matches_keywords(j)]
        logger.info(
            "After keyword filter: %d jobs (filtered out %d)",
            len(keyword_filtered),
            len(unique_jobs) - len(keyword_filtered),
        )

        # Step 4: Freshness filter
        fresh_jobs = [j for j in keyword_filtered if self._passes_freshness_filter(j)]
        logger.info(
            "After freshness filter: %d jobs (filtered out %d stale)",
            len(fresh_jobs),
            len(keyword_filtered) - len(fresh_jobs),
        )

        if not fresh_jobs:
            logger.info("No jobs passed all filters")
            return []

        # Step 5: Save to database (skip existing URLs)
        existing_urls = await self._get_existing_urls(session)
        new_jobs = await self._save_jobs(session, fresh_jobs, existing_urls)

        # Step 6: Score jobs with AI compatibility engine
        if new_jobs:
            try:
                new_jobs = await self._score_jobs(session, new_jobs, fresh_jobs)
                high_score = [j for j in new_jobs if (j.score or 0) >= 75]
                logger.info(
                    "Scoring complete: %d total, %d high-score (75+)",
                    len(new_jobs),
                    len(high_score),
                )
            except Exception as e:
                logger.error("AI scoring failed (jobs saved without scores): %s", e)

        logger.info(
            "--- Scraper Manager: Complete. %d new jobs saved ---", len(new_jobs)
        )
        return new_jobs
