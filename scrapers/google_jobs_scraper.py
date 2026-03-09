"""
Google Search Job Discovery (Backup Scraper).

Uses googlesearch-python to discover job postings via Google search operators.
This is a BACKUP method — ATS APIs are the primary source.

IMPORTANT: Google will block excessive queries. This scraper uses:
    - 8-15 second delays between searches
    - Limited number of queries per run
    - Only runs every 6 hours (not every 10 minutes)
"""

import asyncio
import random
from typing import List

from scrapers.base_scraper import BaseScraper, RawJob
from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)

# Search query templates — {keyword} gets replaced with job titles
SEARCH_QUERIES = [
    'site:jobs.lever.co "{keyword}"',
    'site:boards.greenhouse.io "{keyword}"',
    'site:jobs.ashbyhq.com "{keyword}"',
    'site:jobs.smartrecruiters.com "{keyword}"',
]


class GoogleJobsScraper(BaseScraper):
    """Discovers job postings via Google search operators (backup method)."""

    @property
    def name(self) -> str:
        return "Google Search"

    async def scrape(self) -> List[RawJob]:
        """
        Run Google search queries to find job URLs.

        This scraper only finds URLs — it does not fetch full descriptions.
        The URLs it finds will often be picked up by the ATS scrapers anyway.
        """
        if not settings.google_search_enabled:
            logger.info("Google search scraper is disabled")
            return []

        try:
            from googlesearch import search as google_search
        except ImportError:
            logger.error(
                "googlesearch-python not installed. "
                "Run: pip install googlesearch-python"
            )
            return []

        # Load keywords from config
        import yaml
        from pathlib import Path

        keywords_file = Path(__file__).parent.parent / "config" / "job_keywords.yaml"
        if not keywords_file.exists():
            logger.warning("Job keywords file not found: %s", keywords_file)
            return []

        with open(keywords_file, "r") as f:
            keywords_config = yaml.safe_load(f)

        roles = keywords_config.get("roles", [])
        if not roles:
            logger.warning("No roles defined in job_keywords.yaml")
            return []

        all_jobs = []
        delay = settings.google_search_delay_seconds

        # Limit to first 5 roles and 2 search templates to avoid rate limiting
        search_roles = roles[:5]
        search_templates = SEARCH_QUERIES[:2]

        for role in search_roles:
            for template in search_templates:
                query = template.format(keyword=role)
                logger.info("Google search: %s", query)

                try:
                    # googlesearch-python is synchronous, run in thread
                    results = await asyncio.get_event_loop().run_in_executor(
                        None,
                        lambda q=query: list(google_search(q, num_results=10)),
                    )

                    for url in results:
                        # Determine source from URL
                        source = "google"
                        if "lever.co" in url:
                            source = "lever"
                        elif "greenhouse.io" in url:
                            source = "greenhouse"
                        elif "ashbyhq.com" in url:
                            source = "ashby"
                        elif "smartrecruiters.com" in url:
                            source = "smartrecruiters"

                        all_jobs.append(
                            RawJob(
                                title=role,  # Best guess from search query
                                company="unknown",  # Will be enriched later
                                url=url,
                                description="",  # Not available from search
                                source=source,
                                posted_at=None,  # Treat as fresh (fallback rule)
                                location="",
                            )
                        )

                except Exception as e:
                    logger.warning("Google search failed for query '%s': %s", query, e)

                # Delay between queries to avoid rate limiting
                sleep_time = delay + random.uniform(0, 5)
                logger.info("Sleeping %.1f seconds before next Google query", sleep_time)
                await asyncio.sleep(sleep_time)

        logger.info("Google search scraper found %d URLs", len(all_jobs))
        return all_jobs
