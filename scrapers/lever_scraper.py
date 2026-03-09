"""
Lever ATS Scraper.

Lever exposes a public JSON API at:
    https://api.lever.co/v0/postings/{company}

No authentication required. Returns structured JSON with job listings.
"""

import asyncio
import datetime
from pathlib import Path
from typing import List

import httpx

from scrapers.base_scraper import BaseScraper, RawJob
from utils.logger import get_logger

logger = get_logger(__name__)

COMPANIES_FILE = Path(__file__).parent.parent / "data" / "companies" / "lever.txt"
API_BASE = "https://api.lever.co/v0/postings"


class LeverScraper(BaseScraper):
    """Scrapes job postings from Lever ATS API."""

    @property
    def name(self) -> str:
        return "Lever"

    def _load_companies(self) -> List[str]:
        """Load company slugs from the company list file."""
        if not COMPANIES_FILE.exists():
            logger.warning("Lever company list not found: %s", COMPANIES_FILE)
            return []

        companies = []
        with open(COMPANIES_FILE, "r") as f:
            for line in f:
                slug = line.strip()
                if slug and not slug.startswith("#"):
                    companies.append(slug)

        logger.info("Loaded %d Lever companies", len(companies))
        return companies

    async def _fetch_company_jobs(
        self, client: httpx.AsyncClient, company: str
    ) -> List[RawJob]:
        """Fetch all jobs for a single company from Lever API."""
        url = f"{API_BASE}/{company}"
        jobs = []

        try:
            response = await client.get(url, timeout=15)

            if response.status_code == 404:
                return []

            response.raise_for_status()
            postings = response.json()

            if not isinstance(postings, list):
                return []

            for posting in postings:
                # Parse created timestamp (Unix milliseconds)
                posted_at = None
                created_at_ms = posting.get("createdAt")
                if created_at_ms:
                    try:
                        posted_at = datetime.datetime.utcfromtimestamp(
                            created_at_ms / 1000
                        )
                    except (ValueError, TypeError, OSError):
                        pass

                # Extract location
                categories = posting.get("categories", {})
                location = categories.get("location", "")

                # Build description from lists
                description_parts = []
                lists_data = posting.get("lists", [])
                for section in lists_data:
                    text = section.get("text", "")
                    content = section.get("content", "")
                    if text:
                        description_parts.append(text)
                    if content:
                        description_parts.append(content)

                # Also include the opening description
                description_html = posting.get("descriptionPlain", "")
                additional = posting.get("additionalPlain", "")
                full_description = "\n".join(
                    filter(None, [description_html, additional] + description_parts)
                )

                job_url = posting.get("hostedUrl", "")
                if not job_url:
                    job_url = posting.get("applyUrl", "")

                jobs.append(
                    RawJob(
                        title=posting.get("text", "Unknown"),
                        company=company,
                        url=job_url,
                        description=full_description,
                        source="lever",
                        posted_at=posted_at,
                        location=location,
                        metadata={
                            "job_id": posting.get("id"),
                            "team": categories.get("team", ""),
                            "department": categories.get("department", ""),
                            "commitment": categories.get("commitment", ""),
                        },
                    )
                )

        except httpx.TimeoutException:
            logger.warning("Timeout fetching Lever jobs for: %s", company)
        except httpx.HTTPStatusError as e:
            logger.warning(
                "HTTP error fetching Lever jobs for %s: %s", company, e.response.status_code
            )
        except Exception as e:
            logger.error("Unexpected error fetching Lever jobs for %s: %s", company, e)

        return jobs

    async def scrape(self) -> List[RawJob]:
        """Scrape all companies in the Lever company list."""
        companies = self._load_companies()
        if not companies:
            logger.warning("No Lever companies to scrape")
            return []

        all_jobs = []
        async with httpx.AsyncClient() as client:
            batch_size = 20
            for i in range(0, len(companies), batch_size):
                batch = companies[i : i + batch_size]
                tasks = [self._fetch_company_jobs(client, c) for c in batch]
                results = await asyncio.gather(*tasks, return_exceptions=True)

                for result in results:
                    if isinstance(result, list):
                        all_jobs.extend(result)
                    elif isinstance(result, Exception):
                        logger.error("Batch scrape error: %s", result)

                if i + batch_size < len(companies):
                    await asyncio.sleep(1)

        logger.info("Lever scraper found %d jobs from %d companies", len(all_jobs), len(companies))
        return all_jobs
