"""
Greenhouse ATS Scraper.

Greenhouse exposes a public JSON API at:
    https://boards-api.greenhouse.io/v1/boards/{company}/jobs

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

# Company list file
COMPANIES_FILE = Path(__file__).parent.parent / "data" / "companies" / "greenhouse.txt"

# Greenhouse API base URL
API_BASE = "https://boards-api.greenhouse.io/v1/boards"


class GreenhouseScraper(BaseScraper):
    """Scrapes job postings from Greenhouse ATS API."""

    @property
    def name(self) -> str:
        return "Greenhouse"

    def _load_companies(self) -> List[str]:
        """Load company slugs from the company list file."""
        if not COMPANIES_FILE.exists():
            logger.warning("Greenhouse company list not found: %s", COMPANIES_FILE)
            return []

        companies = []
        with open(COMPANIES_FILE, "r") as f:
            for line in f:
                slug = line.strip()
                if slug and not slug.startswith("#"):
                    companies.append(slug)

        logger.info("Loaded %d Greenhouse companies", len(companies))
        return companies

    async def _fetch_company_jobs(
        self, client: httpx.AsyncClient, company: str
    ) -> List[RawJob]:
        """Fetch all jobs for a single company from Greenhouse API."""
        url = f"{API_BASE}/{company}/jobs"
        jobs = []

        try:
            response = await client.get(url, params={"content": "true"}, timeout=15)

            if response.status_code == 404:
                # Company board does not exist or was removed
                return []

            response.raise_for_status()
            data = response.json()

            for job_data in data.get("jobs", []):
                # Parse the posted date
                posted_at = None
                updated_at = job_data.get("updated_at")
                if updated_at:
                    try:
                        posted_at = datetime.datetime.fromisoformat(
                            updated_at.replace("Z", "+00:00")
                        ).replace(tzinfo=None)
                    except (ValueError, TypeError):
                        pass

                # Extract location
                location = ""
                loc_data = job_data.get("location", {})
                if isinstance(loc_data, dict):
                    location = loc_data.get("name", "")

                # Build the job URL
                job_url = job_data.get("absolute_url", "")
                if not job_url:
                    job_id = job_data.get("id", "")
                    job_url = f"https://boards.greenhouse.io/{company}/jobs/{job_id}"

                # Extract description (HTML content)
                description = job_data.get("content", "")

                jobs.append(
                    RawJob(
                        title=job_data.get("title", "Unknown"),
                        company=company,
                        url=job_url,
                        description=description,
                        source="greenhouse",
                        posted_at=posted_at,
                        location=location,
                        metadata={
                            "job_id": job_data.get("id"),
                            "departments": [
                                d.get("name", "")
                                for d in job_data.get("departments", [])
                            ],
                        },
                    )
                )

        except httpx.TimeoutException:
            logger.warning("Timeout fetching Greenhouse jobs for: %s", company)
        except httpx.HTTPStatusError as e:
            logger.warning(
                "HTTP error fetching Greenhouse jobs for %s: %s", company, e.response.status_code
            )
        except Exception as e:
            logger.error("Unexpected error fetching Greenhouse jobs for %s: %s", company, e)

        return jobs

    async def scrape(self) -> List[RawJob]:
        """Scrape all companies in the Greenhouse company list."""
        companies = self._load_companies()
        if not companies:
            logger.warning("No Greenhouse companies to scrape")
            return []

        all_jobs = []
        async with httpx.AsyncClient() as client:
            # Run company fetches concurrently in batches of 20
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

                # Small delay between batches to be respectful
                if i + batch_size < len(companies):
                    await asyncio.sleep(1)

        logger.info("Greenhouse scraper found %d jobs from %d companies", len(all_jobs), len(companies))
        return all_jobs
