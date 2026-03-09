"""
Ashby ATS Scraper.

Ashby uses a GraphQL-like API endpoint:
    https://api.ashbyhq.com/posting-api/job-board/{company}

Returns JSON with job postings. No authentication required.
"""

import asyncio
import datetime
from pathlib import Path
from typing import List

import httpx

from scrapers.base_scraper import BaseScraper, RawJob
from utils.logger import get_logger

logger = get_logger(__name__)

COMPANIES_FILE = Path(__file__).parent.parent / "data" / "companies" / "ashby.txt"
API_BASE = "https://api.ashbyhq.com/posting-api/job-board"


class AshbyScraper(BaseScraper):
    """Scrapes job postings from Ashby ATS API."""

    @property
    def name(self) -> str:
        return "Ashby"

    def _load_companies(self) -> List[str]:
        """Load company slugs from the company list file."""
        if not COMPANIES_FILE.exists():
            logger.warning("Ashby company list not found: %s", COMPANIES_FILE)
            return []

        companies = []
        with open(COMPANIES_FILE, "r") as f:
            for line in f:
                slug = line.strip()
                if slug and not slug.startswith("#"):
                    companies.append(slug)

        logger.info("Loaded %d Ashby companies", len(companies))
        return companies

    async def _fetch_company_jobs(
        self, client: httpx.AsyncClient, company: str
    ) -> List[RawJob]:
        """Fetch all jobs for a single company from Ashby API."""
        url = f"{API_BASE}/{company}"
        jobs = []

        try:
            response = await client.get(url, timeout=15)

            if response.status_code == 404:
                return []

            response.raise_for_status()
            data = response.json()

            for job_data in data.get("jobs", []):
                posted_at = None
                published_at = job_data.get("publishedAt")
                if published_at:
                    try:
                        posted_at = datetime.datetime.fromisoformat(
                            published_at.replace("Z", "+00:00")
                        ).replace(tzinfo=None)
                    except (ValueError, TypeError):
                        pass

                location = job_data.get("location", "")
                if isinstance(location, dict):
                    location = location.get("name", "")

                job_url = job_data.get("jobUrl", "")
                if not job_url:
                    job_id = job_data.get("id", "")
                    job_url = f"https://jobs.ashbyhq.com/{company}/{job_id}"

                jobs.append(
                    RawJob(
                        title=job_data.get("title", "Unknown"),
                        company=company,
                        url=job_url,
                        description=job_data.get("descriptionHtml", ""),
                        source="ashby",
                        posted_at=posted_at,
                        location=location if isinstance(location, str) else "",
                        metadata={
                            "job_id": job_data.get("id"),
                            "department": job_data.get("department", ""),
                            "team": job_data.get("team", ""),
                            "employment_type": job_data.get("employmentType", ""),
                        },
                    )
                )

        except httpx.TimeoutException:
            logger.warning("Timeout fetching Ashby jobs for: %s", company)
        except httpx.HTTPStatusError as e:
            logger.warning(
                "HTTP error fetching Ashby jobs for %s: %s", company, e.response.status_code
            )
        except Exception as e:
            logger.error("Unexpected error fetching Ashby jobs for %s: %s", company, e)

        return jobs

    async def scrape(self) -> List[RawJob]:
        """Scrape all companies in the Ashby company list."""
        companies = self._load_companies()
        if not companies:
            logger.warning("No Ashby companies to scrape")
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

        logger.info("Ashby scraper found %d jobs from %d companies", len(all_jobs), len(companies))
        return all_jobs
