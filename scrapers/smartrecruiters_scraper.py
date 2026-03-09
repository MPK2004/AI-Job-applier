"""
SmartRecruiters Scraper.

SmartRecruiters exposes a public API at:
    https://api.smartrecruiters.com/v1/companies/{company}/postings

Returns JSON job listings. No authentication required.
"""

import asyncio
import datetime
from pathlib import Path
from typing import List

import httpx

from scrapers.base_scraper import BaseScraper, RawJob
from utils.logger import get_logger

logger = get_logger(__name__)

COMPANIES_FILE = Path(__file__).parent.parent / "data" / "companies" / "smartrecruiters.txt"
API_BASE = "https://api.smartrecruiters.com/v1/companies"


class SmartRecruitersScraper(BaseScraper):
    """Scrapes job postings from SmartRecruiters API."""

    @property
    def name(self) -> str:
        return "SmartRecruiters"

    def _load_companies(self) -> List[str]:
        """Load company IDs from the company list file."""
        if not COMPANIES_FILE.exists():
            logger.warning("SmartRecruiters company list not found: %s", COMPANIES_FILE)
            return []

        companies = []
        with open(COMPANIES_FILE, "r") as f:
            for line in f:
                slug = line.strip()
                if slug and not slug.startswith("#"):
                    companies.append(slug)

        logger.info("Loaded %d SmartRecruiters companies", len(companies))
        return companies

    async def _fetch_company_jobs(
        self, client: httpx.AsyncClient, company: str
    ) -> List[RawJob]:
        """Fetch all jobs for a single company from SmartRecruiters API."""
        url = f"{API_BASE}/{company}/postings"
        jobs = []
        offset = 0
        limit = 100

        try:
            while True:
                response = await client.get(
                    url,
                    params={"offset": offset, "limit": limit},
                    timeout=15,
                )

                if response.status_code == 404:
                    break

                response.raise_for_status()
                data = response.json()

                content = data.get("content", [])
                if not content:
                    break

                for posting in content:
                    posted_at = None
                    released_date = posting.get("releasedDate")
                    if released_date:
                        try:
                            posted_at = datetime.datetime.fromisoformat(
                                released_date.replace("Z", "+00:00")
                            ).replace(tzinfo=None)
                        except (ValueError, TypeError):
                            pass

                    # Build location string
                    location_data = posting.get("location", {})
                    location_parts = []
                    if location_data.get("city"):
                        location_parts.append(location_data["city"])
                    if location_data.get("region"):
                        location_parts.append(location_data["region"])
                    if location_data.get("country"):
                        location_parts.append(location_data["country"])
                    location = ", ".join(location_parts)

                    # Build apply URL
                    company_data = posting.get("company", {})
                    company_name = company_data.get("name", company)
                    job_id = posting.get("id", "")
                    job_url = f"https://jobs.smartrecruiters.com/{company}/{job_id}"

                    # Extract description from the job details
                    sections = posting.get("jobAd", {}).get("sections", {})
                    description_parts = []
                    for section_key in ["companyDescription", "jobDescription", "qualifications", "additionalInformation"]:
                        section = sections.get(section_key, {})
                        text = section.get("text", "")
                        if text:
                            description_parts.append(text)

                    jobs.append(
                        RawJob(
                            title=posting.get("name", "Unknown"),
                            company=company_name,
                            url=job_url,
                            description="\n".join(description_parts),
                            source="smartrecruiters",
                            posted_at=posted_at,
                            location=location,
                            metadata={
                                "job_id": job_id,
                                "department": posting.get("department", {}).get("label", ""),
                                "experience_level": posting.get("experienceLevel", {}).get("name", ""),
                                "type_of_employment": posting.get("typeOfEmployment", {}).get("name", ""),
                            },
                        )
                    )

                # Check if there are more pages
                total_found = data.get("totalFound", 0)
                offset += limit
                if offset >= total_found:
                    break

        except httpx.TimeoutException:
            logger.warning("Timeout fetching SmartRecruiters jobs for: %s", company)
        except httpx.HTTPStatusError as e:
            logger.warning(
                "HTTP error fetching SmartRecruiters jobs for %s: %s",
                company,
                e.response.status_code,
            )
        except Exception as e:
            logger.error(
                "Unexpected error fetching SmartRecruiters jobs for %s: %s", company, e
            )

        return jobs

    async def scrape(self) -> List[RawJob]:
        """Scrape all companies in the SmartRecruiters company list."""
        companies = self._load_companies()
        if not companies:
            logger.warning("No SmartRecruiters companies to scrape")
            return []

        all_jobs = []
        async with httpx.AsyncClient() as client:
            batch_size = 10  # Smaller batches since SR can have many pages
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

        logger.info(
            "SmartRecruiters scraper found %d jobs from %d companies",
            len(all_jobs),
            len(companies),
        )
        return all_jobs
