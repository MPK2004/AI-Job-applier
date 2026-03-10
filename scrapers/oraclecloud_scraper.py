"""
Oracle Cloud HCM ATS Scraper.

Oracle Cloud HCM uses a REST API for job searching:
    Base URL: https://{domain}.fa.{region}.oraclecloud.com
    API: /hcmRestApi/resources/latest/recruitingCEJobRequisitions
    UI:  /hcmUI/CandidateExperience/en/sites/{siteName}/

Many large enterprises and Indian IT companies use Oracle Cloud HCM.
"""

import asyncio
import datetime
from pathlib import Path
from typing import List, Optional, Tuple

import httpx

from scrapers.base_scraper import BaseScraper, RawJob
from utils.logger import get_logger

logger = get_logger(__name__)

COMPANIES_FILE = Path(__file__).parent.parent / "data" / "companies" / "oraclecloud.txt"


class OracleCloudScraper(BaseScraper):
    """Scrapes job postings from Oracle Cloud HCM career sites."""

    @property
    def name(self) -> str:
        return "OracleCloud"

    def _load_companies(self) -> List[Tuple[str, str, str, str]]:
        """
        Load companies from the config file.

        Each line is: domain|region|siteName|displayName
        """
        if not COMPANIES_FILE.exists():
            logger.warning("OracleCloud company list not found: %s", COMPANIES_FILE)
            return []

        companies = []
        with open(COMPANIES_FILE, "r") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("|")
                if len(parts) >= 4:
                    companies.append((parts[0], parts[1], parts[2], parts[3]))
                else:
                    logger.warning("Invalid OracleCloud config line: %s", line)

        logger.info("Loaded %d OracleCloud companies", len(companies))
        return companies

    async def _fetch_company_jobs(
        self,
        client: httpx.AsyncClient,
        domain: str,
        region: str,
        site_name: str,
        display_name: str,
    ) -> List[RawJob]:
        """Fetch jobs from a single Oracle Cloud HCM instance."""
        base_url = f"https://{domain}.fa.{region}.oraclecloud.com"
        api_url = f"{base_url}/hcmRestApi/resources/latest/recruitingCEJobRequisitions"
        ui_base = f"{base_url}/hcmUI/CandidateExperience/en/sites/{site_name}"

        jobs = []

        try:
            params = {
                "onlyData": "true",
                "expand": "requisitionList.secondaryLocations",
                "finder": f"findReqs;siteNumber={site_name}",
                "limit": "50",
                "offset": "0",
            }
            headers = {
                "Accept": "application/json",
                "User-Agent": (
                    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
                ),
            }

            response = await client.get(
                api_url, params=params, headers=headers, timeout=20
            )

            if response.status_code in (404, 403, 401):
                logger.debug(
                    "OracleCloud %s returned %d -- skipping",
                    display_name, response.status_code,
                )
                return []

            response.raise_for_status()
            data = response.json()

            items = data.get("items", [])
            if not items:
                # Try alternate response structure
                items = data.get("requisitionList", [])

            for item in items:
                req = item if not isinstance(item, dict) else item
                if isinstance(req, dict) and "requisitionList" in req:
                    # Nested structure
                    for sub in req.get("requisitionList", []):
                        job = self._parse_job(sub, display_name, ui_base)
                        if job:
                            jobs.append(job)
                else:
                    job = self._parse_job(req, display_name, ui_base)
                    if job:
                        jobs.append(job)

        except httpx.TimeoutException:
            logger.warning("Timeout fetching OracleCloud jobs for: %s", display_name)
        except httpx.HTTPStatusError as e:
            logger.warning(
                "HTTP error for OracleCloud %s: %s", display_name, e.response.status_code
            )
        except Exception as e:
            logger.debug("OracleCloud %s fetch error: %s", display_name, e)

        return jobs

    def _parse_job(self, data: dict, company: str, ui_base: str) -> Optional[RawJob]:
        """Parse a single job from the Oracle Cloud API response."""
        try:
            title = data.get("Title", data.get("title", ""))
            if not title:
                return None

            # Build job URL
            req_id = data.get("Id", data.get("id", data.get("requisitionId", "")))
            job_url = f"{ui_base}/requisitions/preview/{req_id}" if req_id else ui_base

            # Location
            location = data.get("PrimaryLocation", data.get("primaryLocation", ""))
            if isinstance(location, dict):
                location = location.get("Name", location.get("name", ""))

            # Description
            description = data.get("ExternalDescriptionStr", "")
            if not description:
                description = data.get(
                    "ShortDescriptionStr",
                    data.get("ExternalDescription", ""),
                )

            # Posted date
            posted_at = None
            posted_str = data.get(
                "ExternalPostedDate", data.get("PostedDate", "")
            )
            if posted_str:
                try:
                    posted_at = datetime.datetime.fromisoformat(
                        posted_str.replace("Z", "+00:00")
                    ).replace(tzinfo=None)
                except (ValueError, TypeError):
                    pass

            return RawJob(
                title=title,
                company=company,
                url=job_url,
                description=description,
                source="oraclecloud",
                posted_at=posted_at,
                location=str(location) if location else "",
                metadata={"requisition_id": req_id},
            )

        except Exception as e:
            logger.debug("Failed to parse OracleCloud job: %s", e)
            return None

    async def scrape(self) -> List[RawJob]:
        """Scrape all companies in the Oracle Cloud company list."""
        companies = self._load_companies()
        if not companies:
            logger.warning("No OracleCloud companies to scrape")
            return []

        all_jobs = []
        async with httpx.AsyncClient() as client:
            # Run in batches of 10 (Oracle APIs can be slow)
            batch_size = 10
            for i in range(0, len(companies), batch_size):
                batch = companies[i : i + batch_size]
                tasks = [
                    self._fetch_company_jobs(client, d, r, s, n)
                    for d, r, s, n in batch
                ]
                results = await asyncio.gather(*tasks, return_exceptions=True)

                for result in results:
                    if isinstance(result, list):
                        all_jobs.extend(result)
                    elif isinstance(result, Exception):
                        logger.error("OracleCloud batch error: %s", result)

                if i + batch_size < len(companies):
                    await asyncio.sleep(2)

        logger.info(
            "OracleCloud scraper found %d jobs from %d companies",
            len(all_jobs), len(companies),
        )
        return all_jobs
