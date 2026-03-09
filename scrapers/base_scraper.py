"""
Base scraper class and shared data structures.

All scrapers inherit from BaseScraper and implement the scrape() method.
"""

import datetime
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class RawJob:
    """
    A job posting discovered by a scraper, before database insertion.

    This is the common data format that all scrapers produce.
    """

    title: str
    company: str
    url: str
    description: str = ""
    source: str = ""  # greenhouse, lever, ashby, smartrecruiters, google
    posted_at: Optional[datetime.datetime] = None
    location: str = ""
    metadata: dict = field(default_factory=dict)

    @property
    def age_hours(self) -> Optional[float]:
        """How old is this posting in hours?"""
        if self.posted_at:
            delta = datetime.datetime.utcnow() - self.posted_at
            return delta.total_seconds() / 3600
        return None


class BaseScraper(ABC):
    """
    Abstract base class for all job scrapers.

    Each scraper must implement:
        - name: human-readable name for logging
        - scrape(): returns a list of RawJob objects
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name of this scraper."""
        ...

    @abstractmethod
    async def scrape(self) -> List[RawJob]:
        """
        Scrape job postings from this source.

        Returns:
            List of RawJob objects discovered.
        """
        ...
