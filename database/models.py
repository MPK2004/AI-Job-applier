"""
Database models for the Job Application Agent.

Tables:
    - Job: Discovered job postings from all sources
    - Application: Track submitted applications
"""

import datetime
from typing import Optional

from sqlalchemy import (
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import relationship

from database.db import Base


class Job(Base):
    """
    A discovered job posting.

    Each job is uniquely identified by its URL to prevent duplicates
    across scraper runs.
    """

    __tablename__ = "jobs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    company = Column(String(255), nullable=False, index=True)
    title = Column(String(500), nullable=False)
    url = Column(Text, nullable=False)
    description = Column(Text, nullable=True)
    source = Column(String(100), nullable=False)  # greenhouse, lever, google, etc.
    posted_at = Column(DateTime, nullable=True)  # when the job was posted (if known)
    score = Column(Float, nullable=True)  # AI compatibility score (Phase 2)
    status = Column(
        String(50),
        nullable=False,
        default="new",  # new, applied, skipped, failed, manual_review
    )
    embedding = Column(Text, nullable=True)  # serialized embedding vector (Phase 2)
    created_at = Column(
        DateTime,
        nullable=False,
        server_default=func.now(),
    )

    # Relationships
    applications = relationship("Application", back_populates="job", cascade="all, delete-orphan")

    # Constraints
    __table_args__ = (
        UniqueConstraint("url", name="uq_job_url"),
        Index("ix_jobs_created_at", "created_at"),
        Index("ix_jobs_status", "status"),
        Index("ix_jobs_source", "source"),
    )

    def __repr__(self):
        return f"<Job(id={self.id}, company={self.company}, title={self.title})>"

    @property
    def age_hours(self) -> Optional[float]:
        """Get the age of the job posting in hours."""
        if self.posted_at:
            delta = datetime.datetime.utcnow() - self.posted_at
            return delta.total_seconds() / 3600
        return None

    @property
    def freshness_label(self) -> str:
        """Categorize job freshness for prioritization."""
        age = self.age_hours
        if age is None:
            return "unknown"
        elif age <= 12:
            return "priority"
        elif age <= 24:
            return "good"
        elif age <= 48:
            return "acceptable"
        else:
            return "stale"


class Application(Base):
    """
    A submitted job application.

    Tracks resume/cover letter paths and application status.
    """

    __tablename__ = "applications"

    id = Column(Integer, primary_key=True, autoincrement=True)
    job_id = Column(Integer, ForeignKey("jobs.id", ondelete="CASCADE"), nullable=False)
    resume_path = Column(Text, nullable=True)
    cover_letter_path = Column(Text, nullable=True)
    status = Column(
        String(50),
        nullable=False,
        default="pending",  # pending, submitted, failed, manual
    )
    error_reason = Column(Text, nullable=True)  # why it failed (captcha, login required, etc.)
    applied_at = Column(
        DateTime,
        nullable=False,
        server_default=func.now(),
    )

    # Relationships
    job = relationship("Job", back_populates="applications")

    # Indexes
    __table_args__ = (
        Index("ix_applications_status", "status"),
        Index("ix_applications_applied_at", "applied_at"),
    )

    def __repr__(self):
        return f"<Application(id={self.id}, job_id={self.job_id}, status={self.status})>"
