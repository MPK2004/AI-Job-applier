"""
Scheduler Worker -- Manages timed execution of scraping, scoring, and generation.

Schedule:
    - Scraper job: every 10 minutes (discovers, filters, scores, generates)
    - Cleanup job: once per day (removes stale jobs > 7 days old)
"""

import datetime
from collections import Counter

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.interval import IntervalTrigger
from sqlalchemy import delete, select, func

from database.db import async_session
from database.models import Job, Application
from scrapers.manager import ScraperManager
from ai.resume_generator import ResumeGenerator
from ai.cover_letter_generator import CoverLetterGenerator
from ai.compatibility_scorer import CompatibilityScorer
from automation.backfill_worker import BackfillWorker
from notifications.telegram_bot import TelegramNotifier
from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)


class Worker:
    """
    Background worker that schedules and runs scraping + cleanup tasks.

    Usage:
        worker = Worker()
        worker.start()  # starts the scheduler
        worker.stop()   # stops the scheduler
    """

    def __init__(self):
        self.scheduler = AsyncIOScheduler()
        self.scraper_manager = ScraperManager()
        self.notifier = TelegramNotifier()
        self.resume_gen = ResumeGenerator()
        self.cover_gen = CoverLetterGenerator()
        self.backfill = BackfillWorker()
        self._scorer = None

    def _get_scorer(self):
        if self._scorer is None:
            self._scorer = CompatibilityScorer()
        return self._scorer

    async def scan_and_process(self):
        """
        Main job: scrape, filter, score, generate resume/cover letter, notify.

        This runs every SCRAPER_INTERVAL_MINUTES (default: 10 minutes).
        """
        logger.info("=== Scheduled scan starting ===")

        try:
            async with async_session() as session:
                # Run the full scraping + scoring pipeline
                new_jobs = await self.scraper_manager.run(session)

                if not new_jobs:
                    logger.info("No new jobs this cycle")
                    return

                logger.info("Discovered %d new jobs", len(new_jobs))

                # Count jobs by source for summary
                source_counts = Counter(job.source for job in new_jobs)

                # Score-based stats
                high_score_jobs = [j for j in new_jobs if (j.score or 0) >= 75]
                medium_score_jobs = [j for j in new_jobs if 50 <= (j.score or 0) < 75]
                gen_candidates = [j for j in new_jobs if (j.score or 0) >= settings.min_compatibility_score]

                # Generate resume + cover letter for qualifying jobs
                generated_count = 0
                for job in gen_candidates:
                    try:
                        # Get fresh score result for the generator
                        scorer = self._get_scorer()
                        score_result = scorer.score_job(
                            title=job.title,
                            company=job.company,
                            description=job.description or "",
                        )

                        # Generate tailored resume
                        tex_path, pdf_path = await self.resume_gen.generate(
                            company=job.company,
                            title=job.title,
                            description=job.description or "",
                            score_result=score_result,
                        )

                        # Generate cover letter
                        cover_path = await self.cover_gen.generate(
                            company=job.company,
                            title=job.title,
                            description=job.description or "",
                            score_result=score_result,
                        )

                        # Track the application
                        if tex_path:
                            app = Application(
                                job_id=job.id,
                                resume_path=pdf_path or tex_path,
                                cover_letter_path=cover_path,
                                status="documents_ready",
                            )
                            session.add(app)
                            generated_count += 1

                            logger.info(
                                "Generated docs for: %s at %s (score: %d)",
                                job.title, job.company, job.score or 0
                            )

                    except Exception as e:
                        logger.error(
                            "Doc generation failed for %s at %s: %s",
                            job.title, job.company, e
                        )

                if generated_count > 0:
                    await session.commit()
                    logger.info("Generated documents for %d jobs", generated_count)

                # Send Telegram notification for each new job
                for job in new_jobs:
                    # Calculate how long ago the job was posted
                    posted_ago = None
                    if job.posted_at:
                        delta = datetime.datetime.utcnow() - job.posted_at
                        hours = delta.total_seconds() / 3600
                        if hours < 1:
                            posted_ago = f"{int(delta.total_seconds() / 60)} minutes ago"
                        elif hours < 24:
                            posted_ago = f"{int(hours)} hours ago"
                        else:
                            posted_ago = f"{int(hours / 24)} days ago"

                    # Determine recommendation label from score
                    score = job.score or 0
                    if score >= 75:
                        apply_rec = "yes"
                    elif score >= 50:
                        apply_rec = "maybe"
                    else:
                        apply_rec = "no"

                    await self.notifier.notify_new_job(
                        company=job.company,
                        title=job.title,
                        source=job.source,
                        url=job.url,
                        posted_ago=posted_ago,
                        score=int(score) if score else None,
                        apply_recommendation=apply_rec,
                    )

                # Send summary notification
                await self.notifier.notify_summary(
                    total_scraped=len(new_jobs),
                    new_jobs=len(new_jobs),
                    sources=dict(source_counts),
                )

        except Exception as e:
            logger.error("Error in scan_and_process: %s", e, exc_info=True)
            await self.notifier.notify_error(f"Scan failed: {str(e)[:200]}")

        logger.info("=== Scheduled scan complete ===")

    async def cleanup_stale_jobs(self):
        """
        Remove jobs older than 7 days from the database.

        This runs once per day to prevent database bloat.
        """
        logger.info("=== Cleanup starting ===")
        cutoff = datetime.datetime.utcnow() - datetime.timedelta(days=7)

        try:
            async with async_session() as session:
                # Count before deleting
                count_result = await session.execute(
                    select(func.count(Job.id)).where(Job.created_at < cutoff)
                )
                stale_count = count_result.scalar() or 0

                if stale_count > 0:
                    await session.execute(
                        delete(Job).where(Job.created_at < cutoff)
                    )
                    await session.commit()
                    logger.info("Cleaned up %d stale jobs", stale_count)
                else:
                    logger.info("No stale jobs to clean up")

        except Exception as e:
            logger.error("Error in cleanup: %s", e, exc_info=True)

        logger.info("=== Cleanup complete ===")

    def start(self):
        """Start the scheduler with configured job intervals."""
        # Scraper job -- runs every N minutes
        self.scheduler.add_job(
            self.scan_and_process,
            trigger=IntervalTrigger(minutes=settings.scraper_interval_minutes),
            id="scraper_job",
            name="Job Scraper",
            replace_existing=True,
            max_instances=1,
        )

        # Backfill job -- runs every 3 minutes to process unapplied jobs
        # Staggered with a 1.5 minute delay so it doesn't overlap with scraper start
        self.scheduler.add_job(
            self.backfill.process_batch,
            trigger=IntervalTrigger(minutes=3),
            id="backfill_job",
            name="Backfill Unapplied Jobs",
            replace_existing=True,
            max_instances=1,
        )

        # Cleanup job -- runs once per day
        self.scheduler.add_job(
            self.cleanup_stale_jobs,
            trigger=IntervalTrigger(hours=settings.cleanup_interval_hours),
            id="cleanup_job",
            name="Stale Job Cleanup",
            replace_existing=True,
            max_instances=1,
        )

        self.scheduler.start()
        logger.info(
            "Scheduler started: scraper every %d min, backfill every 3 min, cleanup every %d hours",
            settings.scraper_interval_minutes,
            settings.cleanup_interval_hours,
        )

    def stop(self):
        """Gracefully stop the scheduler."""
        self.scheduler.shutdown(wait=True)
        logger.info("Scheduler stopped")
