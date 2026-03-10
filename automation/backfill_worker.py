"""
Backfill Worker -- Processes unapplied jobs during scheduler idle time.

Between scraper runs (every 10 minutes), this worker:
    1. Finds jobs with status "new" that have score >= threshold
    2. Generates resume + cover letter if not already done
    3. Auto-applies using the browser bot
    4. Updates job/application status

This ensures NO qualifying job sits idle in the database.
"""

from typing import List, Optional

from sqlalchemy import select, and_, or_
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from database.db import async_session
from database.models import Job, Application
from ai.resume_generator import ResumeGenerator
from ai.cover_letter_generator import CoverLetterGenerator
from ai.compatibility_scorer import CompatibilityScorer
from automation.auto_applier import AutoApplier
from notifications.telegram_bot import TelegramNotifier
from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)


class BackfillWorker:
    """
    Processes unapplied jobs during idle time between scraper runs.

    Picks up jobs that:
        - Have status "new" and score >= min_compatibility_score
        - Have status "new" with no Application record (older jobs)
        - Have Application with status "documents_ready" (docs generated, not applied)
    """

    def __init__(self):
        self._resume_gen = ResumeGenerator()
        self._cover_gen = CoverLetterGenerator()
        self._auto_applier = AutoApplier()
        self._notifier = TelegramNotifier()
        self._scorer = None

    def _get_scorer(self) -> CompatibilityScorer:
        if self._scorer is None:
            self._scorer = CompatibilityScorer()
        return self._scorer

    async def _get_unapplied_jobs(self, session: AsyncSession, limit: int = 5) -> List[Job]:
        """
        Find jobs that need processing.

        Priority order:
            1. Jobs with "documents_ready" applications (resume/cover ready, not applied)
            2. Jobs with score >= threshold and status "new" (need docs + apply)

        Limit prevents the backfill from running too long and overlapping
        with the next scraper cycle.
        """
        # First: jobs with documents ready (just need to apply)
        docs_ready_query = (
            select(Job)
            .join(Application, Application.job_id == Job.id)
            .where(Application.status == "documents_ready")
            .where(Job.status == "new")
            .limit(limit)
        )
        result = await session.execute(docs_ready_query)
        docs_ready_jobs = list(result.scalars().all())

        remaining = limit - len(docs_ready_jobs)
        if remaining <= 0:
            return docs_ready_jobs

        # Second: scored jobs with no application record
        # These are older jobs that were scored but never got documents generated
        existing_job_ids = [j.id for j in docs_ready_jobs]

        unapplied_query = (
            select(Job)
            .outerjoin(Application, Application.job_id == Job.id)
            .where(
                and_(
                    Job.status == "new",
                    Job.score >= settings.min_compatibility_score,
                    Application.id.is_(None),
                )
            )
            .order_by(Job.score.desc())  # Highest scoring first
            .limit(remaining)
        )
        result = await session.execute(unapplied_query)
        unapplied_jobs = list(result.scalars().all())

        return docs_ready_jobs + unapplied_jobs

    async def _ensure_documents(
        self, session: AsyncSession, job: Job
    ) -> Optional[Application]:
        """
        Ensure resume and cover letter exist for a job.

        If no Application record exists, generate documents and create one.
        If Application exists with documents_ready, return it.
        """
        # Check for existing application
        app_query = select(Application).where(Application.job_id == job.id)
        result = await session.execute(app_query)
        app = result.scalar_one_or_none()

        if app and app.resume_path:
            return app

        # Generate documents
        try:
            scorer = self._get_scorer()
            score_result = scorer.score_job(
                title=job.title,
                company=job.company,
                description=job.description or "",
            )

            tex_path, pdf_path = await self._resume_gen.generate(
                company=job.company,
                title=job.title,
                description=job.description or "",
                score_result=score_result,
            )

            cover_path = await self._cover_gen.generate(
                company=job.company,
                title=job.title,
                description=job.description or "",
                score_result=score_result,
            )

            if not app:
                app = Application(
                    job_id=job.id,
                    resume_path=pdf_path or tex_path,
                    cover_letter_path=cover_path,
                    status="documents_ready",
                )
                session.add(app)
            else:
                app.resume_path = pdf_path or tex_path
                app.cover_letter_path = cover_path
                app.status = "documents_ready"

            await session.commit()
            logger.info("Documents ready for: %s at %s", job.title, job.company)
            return app

        except Exception as e:
            logger.error("Document generation failed for %s: %s", job.title, e)
            return None

    async def process_batch(self):
        """
        Process a batch of unapplied jobs.

        Called by the scheduler during idle time (every 3 minutes).
        Processes up to 5 jobs per batch to avoid blocking.
        """
        logger.info("--- Backfill: Starting batch ---")

        try:
            async with async_session() as session:
                jobs = await self._get_unapplied_jobs(session, limit=5)

                if not jobs:
                    logger.info("Backfill: No unapplied jobs to process")
                    return

                logger.info("Backfill: Processing %d unapplied jobs", len(jobs))

                for job in jobs:
                    try:
                        # Ensure documents are generated
                        app = await self._ensure_documents(session, job)
                        if not app:
                            job.status = "failed"
                            await session.commit()
                            continue

                        # Auto-apply
                        status, error = await self._auto_applier.apply(
                            job_url=job.url,
                            company=job.company,
                            title=job.title,
                            resume_path=app.resume_path,
                            cover_letter_path=app.cover_letter_path,
                        )

                        # Update statuses
                        app.status = status
                        if error:
                            app.error_reason = error

                        if status == "submitted":
                            job.status = "applied"
                            await self._notifier.notify_applied(
                                company=job.company,
                                title=job.title,
                                resume_path=app.resume_path,
                                cover_letter_path=app.cover_letter_path,
                            )
                        elif status == "manual":
                            job.status = "manual_review"
                        elif status == "failed":
                            job.status = "failed"

                        await session.commit()
                        logger.info(
                            "Backfill: %s -> %s (%s at %s)",
                            status, job.status, job.title, job.company,
                        )

                    except Exception as e:
                        logger.error(
                            "Backfill: Error processing %s at %s: %s",
                            job.title, job.company, e,
                        )
                        job.status = "failed"
                        await session.commit()

        except Exception as e:
            logger.error("Backfill batch error: %s", e, exc_info=True)

        finally:
            # Clean up browser between batches
            await self._auto_applier.close()

        logger.info("--- Backfill: Batch complete ---")
