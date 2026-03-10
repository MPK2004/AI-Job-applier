"""
Auto Application Bot -- Orchestrates browser-based job applications.

Flow:
    1. Open the job URL in a headless browser
    2. Navigate to the application form
    3. Detect which ATS platform (Greenhouse, Lever, etc.)
    4. Fill the form using the appropriate handler
    5. Submit the application
    6. Record result (success/fail/manual)
    7. If form is unsupported -> notify via Telegram for manual action
"""

import asyncio
from pathlib import Path
from typing import Optional, Tuple

from playwright.async_api import async_playwright, Browser, Page

from automation.form_handler import GreenhouseFormHandler, LeverFormHandler
from ai.ollama_client import OllamaClient
from notifications.telegram_bot import TelegramNotifier
from utils.logger import get_logger

logger = get_logger(__name__)

# Candidate details (loaded from resume template)
CANDIDATE = {
    "name": "Mahesh P K",
    "email": "maheshpk1098@gmail.com",
    "phone": "+91-8762525638",
    "linkedin": "https://linkedin.com/in/maheshpk1098",
    "github": "https://github.com/MPK2004",
    "location": "Bangalore, India",
}


class AutoApplier:
    """
    Browser-based auto-application bot.

    Detects ATS platform, fills forms, submits applications.
    Falls back to Telegram notification for unsupported platforms.
    """

    def __init__(self):
        self._playwright = None
        self._browser: Optional[Browser] = None
        self._handlers = [
            GreenhouseFormHandler(),
            LeverFormHandler(),
        ]
        self._ollama = OllamaClient()
        self._notifier = TelegramNotifier()

    async def _get_browser(self) -> Browser:
        """Launch or return the browser instance."""
        if self._browser is None or not self._browser.is_connected():
            if self._playwright is None:
                self._playwright = await async_playwright().start()
            self._browser = await self._playwright.chromium.launch(
                headless=True,
                args=[
                    "--no-sandbox",
                    "--disable-dev-shm-usage",
                    "--disable-gpu",
                    "--single-process",
                ],
            )
            logger.info("Browser launched (headless)")
        return self._browser

    async def _find_apply_button(self, page: Page) -> bool:
        """
        Click the 'Apply' button on a job listing page.

        Returns True if button was found and clicked.
        """
        apply_selectors = [
            'a:has-text("Apply")',
            'button:has-text("Apply")',
            'a[href*="apply"]',
            'a.postings-btn',
            'a[data-job-apply]',
            '.apply-button',
            '#apply-button',
        ]

        for selector in apply_selectors:
            try:
                btn = await page.query_selector(selector)
                if btn and await btn.is_visible():
                    await btn.click()
                    await page.wait_for_load_state("domcontentloaded", timeout=10000)
                    logger.info("Clicked apply button: %s", selector)
                    return True
            except Exception:
                continue

        return False

    async def _detect_and_fill(
        self,
        page: Page,
        resume_path: Optional[str],
        cover_letter_text: Optional[str],
    ) -> Tuple[bool, str]:
        """
        Detect the ATS and fill the form.

        Returns (success, platform_name).
        """
        for handler in self._handlers:
            if await handler.can_handle(page):
                platform = handler.__class__.__name__.replace("FormHandler", "")
                logger.info("Detected platform: %s", platform)

                filled = await handler.fill_form(
                    page=page,
                    name=CANDIDATE["name"],
                    email=CANDIDATE["email"],
                    phone=CANDIDATE["phone"],
                    resume_path=resume_path,
                    cover_letter_text=cover_letter_text,
                    linkedin_url=CANDIDATE["linkedin"],
                    github_url=CANDIDATE["github"],
                )

                if filled:
                    submitted = await handler.submit(page)
                    if submitted:
                        success = await handler.check_success(page)
                        return success, platform
                    return False, platform

                return False, platform

        return False, "unknown"

    async def _answer_custom_question(self, question_text: str) -> Optional[str]:
        """
        Use Ollama to answer custom application questions.

        Example: "Why do you want to work at our company?"
        """
        if not await self._ollama.is_available():
            return None

        prompt = (
            f"You are filling out a job application form. Answer this question "
            f"professionally and concisely (2-3 sentences max):\n\n"
            f"Question: {question_text}\n\n"
            f"Context: You are Mahesh P K, a software engineering student with "
            f"experience in backend development (FastAPI, Python, Docker, PostgreSQL), "
            f"distributed systems, and RAG-based AI applications.\n\n"
            f"Answer:"
        )

        return await self._ollama.generate(
            prompt=prompt,
            temperature=0.5,
            max_tokens=200,
        )

    async def apply(
        self,
        job_url: str,
        company: str,
        title: str,
        resume_path: Optional[str] = None,
        cover_letter_path: Optional[str] = None,
    ) -> Tuple[str, Optional[str]]:
        """
        Attempt to apply for a job.

        Args:
            job_url: URL of the job posting.
            company: Company name.
            title: Job title.
            resume_path: Path to the tailored resume file.
            cover_letter_path: Path to the cover letter file.

        Returns:
            (status, error_reason) tuple.
            status: "submitted", "failed", "manual", "unsupported"
        """
        logger.info("Attempting to apply: %s at %s", title, company)

        # Read cover letter text if path provided
        cover_text = None
        if cover_letter_path and Path(cover_letter_path).exists():
            with open(cover_letter_path, "r") as f:
                cover_text = f.read()

        try:
            browser = await self._get_browser()
            context = await browser.new_context(
                user_agent=(
                    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
                )
            )
            page = await context.new_page()

            # Navigate to the job page
            await page.goto(job_url, timeout=30000, wait_until="domcontentloaded")
            await asyncio.sleep(2)  # Let JS render

            # Try to find and click Apply button
            apply_found = await self._find_apply_button(page)

            if not apply_found:
                # Maybe we're already on the apply page
                logger.info("No apply button found -- checking if already on form")

            # Wait a moment for the form to load
            await asyncio.sleep(2)

            # Detect and fill the form
            success, platform = await self._detect_and_fill(
                page, resume_path, cover_text
            )

            await context.close()

            if platform == "unknown":
                # Unsupported platform -> notify for manual action
                logger.info("Unsupported platform for: %s at %s", title, company)
                await self._notifier.notify_manual_action(
                    company=company,
                    title=title,
                    reason=f"Unsupported ATS platform. Could not auto-fill the form.",
                    url=job_url,
                )
                return "manual", "unsupported ATS platform"

            if success:
                logger.info("Successfully applied: %s at %s", title, company)
                return "submitted", None
            else:
                logger.warning("Application may have failed: %s at %s", title, company)
                return "failed", f"Form fill or submit failed on {platform}"

        except Exception as e:
            error_msg = str(e)[:200]
            logger.error("Auto-apply error for %s at %s: %s", title, company, error_msg)

            # Notify for manual fallback
            await self._notifier.notify_manual_action(
                company=company,
                title=title,
                reason=f"Auto-apply failed: {error_msg}",
                url=job_url,
            )
            return "failed", error_msg

    async def close(self):
        """Close the browser and playwright."""
        if self._browser:
            try:
                await self._browser.close()
            except Exception:
                pass
            self._browser = None
        if self._playwright:
            try:
                await self._playwright.stop()
            except Exception:
                pass
            self._playwright = None
            logger.info("Browser closed")
