"""
Greenhouse Application Handler.

Handles auto-filling application forms on Greenhouse boards.
Greenhouse uses a consistent HTML form structure that we can target.
"""

import asyncio
from pathlib import Path
from typing import Optional

from playwright.async_api import Page, TimeoutError as PlaywrightTimeout

from utils.logger import get_logger

logger = get_logger(__name__)


class GreenhouseFormHandler:
    """
    Handles Greenhouse application forms.

    Greenhouse forms follow a predictable structure:
        - Text inputs for name, email, phone
        - File upload for resume
        - Textarea for cover letter
        - Optional custom questions
    """

    async def can_handle(self, page: Page) -> bool:
        """Check if the current page is a Greenhouse application form."""
        url = page.url.lower()
        if "greenhouse.io" in url or "boards.greenhouse" in url:
            return True
        # Check for Greenhouse meta tags
        try:
            meta = await page.query_selector('meta[name="generator"][content*="Greenhouse"]')
            return meta is not None
        except Exception:
            return False

    async def fill_form(
        self,
        page: Page,
        name: str,
        email: str,
        phone: str,
        resume_path: Optional[str] = None,
        cover_letter_text: Optional[str] = None,
        linkedin_url: Optional[str] = None,
        github_url: Optional[str] = None,
    ) -> bool:
        """
        Fill a Greenhouse application form.

        Returns True if all required fields were filled successfully.
        """
        filled_count = 0

        try:
            # --- Name fields ---
            # Greenhouse uses first_name / last_name or full name
            first_name = name.split()[0] if name else ""
            last_name = " ".join(name.split()[1:]) if name and len(name.split()) > 1 else ""

            first_input = await page.query_selector('input[name*="first_name"], input[id*="first_name"]')
            last_input = await page.query_selector('input[name*="last_name"], input[id*="last_name"]')

            if first_input and last_input:
                await first_input.fill(first_name)
                await last_input.fill(last_name)
                filled_count += 2
            else:
                # Try full name field
                name_input = await page.query_selector('input[name*="name" i]:not([name*="company"])')
                if name_input:
                    await name_input.fill(name)
                    filled_count += 1

            # --- Email ---
            email_input = await page.query_selector('input[type="email"], input[name*="email" i]')
            if email_input:
                await email_input.fill(email)
                filled_count += 1

            # --- Phone ---
            phone_input = await page.query_selector('input[type="tel"], input[name*="phone" i]')
            if phone_input:
                await phone_input.fill(phone)
                filled_count += 1

            # --- Resume upload ---
            if resume_path and Path(resume_path).exists():
                file_input = await page.query_selector(
                    'input[type="file"][name*="resume"], '
                    'input[type="file"][name*="cv"], '
                    'input[type="file"]:first-of-type'
                )
                if file_input:
                    await file_input.set_input_files(resume_path)
                    filled_count += 1
                    logger.info("Uploaded resume: %s", resume_path)

            # --- Cover letter ---
            if cover_letter_text:
                cover_textarea = await page.query_selector(
                    'textarea[name*="cover_letter" i], '
                    'textarea[name*="cover" i], '
                    'textarea[id*="cover" i]'
                )
                if cover_textarea:
                    await cover_textarea.fill(cover_letter_text)
                    filled_count += 1

            # --- LinkedIn URL ---
            if linkedin_url:
                linkedin_input = await page.query_selector(
                    'input[name*="linkedin" i], input[id*="linkedin" i]'
                )
                if linkedin_input:
                    await linkedin_input.fill(linkedin_url)
                    filled_count += 1

            # --- GitHub URL ---
            if github_url:
                github_input = await page.query_selector(
                    'input[name*="github" i], input[id*="github" i], '
                    'input[name*="portfolio" i], input[name*="website" i]'
                )
                if github_input:
                    await github_input.fill(github_url)
                    filled_count += 1

            logger.info("Filled %d fields on Greenhouse form", filled_count)
            return filled_count >= 2  # At minimum need name + email

        except Exception as e:
            logger.error("Error filling Greenhouse form: %s", e)
            return False

    async def submit(self, page: Page) -> bool:
        """Click the submit button on the form."""
        try:
            submit_btn = await page.query_selector(
                'button[type="submit"], '
                'input[type="submit"], '
                'button:has-text("Submit"), '
                'button:has-text("Apply")'
            )
            if submit_btn:
                await submit_btn.click()
                # Wait for navigation or confirmation
                await page.wait_for_load_state("networkidle", timeout=10000)
                logger.info("Form submitted")
                return True
            else:
                logger.warning("No submit button found")
                return False
        except PlaywrightTimeout:
            # Page might have redirected or shown a confirmation
            logger.info("Submit completed (timeout waiting for networkidle)")
            return True
        except Exception as e:
            logger.error("Submit failed: %s", e)
            return False

    async def check_success(self, page: Page) -> bool:
        """Check if the application was submitted successfully."""
        success_indicators = [
            "thank you",
            "application has been submitted",
            "successfully submitted",
            "received your application",
            "application received",
        ]
        try:
            content = (await page.content()).lower()
            return any(indicator in content for indicator in success_indicators)
        except Exception:
            return False


class LeverFormHandler:
    """
    Handles Lever application forms.

    Lever forms are similar to Greenhouse but with different selectors.
    """

    async def can_handle(self, page: Page) -> bool:
        """Check if the current page is a Lever application form."""
        url = page.url.lower()
        return "lever.co" in url or "jobs.lever" in url

    async def fill_form(
        self,
        page: Page,
        name: str,
        email: str,
        phone: str,
        resume_path: Optional[str] = None,
        cover_letter_text: Optional[str] = None,
        linkedin_url: Optional[str] = None,
        github_url: Optional[str] = None,
    ) -> bool:
        """Fill a Lever application form."""
        filled_count = 0

        try:
            # Lever uses specific class names
            name_input = await page.query_selector(
                'input[name="name"], input.application-name'
            )
            if name_input:
                await name_input.fill(name)
                filled_count += 1

            email_input = await page.query_selector(
                'input[name="email"], input[type="email"]'
            )
            if email_input:
                await email_input.fill(email)
                filled_count += 1

            phone_input = await page.query_selector(
                'input[name="phone"], input[type="tel"]'
            )
            if phone_input:
                await phone_input.fill(phone)
                filled_count += 1

            # Resume upload
            if resume_path and Path(resume_path).exists():
                file_input = await page.query_selector('input[type="file"]')
                if file_input:
                    await file_input.set_input_files(resume_path)
                    filled_count += 1

            # Cover letter
            if cover_letter_text:
                cover_input = await page.query_selector(
                    'textarea[name*="comments"], textarea[name*="cover"]'
                )
                if cover_input:
                    await cover_input.fill(cover_letter_text)
                    filled_count += 1

            # LinkedIn
            if linkedin_url:
                li_input = await page.query_selector('input[name*="linkedin" i]')
                if li_input:
                    await li_input.fill(linkedin_url)
                    filled_count += 1

            # GitHub / Website
            if github_url:
                gh_input = await page.query_selector(
                    'input[name*="github" i], input[name*="website" i]'
                )
                if gh_input:
                    await gh_input.fill(github_url)
                    filled_count += 1

            logger.info("Filled %d fields on Lever form", filled_count)
            return filled_count >= 2

        except Exception as e:
            logger.error("Error filling Lever form: %s", e)
            return False

    async def submit(self, page: Page) -> bool:
        """Submit the Lever form."""
        try:
            submit_btn = await page.query_selector(
                'button[type="submit"], '
                'button.postings-btn-submit, '
                'button:has-text("Submit")'
            )
            if submit_btn:
                await submit_btn.click()
                await page.wait_for_load_state("networkidle", timeout=10000)
                return True
            return False
        except PlaywrightTimeout:
            return True
        except Exception as e:
            logger.error("Lever submit failed: %s", e)
            return False

    async def check_success(self, page: Page) -> bool:
        """Check submission success."""
        try:
            content = (await page.content()).lower()
            return any(
                s in content
                for s in ["thank you", "submitted", "received your application"]
            )
        except Exception:
            return False
