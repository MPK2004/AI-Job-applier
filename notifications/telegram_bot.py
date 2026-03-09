"""
Telegram Notification Bot.

Sends structured messages to the user's Telegram chat for:
    - New job discovery
    - Successful applications
    - Manual action needed
    - Errors
"""

import asyncio
from typing import List, Optional

from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)


class TelegramNotifier:
    """
    Sends notifications to a Telegram chat.

    Uses python-telegram-bot library for async message delivery.
    """

    def __init__(self):
        self.token = settings.telegram_bot_token
        self.chat_id = settings.telegram_chat_id
        self._bot = None

    @property
    def is_configured(self) -> bool:
        """Check if Telegram credentials are set."""
        return bool(self.token and self.chat_id and self.token != "your_telegram_bot_token_here")

    async def _get_bot(self):
        """Lazy-initialize the bot instance."""
        if self._bot is None:
            try:
                from telegram import Bot
                self._bot = Bot(token=self.token)
            except Exception as e:
                logger.error("Failed to initialize Telegram bot: %s", e)
                raise
        return self._bot

    async def send_message(self, text: str) -> bool:
        """
        Send a text message to the configured chat.

        Returns True on success, False on failure.
        """
        if not self.is_configured:
            logger.warning("Telegram not configured. Skipping notification.")
            logger.info("Notification content: %s", text[:200])
            return False

        try:
            bot = await self._get_bot()
            await bot.send_message(
                chat_id=self.chat_id,
                text=text,
                parse_mode="Markdown",
            )
            return True
        except Exception as e:
            logger.error("Failed to send Telegram message: %s", e)
            return False

    async def notify_new_job(
        self,
        company: str,
        title: str,
        source: str,
        url: str,
        posted_ago: Optional[str] = None,
        score: Optional[int] = None,
        matched_skills: Optional[List[str]] = None,
        missing_skills: Optional[List[str]] = None,
        apply_recommendation: Optional[str] = None,
    ) -> bool:
        """Send a notification for a newly discovered job."""
        lines = [
            "[NEW JOB]",
            "",
            f"Company: {company}",
            f"Role: {title}",
            f"Source: {source}",
        ]
        if posted_ago:
            lines.append(f"Posted: {posted_ago}")
        if score is not None:
            lines.append(f"Score: {score}/100")
        if apply_recommendation:
            rec_label = {
                "yes": "STRONG MATCH",
                "maybe": "PARTIAL MATCH",
                "no": "WEAK MATCH",
            }.get(apply_recommendation, apply_recommendation.upper())
            lines.append(f"Recommendation: {rec_label}")
        if matched_skills:
            lines.append(f"Matched skills: {', '.join(matched_skills[:8])}")
        if missing_skills:
            lines.append(f"Missing skills: {', '.join(missing_skills[:5])}")
        lines.extend(["", f"Link: {url}"])

        return await self.send_message("\n".join(lines))

    async def notify_applied(
        self,
        company: str,
        title: str,
        resume_path: Optional[str] = None,
        cover_letter_path: Optional[str] = None,
    ) -> bool:
        """Send a notification for a successful application."""
        lines = [
            "[APPLIED]",
            "",
            f"Company: {company}",
            f"Role: {title}",
        ]
        if resume_path:
            lines.append(f"Resume: {resume_path}")
        if cover_letter_path:
            lines.append(f"Cover letter: {cover_letter_path}")

        return await self.send_message("\n".join(lines))

    async def notify_manual_action(
        self,
        company: str,
        title: str,
        reason: str,
        url: str,
    ) -> bool:
        """Send a notification requesting manual action."""
        lines = [
            "[ACTION NEEDED]",
            "",
            f"Company: {company}",
            f"Role: {title}",
            "",
            f"Reason: {reason}",
            "",
            f"Apply here: {url}",
        ]

        return await self.send_message("\n".join(lines))

    async def notify_error(self, error_msg: str) -> bool:
        """Send an error notification."""
        lines = [
            "[ERROR]",
            "",
            f"Details: {error_msg}",
        ]

        return await self.send_message("\n".join(lines))

    async def notify_summary(
        self,
        total_scraped: int,
        new_jobs: int,
        sources: dict,
    ) -> bool:
        """Send a periodic summary of scraper activity."""
        lines = [
            "[SCRAPER SUMMARY]",
            "",
            f"Total scraped: {total_scraped}",
            f"New jobs found: {new_jobs}",
            "",
            "By source:",
        ]
        for source, count in sources.items():
            lines.append(f"  {source}: {count}")

        return await self.send_message("\n".join(lines))
