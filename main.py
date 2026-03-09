"""
Personal Autonomous Job Application Agent — Entry Point.

This is the main entry point that:
    1. Initializes the database
    2. Runs an initial scan
    3. Starts the scheduler for continuous operation
    4. Handles graceful shutdown
"""

import asyncio
import signal
import sys

from database.db import init_db, close_db
from scheduler.worker import Worker
from notifications.telegram_bot import TelegramNotifier
from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)


async def main():
    """Main application loop."""
    logger.info("=" * 60)
    logger.info("  Personal Autonomous Job Application Agent")
    logger.info("  Starting up...")
    logger.info("=" * 60)

    # Step 1: Initialize database
    logger.info("Initializing database...")
    await init_db()
    logger.info("Database ready")

    # Step 2: Send startup notification
    notifier = TelegramNotifier()
    if notifier.is_configured:
        await notifier.send_message(
            "[SYSTEM] Job Agent started.\n"
            f"Scraper interval: {settings.scraper_interval_minutes} minutes\n"
            f"Cleanup interval: {settings.cleanup_interval_hours} hours\n"
            f"Google search: {'enabled' if settings.google_search_enabled else 'disabled'}"
        )
        logger.info("Telegram notification sent")
    else:
        logger.warning(
            "Telegram not configured. Set TELEGRAM_BOT_TOKEN and "
            "TELEGRAM_CHAT_ID in .env to receive notifications."
        )

    # Step 3: Create and start the scheduler
    worker = Worker()

    # Run an initial scan immediately
    logger.info("Running initial scan...")
    await worker.scan_and_process()

    # Start the periodic scheduler
    worker.start()
    logger.info("Scheduler is running. Press Ctrl+C to stop.")

    # Step 4: Keep the event loop running
    shutdown_event = asyncio.Event()

    def handle_shutdown(signum, frame):
        logger.info("Shutdown signal received (signal %d)", signum)
        shutdown_event.set()

    signal.signal(signal.SIGINT, handle_shutdown)
    signal.signal(signal.SIGTERM, handle_shutdown)

    try:
        await shutdown_event.wait()
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        logger.info("Shutting down...")
        worker.stop()
        await close_db()

        if notifier.is_configured:
            await notifier.send_message("[SYSTEM] Job Agent stopped.")

        logger.info("Shutdown complete.")


if __name__ == "__main__":
    asyncio.run(main())
