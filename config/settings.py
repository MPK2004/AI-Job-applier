"""
Application configuration loaded from environment variables.

Uses pydantic-settings for type-safe config with .env file support.
"""

from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Optional


class Settings(BaseSettings):
    """All application settings, loaded from environment variables or .env file."""

    # --- Database ---
    database_url: str = Field(
        default="postgresql+asyncpg://jobagent:jobagent@localhost:5432/jobagent",
        description="Async PostgreSQL connection URL",
    )

    # --- Telegram ---
    telegram_bot_token: str = Field(
        default="",
        description="Telegram bot token from @BotFather",
    )
    telegram_chat_id: str = Field(
        default="",
        description="Your Telegram chat ID for receiving notifications",
    )

    # --- Scheduling ---
    scraper_interval_minutes: int = Field(
        default=10,
        description="How often to run scrapers (in minutes)",
    )
    cleanup_interval_hours: int = Field(
        default=24,
        description="How often to run cleanup (in hours)",
    )

    # --- Job Filtering ---
    job_max_age_hours: int = Field(
        default=48,
        description="Maximum age of a job posting to consider (hours)",
    )
    min_compatibility_score: int = Field(
        default=60,
        description="Minimum AI compatibility score to auto-apply",
    )

    # --- Google Search (Optional) ---
    google_search_enabled: bool = Field(
        default=False,
        description="Enable Google search as backup job discovery",
    )
    google_search_interval_hours: int = Field(
        default=6,
        description="How often to run Google search scraper (hours)",
    )
    google_search_delay_seconds: int = Field(
        default=10,
        description="Delay between Google search queries (seconds)",
    )

    # --- AI (Phase 2+) ---
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        description="Ollama API base URL",
    )
    ollama_model: str = Field(
        default="mistral",
        description="Ollama model name for LLM tasks",
    )

    # --- Qdrant Cloud ---
    qdrant_url: str = Field(
        default="",
        description="Qdrant Cloud cluster URL",
    )
    qdrant_api_key: str = Field(
        default="",
        description="Qdrant Cloud API key",
    )
    qdrant_collection: str = Field(
        default="job-auto",
        description="Qdrant collection name for job embeddings",
    )

    # --- Logging ---
    log_level: str = Field(
        default="INFO",
        description="Logging level (DEBUG, INFO, WARNING, ERROR)",
    )

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": False,
    }


# Singleton settings instance — import this everywhere
settings = Settings()
