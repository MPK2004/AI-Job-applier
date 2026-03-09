"""
Ollama LLM Client.

Provides async access to the local Ollama API for text generation tasks:
    - Resume summary rewriting
    - Cover letter generation
    - Job-specific skill emphasis
"""

import asyncio
from typing import Optional

import httpx

from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)


class OllamaClient:
    """
    Async client for the Ollama REST API.

    Ollama must be running locally or be accessible at the configured URL.
    """

    def __init__(self):
        self.base_url = settings.ollama_base_url.rstrip("/")
        self.model = settings.ollama_model
        self._available = None

    async def is_available(self) -> bool:
        """Check if Ollama is running and the model is available."""
        if self._available is not None:
            return self._available

        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{self.base_url}/api/tags")
                if resp.status_code == 200:
                    models = [m["name"] for m in resp.json().get("models", [])]
                    # Check if the configured model is available (match without tag)
                    self._available = any(
                        self.model in m for m in models
                    )
                    if not self._available:
                        logger.warning(
                            "Ollama model '%s' not found. Available: %s",
                            self.model,
                            models,
                        )
                    return self._available
        except Exception as e:
            logger.warning("Ollama not reachable at %s: %s", self.base_url, e)
            self._available = False
            return False

    async def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> Optional[str]:
        """
        Generate text using the Ollama API.

        Args:
            prompt: The user prompt.
            system: Optional system prompt.
            temperature: Creativity level (0 = deterministic, 1 = creative).
            max_tokens: Maximum response length.

        Returns:
            Generated text or None if unavailable.
        """
        if not await self.is_available():
            logger.warning("Ollama unavailable -- skipping generation")
            return None

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        if system:
            payload["system"] = system

        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                resp = await client.post(
                    f"{self.base_url}/api/generate",
                    json=payload,
                )
                resp.raise_for_status()
                result = resp.json()
                return result.get("response", "").strip()

        except httpx.TimeoutException:
            logger.error("Ollama generation timed out (120s)")
            return None
        except Exception as e:
            logger.error("Ollama generation failed: %s", e)
            return None

    async def generate_chat(
        self,
        messages: list,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> Optional[str]:
        """
        Generate using the chat API (for multi-turn conversations).

        Args:
            messages: List of {"role": "system|user|assistant", "content": "..."} dicts.
            temperature: Creativity level.
            max_tokens: Maximum response length.

        Returns:
            Generated text or None.
        """
        if not await self.is_available():
            return None

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }

        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                resp = await client.post(
                    f"{self.base_url}/api/chat",
                    json=payload,
                )
                resp.raise_for_status()
                result = resp.json()
                return result.get("message", {}).get("content", "").strip()

        except Exception as e:
            logger.error("Ollama chat generation failed: %s", e)
            return None
