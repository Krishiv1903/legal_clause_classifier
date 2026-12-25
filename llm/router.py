
import threading
import time
import re

from llm.classifier import GroqClassifier, GeminiClassifier
from logger import logger


class HybridLLMRouter:
    def __init__(self):
        self.providers = []
        self.lock = threading.Lock()

        # Stores the time until which a provider should be skipped.
        self.provider_cooldowns = {
            "Groq": 0.0,
            "Gemini": 0.0
        }

        # Groq is primary; Gemini is fallback.
        try:
            self.providers.append(("Groq", GroqClassifier()))
        except ValueError as error:
            logger.warning(
                "Groq provider unavailable",
                extra={
                    "event": "provider_unavailable",
                    "data": {"provider": "Groq", "error": str(error)}
                }
            )

        try:
            self.providers.append(("Gemini", GeminiClassifier()))
        except ValueError as error:
            logger.warning(
                "Gemini provider unavailable",
                extra={
                    "event": "provider_unavailable",
                    "data": {"provider": "Gemini", "error": str(error)}
                }
            )

        if not self.providers:
            raise ValueError("No LLM provider is configured.")

    
    def _get_cooldown(self, name, error):
        error_message = str(error).lower()

        retry_patterns = [
            r"""retryDelay["']?\s*:\s*["']?(\d+(?:\.\d+)?)s""",
            r"""retry\s+in\s+(\d+(?:\.\d+)?)s"""
        ]

        retry_seconds = None

        for pattern in retry_patterns:
            match = re.search(pattern, str(error), re.IGNORECASE)
            if match:
                retry_seconds = int(float(match.group(1))) + 10
                break

        # Daily free-tier quota exhausted.
        daily_quota = any(term in error_message for term in [
            "per day",
            "requests_per_day",
            "generate_content_free_tier_requests",
            "daily limit"
        ])

        if daily_quota:
            return retry_seconds if retry_seconds is not None else 86400

        # Rate limiting / temporary quota exhaustion.
        if any(term in error_message for term in [
            "429",
            "resource_exhausted",
            "rate limit",
            "too many requests"
        ]):
            return retry_seconds if retry_seconds is not None else 60

        # Temporary server errors.
        if any(term in error_message for term in [
            "503",
            "unavailable",
            "500",
            "502",
            "504",
            "server error"
        ]):
            return retry_seconds if retry_seconds is not None else (
                60 if name == "Gemini" else 30
            )

        return 0

    
    def _is_in_cooldown(self, name):
        with self.lock:
            cooldown_until = self.provider_cooldowns.get(name, 0.0)

        return time.monotonic() < cooldown_until

    def _set_cooldown(self, name, seconds):
        if seconds <= 0:
            return

        cooldown_until = time.monotonic() + seconds

        with self.lock:
            self.provider_cooldowns[name] = cooldown_until

        logger.warning(
            "LLM provider placed in cooldown",
            extra={
                "event": "provider_cooldown",
                "data": {
                    "provider": name,
                    "cooldown_seconds": seconds
                }
            }
        )

    def _reset_cooldown(self, name):
        with self.lock:
            self.provider_cooldowns[name] = 0.0

    def classify(self, clause, categories, semantic_context, graph_context):
        errors = []
        available_provider_found = False

        # Providers are always attempted in priority order:
        # Groq first, Gemini second.
        for name, provider in self.providers:

            if self._is_in_cooldown(name):
                logger.info(
                    "Skipping provider due to cooldown",
                    extra={
                        "event": "provider_skipped",
                        "data": {"provider": name}
                    }
                )
                continue

            available_provider_found = True

            try:
                logger.info(
                    "Calling LLM provider",
                    extra={
                        "event": "llm_provider_start",
                        "data": {"provider": name}
                    }
                )

                result = provider.classify(
                    clause,
                    categories,
                    semantic_context,
                    graph_context
                )

                self._reset_cooldown(name)
                result["provider"] = name

                logger.info(
                    "LLM classification successful",
                    extra={
                        "event": "llm_provider_success",
                        "data": {"provider": name}
                    }
                )

                return result

            except Exception as error:
                error_message = str(error)
                errors.append(f"{name}: {error_message}")

                logger.warning(
                    "LLM provider failed",
                    extra={
                        "event": "llm_provider_failure",
                        "data": {
                            "provider": name,
                            "error": error_message
                        }
                    }
                )

                cooldown_seconds = self._get_cooldown(name, error)
                self._set_cooldown(name, cooldown_seconds)

        if not available_provider_found:
            raise RuntimeError(
                "All LLM providers are currently in cooldown."
            )

        raise RuntimeError(
            "All LLM providers failed: " + "; ".join(errors)
        )
