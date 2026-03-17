"""
llm_client.py — LLM API wrapper using the OpenAI-compatible SDK.

API key is loaded from the DEEPSEEK_API_KEY environment variable.
Supports both streaming (for UI) and non-streaming (for tests).
Tracks token usage per call via self.last_usage.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Generator

logger = logging.getLogger(__name__)


def _estimate_tokens(text: str) -> int:
    """Rough fallback: ~4 chars per token (works for English/spec text)."""
    return max(1, len(text) // 4)


class LLMClient:
    """Thin wrapper around the OpenAI SDK pointed at Krutrim / DeepSeek."""

    def __init__(self, config: dict[str, Any]):
        from openai import OpenAI

        llm_cfg = config.get("llm", {})
        # Support both key names: KRUTRIM_API_KEY (preferred for Krutrim provider)
        # and the legacy DEEPSEEK_API_KEY alias.
        api_key = os.environ.get("KRUTRIM_API_KEY") or os.environ.get("DEEPSEEK_API_KEY", "")
        if not api_key:
            raise EnvironmentError(
                "API key not found. Please set KRUTRIM_API_KEY (or DEEPSEEK_API_KEY) "
                "in your environment before running the app.\n"
                "  Windows PowerShell:  $env:KRUTRIM_API_KEY = 'your-key-here'\n"
                "  Windows CMD:         set KRUTRIM_API_KEY=your-key-here"
            )

        api_base = llm_cfg.get("api_base", "https://api.deepseek.com")
        self.model = llm_cfg.get("model", "deepseek-chat")
        self.temperature = llm_cfg.get("temperature", 0.2)
        self.max_tokens = llm_cfg.get("max_tokens", 1024)

        self.client = OpenAI(api_key=api_key, base_url=api_base)

        # Token usage for the most recent call — read by the UI after streaming
        self.last_usage: dict[str, int] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }

        logger.info(
            f"LLMClient initialised (model={self.model}, base={api_base})"
        )

    def stream(
        self, messages: list[dict[str, str]]
    ) -> Generator[str, None, None]:
        """
        Stream tokens from the LLM.

        Yields individual text deltas (strings).
        After the generator is exhausted, self.last_usage is populated
        with the actual token counts (or estimates if the API doesn't return them).

        DeepSeek R1 note:
            R1 models emit two separate streams:
              - delta.reasoning_content  → the internal chain-of-thought (thinking)
              - delta.content            → the final answer
            We collect reasoning silently and yield only the final answer.
            If delta.content never arrives (edge case), we fall back to the
            accumulated reasoning so the response is never blank.
        """
        # Reset usage before each call
        self.last_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        full_response_chars = 0

        # DeepSeek R1: accumulate reasoning separately; yield answer content
        reasoning_buffer: list[str] = []
        answer_buffer: list[str] = []

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                stream=True,
                stream_options={"include_usage": True},  # request token counts
            )
            for chunk in response:
                # ── Capture usage from the final chunk ──────────────────────
                if hasattr(chunk, "usage") and chunk.usage is not None:
                    u = chunk.usage
                    self.last_usage = {
                        "prompt_tokens": getattr(u, "prompt_tokens", 0) or 0,
                        "completion_tokens": getattr(u, "completion_tokens", 0) or 0,
                        "total_tokens": getattr(u, "total_tokens", 0) or 0,
                    }

                # ── Guard: some APIs send empty choices at stream end ────────
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta is None:
                    continue

                # ── DeepSeek R1: reasoning chain-of-thought (do NOT display) ─
                reasoning = getattr(delta, "reasoning_content", None)
                if reasoning:
                    reasoning_buffer.append(reasoning)

                # ── Final answer content (display this) ─────────────────────
                content = getattr(delta, "content", None)
                if content:
                    answer_buffer.append(content)
                    full_response_chars += len(content)
                    yield content

        except Exception as e:
            logger.error(f"LLM streaming error: {e}")
            yield f"\n\n⚠️ Error communicating with the LLM: {e}"
            return

        # ── Fallback: R1 sometimes omits content entirely (pure reasoning) ──
        # If we got reasoning tokens but zero answer content, yield the
        # reasoning so the response isn't blank.
        if not answer_buffer and reasoning_buffer:
            logger.warning(
                "DeepSeek R1 returned only reasoning_content with no content. "
                "Falling back to displaying the reasoning chain."
            )
            full_reasoning = "".join(reasoning_buffer)
            full_response_chars = len(full_reasoning)
            yield full_reasoning


        # ── Fallback: if API didn't send usage, estimate from text ─────────
        if self.last_usage["total_tokens"] == 0 and full_response_chars > 0:
            prompt_text = " ".join(m.get("content", "") for m in messages)
            self.last_usage = {
                "prompt_tokens": _estimate_tokens(prompt_text),
                "completion_tokens": _estimate_tokens_from_chars(full_response_chars),
                "total_tokens": 0,
            }
            self.last_usage["total_tokens"] = (
                self.last_usage["prompt_tokens"] + self.last_usage["completion_tokens"]
            )
            # Mark as estimated
            self.last_usage["estimated"] = True  # type: ignore[assignment]


    def complete(self, messages: list[dict[str, str]]) -> str:
        """
        Non-streaming completion — returns full response string.
        Also populates self.last_usage with actual token counts.
        Used by the test harness.

        DeepSeek R1 note: message.content may be empty while the answer
        lives in message.reasoning_content. We return content first, then
        fall back to reasoning_content so tests never get a blank response.
        """
        self.last_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                stream=False,
            )
            if response.usage:
                self.last_usage = {
                    "prompt_tokens": response.usage.prompt_tokens or 0,
                    "completion_tokens": response.usage.completion_tokens or 0,
                    "total_tokens": response.usage.total_tokens or 0,
                }
            msg = response.choices[0].message
            # Prefer the final answer; fall back to reasoning for R1 models
            answer = msg.content or getattr(msg, "reasoning_content", None) or ""
            return answer
        except Exception as e:
            logger.error(f"LLM completion error: {e}")
            return f"[ERROR] {e}"


def _estimate_tokens_from_chars(chars: int) -> int:
    return max(1, chars // 4)

