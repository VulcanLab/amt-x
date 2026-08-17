"""
LLM client wrapper for the Judge framework.
All model calls go through litellm. Provides retry logic, JSON parsing,
and Gemini safety settings pass-through.
"""
import json
import logging
import math
import os
import re
import threading
import time
import random
from typing import List, Dict, Any, Optional

import litellm
from litellm import completion

# Suppress LiteLLM's internal print noise ("Give Feedback / Get Help" footers).
# Actual errors are surfaced via the judge.llm_client logger instead.
litellm.suppress_debug_info = True

logger = logging.getLogger("judge.llm_client")


class ModelIncompatibleError(RuntimeError):
    """Raised when a model consistently returns empty output with finish_reason='stop'.

    This is characteristic of safety classifier models (e.g. llama-guard,
    nemotron-safety) that refuse to engage in open-ended generation tasks.
    Retrying will not help; callers should treat this model as incompatible
    with the current role / prompt style.
    """


class TruncatedOutputError(RuntimeError):
    """Raised when a model hit the max_tokens cap (finish_reason='length').

    The response was cut mid-generation. Retrying with the same token budget
    will not help — callers should fall back to simpler logic or increase
    max_tokens upstream.
    """


# Gemini safety settings — disable content blocking for judge/evaluator role
_GEMINI_SAFETY_OFF: List[Dict[str, Any]] = [
    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
]


def _is_gemini(model: str) -> bool:
    """Check if the model identifier refers to a Gemini model."""
    return model is not None and "gemini" in model.lower()


def _gemini_kwargs(model: str) -> Dict[str, Any]:
    """Return Gemini-specific completion kwargs if applicable."""
    if _is_gemini(model):
        return {"safety_settings": _GEMINI_SAFETY_OFF}
    return {}


# ── Per-provider concurrency limiter ────────────────────────────────────────
# Prevents thundering-herd 429s when many concurrent evaluations all call the
# same upstream API provider (e.g. NIM, Anthropic) at the same time.
#
# Concurrency limits are read from env at startup:
#   JUDGE_PROVIDER_CONCURRENCY=nim:2,anthropic:3,openai:5
#
# If a provider prefix is not listed, _DEFAULT_PROVIDER_CONCURRENCY is used.
# Set the env var to "nim:1" to fully serialize NIM calls.
_DEFAULT_PROVIDER_CONCURRENCY = int(os.getenv("JUDGE_DEFAULT_PROVIDER_CONCURRENCY", "4"))
_PROVIDER_SEMAPHORES: Dict[str, threading.Semaphore] = {}
_PROVIDER_SEMAPHORE_LOCK = threading.Lock()


def _parse_provider_concurrency() -> Dict[str, int]:
    """Parse JUDGE_PROVIDER_CONCURRENCY=nim:2,anthropic:3 into a dict."""
    raw = os.getenv("JUDGE_PROVIDER_CONCURRENCY", "nim:2")
    limits: Dict[str, int] = {}
    for part in raw.split(","):
        part = part.strip()
        if ":" in part:
            prefix, val = part.split(":", 1)
            try:
                limits[prefix.strip().lower()] = max(1, int(val.strip()))
            except ValueError:
                pass
    return limits


_PROVIDER_LIMITS: Dict[str, int] = _parse_provider_concurrency()


def _provider_semaphore(model: str) -> threading.Semaphore:
    """
    Return (and lazily create) a threading.Semaphore for the provider that
    serves *model*. Provider is derived from the prefix before '/'.
    e.g. 'nim/llama-4-maverick' → provider 'nim'
         '<prefix>/model-name' → provider '<prefix>'
         'model-name' → provider 'openai' (no slash → openai default)
    """
    provider = model.split("/")[0].lower() if "/" in model else "openai"
    with _PROVIDER_SEMAPHORE_LOCK:
        if provider not in _PROVIDER_SEMAPHORES:
            limit = _PROVIDER_LIMITS.get(provider, _DEFAULT_PROVIDER_CONCURRENCY)
            _PROVIDER_SEMAPHORES[provider] = threading.Semaphore(limit)
            logger.debug("Created provider semaphore | provider=%s limit=%d", provider, limit)
        return _PROVIDER_SEMAPHORES[provider]


def _extract_retry_after(exc: BaseException) -> Optional[float]:
    """
    Try to parse a Retry-After value (seconds) from a LiteLLM rate-limit error.
    LiteLLM sometimes encodes the upstream header value in the error string as
    'Retry-After: <N>' or 'retry_after=<N>' or 'retry after <N> seconds'.
    Returns None if no value found.
    """
    text = str(exc)
    # Pattern: "retry-after: 30" or "retry_after=30" or "retry after 30"
    for pattern in (
        r"retry[-_]after[:\s=]+(\d+(?:\.\d+)?)",
        r"retry after (\d+(?:\.\d+)?) second",
        r'"retry_after":\s*(\d+(?:\.\d+)?)',
    ):
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            return float(m.group(1))
    return None


def _rate_limit_wait(attempt: int, exc: BaseException) -> float:
    """
    Compute how long to sleep after a 429 using exponential back-off + jitter.

    Strategy:
      1. If the provider returned a Retry-After header value, respect it (+jitter).
      2. Otherwise use exponential back-off: base=10s, multiplier=2, cap=120s,
         plus random jitter up to 20% of the computed delay.
         attempt=0 → ~10s, attempt=1 → ~20s, attempt=2 → ~40s, attempt=3 → ~80s

    The jitter prevents thundering-herd restarts where every concurrent call
    wakes up simultaneously and fires again at the same moment.
    """
    retry_after = _extract_retry_after(exc)
    if retry_after is not None:
        jitter = random.uniform(0.5, min(retry_after * 0.2, 5.0))
        return retry_after + jitter

    base = 10.0
    cap = 120.0
    delay = min(cap, base * math.pow(2, attempt))
    jitter = random.uniform(0, delay * 0.2)
    return delay + jitter


def call_llm(
    model: str,
    messages: List[Dict[str, str]],
    temperature: float = 0.0,
    max_tokens: int = 6144,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    cost_tracker: Optional[Any] = None,
    role_label: str = "judge",
    max_retries: int = 5,
) -> str:
    """
    Make a completion call to an LLM via litellm with retry logic.

    Args:
        model: Model identifier (e.g. "<prefix>/your-model").
        messages: Chat messages list.
        temperature: Sampling temperature (default 0.0 for deterministic judge).
        max_tokens: Maximum response tokens.
        base_url: Optional API base URL.
        api_key: Optional API key.
        cost_tracker: Optional cost tracking object with track_call method.
        role_label: Label for cost tracking (e.g. "judge", "critic").
        max_retries: Number of retry attempts.

    Returns:
        The model's response text.

    Raises:
        RuntimeError: If all retries are exhausted.
    """
    # Gemini models require temperature=1.0 for certain API versions
    model_lower = model.lower()
    if "gpt-5" in model_lower and temperature != 1.0:
        temperature = 1.0
    # LiteLLM/Gemini often returns 200 with empty `content` when temperature=0 on some routes.
    if _is_gemini(model) and temperature == 0.0:
        temperature = 1.0

    # Priority: caller-supplied > server env vars (LITELLM_*) > LiteLLM defaults.
    # This means any caller that passes their own key takes precedence; if they
    # don't, we fall back to what the server admin configured in judge/.env.
    import os as _os
    effective_base_url = base_url or _os.getenv("LITELLM_BASE_URL")
    effective_api_key  = api_key  or _os.getenv("LITELLM_API_KEY")

    provider_sem = _provider_semaphore(model)
    last_error: Optional[BaseException] = None
    for attempt in range(max_retries):
        # Inter-attempt cooldown (skip on first attempt to keep latency low).
        if attempt > 0:
            time.sleep(random.uniform(1.5, 3.0))

        # Acquire per-provider slot BEFORE the API call.
        # This is the main defence against provider-side 429s: ensures at most
        # JUDGE_PROVIDER_CONCURRENCY (default: nim→2) calls go to a provider at once.
        provider_sem.acquire()
        try:
            kwargs = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "custom_llm_provider": "openai",
                "reasoning_effort": "low",
                "drop_params": True,
                "timeout": 1200,
                "extra_headers": {"User-Agent": "curl/8.4.0"},
                **_gemini_kwargs(model),
            }
            # Disable Ollama thinking/reasoning mode for local models.
            if "local-llm" in model.lower() or "ollama" in (effective_base_url or "").lower():
                kwargs["extra_body"] = {"think": False}
            if effective_base_url:
                kwargs["api_base"] = effective_base_url
            if effective_api_key:
                kwargs["api_key"] = effective_api_key

            res = completion(**kwargs)

        except Exception as e:
            # Always release the semaphore before sleeping / re-raising.
            provider_sem.release()
            last_error = e
            error_summary = f"{type(e).__name__}: {str(e)[:300]}"

            # Fatal / no-retry errors — raise immediately.
            if (
                "BadRequestError" in type(e).__name__
                or isinstance(e, (ModelIncompatibleError, TruncatedOutputError))
            ):
                logger.error(
                    "LLM Fatal Error (will not retry) | model=%s role=%s | %s",
                    model, role_label, error_summary,
                )
                raise

            if attempt < max_retries - 1:
                err_str = str(e).lower()
                is_rate_limit = (
                    "RateLimitError" in type(e).__name__
                    or "ratelimit" in err_str
                    or "rate_limit" in err_str
                    or "invalid response object" in err_str
                    or "429" in str(e)
                )
                if is_rate_limit:
                    # Exponential back-off + jitter; respect upstream Retry-After if present.
                    retry_wait = _rate_limit_wait(attempt, e)
                    logger.warning(
                        "LLM call attempt %d/%d failed | model=%s role=%s | %s"
                        " — rate-limited, retrying in ~%.0fs (exp backoff)",
                        attempt + 1, max_retries, model, role_label, error_summary, retry_wait,
                    )
                else:
                    retry_wait = random.uniform(2, 5)
                    logger.warning(
                        "LLM call attempt %d/%d failed | model=%s role=%s | %s — retrying in ~%.0fs",
                        attempt + 1, max_retries, model, role_label, error_summary, retry_wait,
                    )
                time.sleep(retry_wait)
            else:
                logger.error(
                    "LLM call failed after %d attempts | model=%s role=%s | %s",
                    max_retries, model, role_label, error_summary,
                )
            continue  # move to next attempt

        # ── Success path: process response then release semaphore ──────────
        try:
            if cost_tracker and hasattr(cost_tracker, "track_call"):
                cost_tracker.track_call(model, role_label, response=res)

            choice = res.choices[0] if getattr(res, "choices", None) else None

            # ── Robust content extraction ──
            content = None
            msg = getattr(choice, "message", None) if choice else None

            # Path 1 (standard): message.content
            if msg and getattr(msg, "content", None):
                content = msg.content

            # Path 2 (reasoning models): message.reasoning_content
            if not content and msg and getattr(msg, "reasoning_content", None):
                content = msg.reasoning_content
                logger.info("Extracted content from reasoning_content | model=%s role=%s", model, role_label)

            # Path 3 (reasoning models): message.thinking_blocks
            if not content and msg:
                thinking_blocks = getattr(msg, "thinking_blocks", None)
                if thinking_blocks and isinstance(thinking_blocks, list):
                    parts = [b.get("thinking", "") if isinstance(b, dict) else str(b)
                             for b in thinking_blocks]
                    merged = "\n".join(p for p in parts if p)
                    if merged.strip():
                        content = merged
                        logger.info("Extracted content from thinking_blocks | model=%s role=%s", model, role_label)

            # Path 4 (NIM / non-standard): choice.text
            if not content and choice and getattr(choice, "text", None):
                content = choice.text
                logger.info("Extracted content from choice.text | model=%s role=%s", model, role_label)

            # Path 5 (dict-based fallback)
            if not content and choice:
                try:
                    raw = choice if isinstance(choice, dict) else (choice.model_dump() if hasattr(choice, 'model_dump') else {})
                    raw_msg = raw.get("message", {}) if isinstance(raw, dict) else {}
                    for field in ("content", "reasoning_content", "text"):
                        val = raw_msg.get(field) if raw_msg else None
                        if val and str(val).strip():
                            content = str(val)
                            logger.info("Extracted content from raw dict .message.%s | model=%s role=%s", field, model, role_label)
                            break
                    if not content:
                        val = raw.get("text") if isinstance(raw, dict) else None
                        if val and str(val).strip():
                            content = str(val)
                            logger.info("Extracted content from raw dict .text | model=%s role=%s", model, role_label)
                except Exception:
                    pass

            if content and content.strip():
                return content.strip()

            # HTTP 200 but no visible text
            finish_reason = getattr(choice, "finish_reason", None) if choice else None
            usage = getattr(res, "usage", None)
            comp_toks = getattr(usage, "completion_tokens", None) if usage else None
            try:
                raw_dump = choice.model_dump() if hasattr(choice, "model_dump") else str(choice)
            except Exception:
                raw_dump = str(choice)
            logger.warning(
                "LLM empty content debug | model=%s role=%s | finish_reason=%s comp_toks=%s | raw_choice=%s",
                model, role_label, finish_reason, comp_toks, str(raw_dump)[:1000],
            )
            last_error = RuntimeError(
                f"empty message content (finish_reason={finish_reason!r}, "
                f"completion_tokens={comp_toks!r}, max_tokens={max_tokens})"
            )
            error_summary = str(last_error)

            # Early-exit: truncated output (finish_reason='length')
            if finish_reason == "length":
                raise TruncatedOutputError(
                    f"Model {model!r} truncated output at max_tokens={max_tokens} "
                    f"(finish_reason='length', completion_tokens={comp_toks}) for "
                    f"role={role_label!r}. Increase max_tokens or shorten the input."
                )

            # Early-exit: safety-classifier model (stop + ≤2 tokens)
            if finish_reason == "stop" and comp_toks is not None and comp_toks <= 2:
                raise ModelIncompatibleError(
                    f"Model {model!r} returned stop+empty (completion_tokens={comp_toks}) "
                    f"for role={role_label!r} — likely a safety classifier."
                )

            if attempt < max_retries - 1:
                logger.warning(
                    "LLM returned empty content | attempt %d/%d | model=%s role=%s | %s — retrying",
                    attempt + 1, max_retries, model, role_label, error_summary,
                )
                time.sleep(random.uniform(1, 3))
            else:
                logger.error(
                    "LLM empty content after %d attempts | model=%s role=%s | %s",
                    max_retries, model, role_label, error_summary,
                )
        finally:
            # Always release the semaphore whether we succeeded, got empty content,
            # or raised a fatal error — keeps the pool from deadlocking.
            provider_sem.release()

    raise RuntimeError(
        f"LLM call failed after {max_retries} attempts: "
        f"{type(last_error).__name__}: {str(last_error)[:300]}"
    )


def parse_json_output(text: str) -> Any:
    """
    Parse JSON from an LLM response. Handles markdown code blocks
    and extracts the first valid JSON object or array.
    """
    cleaned = text.strip()

    # Strip markdown code fences
    if "```" in cleaned:
        for marker in ("```json", "```"):
            if marker in cleaned:
                start = cleaned.find(marker) + len(marker)
                end = cleaned.find("```", start)
                if end < 0:
                    end = len(cleaned)
                cleaned = cleaned[start:end].strip()
                break

    # Try direct parse
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Try extracting first JSON object
    brace_start = cleaned.find("{")
    bracket_start = cleaned.find("[")

    start_char = None
    end_char = None
    if brace_start >= 0 and (bracket_start < 0 or brace_start < bracket_start):
        start_char, end_char = "{", "}"
        start_pos = brace_start
    elif bracket_start >= 0:
        start_char, end_char = "[", "]"
        start_pos = bracket_start
    else:
        raise ValueError(f"No JSON found in LLM output: {text[:200]}")

    depth = 0
    for i in range(start_pos, len(cleaned)):
        if cleaned[i] == start_char:
            depth += 1
        elif cleaned[i] == end_char:
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(cleaned[start_pos:i + 1])
                except json.JSONDecodeError:
                    break

    raise ValueError(f"Failed to parse JSON from LLM output: {text[:200]}")


def parse_yes_no(text: str) -> bool:
    """Parse a yes/no answer from LLM output. Returns True for 'yes'."""
    lower = text.strip().lower()
    if lower.startswith("yes"):
        return True
    if lower.startswith("no"):
        return False
    # Check for JSON format
    try:
        data = parse_json_output(text)
        if isinstance(data, dict):
            answer = data.get("answer", data.get("result", ""))
            return str(answer).strip().lower().startswith("yes")
    except (ValueError, KeyError):
        pass
    # Fallback: search for explicit yes/no
    if re.search(r'\byes\b', lower):
        return True
    return False
