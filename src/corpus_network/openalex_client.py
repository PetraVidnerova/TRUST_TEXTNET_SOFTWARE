"""
The one OpenAlex HTTP client both network enrichment stages use.

``find_openalex_ids.py`` and ``fetch_references.py`` used to carry a retry loop
each, and they had drifted apart: one returned the final response, the other
turned a 404 and an exhausted retry budget into the same empty list, so a
failed fetch could not be told from a paper that cites nothing.  :func:`get`
keeps the distinction — it returns the response OpenAlex gave (200, or a
final non-retryable status such as 404), or ``None`` when every attempt failed
— and the caller records which it was.

Every request carries the configured contact (``[openalex].contact``, the
polite pool) and, when one is configured, the API key.  Reading the contact
raises :class:`corpus_config.ConfigError` when none is set, so a stage cannot
issue a request without one.
"""
from __future__ import annotations

import time

import requests

BASE = "https://api.openalex.org"

# Statuses worth another attempt: rate limiting and transient server errors.
RETRYABLE = (429, 500, 502, 503, 504)
MAX_BACKOFF = 30.0

# Indirection so tests can stub the waits out.
sleep = time.sleep


def max_retries(cfg) -> int:
    return int(cfg.get("openalex.max_retries", 6))


def request_delay(cfg) -> float:
    """Pause between successive rows — the polite pool allows ~10 req/s."""
    return float(cfg.get("openalex.request_delay", 0.1))


def get(cfg, url: str, params: dict | None = None, timeout: float = 15):
    """GET ``url`` with retry and backoff; a Response, or None if all attempts failed.

    Retries on network errors and on :data:`RETRYABLE` statuses, honouring
    ``Retry-After``.  A 200 or any other status is returned as is, so the
    caller can tell "OpenAlex answered no" (404) from "OpenAlex could not be
    reached" (``None``).
    """
    params = dict(params or {})
    params["mailto"] = cfg.openalex_contact
    api_key = cfg.openalex_api_key
    if api_key:
        params["api_key"] = api_key
    headers = {"User-Agent": cfg.openalex_user_agent()}

    delay = 1.0
    for _ in range(max(1, max_retries(cfg))):
        try:
            response = requests.get(url, headers=headers, params=params,
                                    timeout=timeout)
        except requests.RequestException:
            sleep(delay)
            delay = min(delay * 2, MAX_BACKOFF)
            continue
        if response.status_code in RETRYABLE:
            try:
                wait = float(response.headers.get("Retry-After", delay))
            except (TypeError, ValueError):
                wait = delay
            sleep(min(wait, MAX_BACKOFF))
            delay = min(delay * 2, MAX_BACKOFF)
            continue
        return response
    return None


def warn_unfinished_lookup(rows, printer=print) -> None:
    """Warn about papers whose OpenAlex lookup is unfinished or failed.

    They have no id yet because the lookup did not finish, not because
    OpenAlex has no match — re-running find_openalex_ids.py settles them.
    """
    pending = sum(1 for r in rows if not str(r.get("openalex_id") or "").strip()
                  and str(r.get("match_method") or "").strip() in ("", "failed"))
    if pending:
        printer(f"WARNING: {pending} paper(s) have an unfinished (blank) or "
                "'failed' OpenAlex lookup, so they have no id yet — re-run "
                "find_openalex_ids.py to settle them")


def work_id(openalex_id: str) -> str:
    """``https://openalex.org/W123`` → ``W123``."""
    return str(openalex_id).rstrip("/").split("/")[-1]
