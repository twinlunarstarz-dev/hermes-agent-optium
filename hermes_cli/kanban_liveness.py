"""Liveness evidence a heartbeat timestamp cannot express: is the local model busy?

A worker whose model runs on this host's llama.cpp router can spend longer than the
claim TTL inside one tool-free LLM call. No tool calls means no ``kanban_heartbeat``,
and on installs where the auto-heartbeat bridge never lands, ``last_heartbeat_at``
goes stale while the router is demonstrably generating for that worker. Reading that
silence as "wedged" reclaims a healthy worker, kills it, and restarts the stage from
zero (dbz-shorts: five consecutive QA runs lost this way before the card body had to
carry a manual heartbeat cadence).

``local_llm_busy()`` asks the router the reclaim paths cannot otherwise ask:

    True   a loaded model has a processing slot -> positive evidence of live work
    False  the router answered and every loaded slot is idle -> silence stands
    None   no local router to ask, or it did not answer -> callers keep their
           existing behaviour, so cloud-provider installs are unaffected

So a reclaim that used to read "no heartbeat for 60m" now reads "no heartbeat for 60m
AND the local model is not processing", which is the operator rule for this host.
Set ``HERMES_KANBAN_LLM_IDLE_GATE=0`` (or ``kanban.llm_idle_gate: false``) to restore
heartbeat-only reclaim.
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.parse
import urllib.request
from typing import Any, Optional

logger = logging.getLogger(__name__)

_TIMEOUT_SECONDS = 3.0
# One tick can evaluate several stale rows; probing per row would multiply the
# requests and let a slow router stall the tick. 15s is far below the 1h silence
# window the gate only ever evaluates inside, so the cache cannot hide a flip.
_CACHE_TTL_SECONDS = 15.0
_cache: tuple[float, Optional[bool]] = (0.0, None)

# Providers that serve from this host. A cloud provider has no /slots endpoint, so
# listing it would only ever produce None while burning a request per tick.
_LOCAL_PROVIDER_HINTS = ("local-llama", "localai", "llama.cpp", "llamacpp")
_LOADED_STATES = ("loaded", "ready", "loading")


def gate_enabled() -> bool:
    """Whether a live worker's stale heartbeat must be corroborated by an idle model.

    ``HERMES_KANBAN_LLM_IDLE_GATE`` wins over ``kanban.llm_idle_gate`` so an operator
    can flip the behaviour for one gateway process without touching config.
    """
    raw = (os.environ.get("HERMES_KANBAN_LLM_IDLE_GATE") or "").strip().lower()
    if not raw:
        try:
            from hermes_cli.config import load_config_readonly

            value: Any = ((load_config_readonly() or {}).get("kanban") or {}).get("llm_idle_gate")
        except Exception:
            return True
        if isinstance(value, bool):
            return value
        raw = str(value or "").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _is_host_local(api: str) -> bool:
    """Whether ``api`` points at this machine (loopback, private, or the WSL host IP)."""
    host = urllib.parse.urlsplit(api).hostname or ""
    if host in ("localhost", "127.0.0.1", "::1", "0.0.0.0"):
        return True
    if host.startswith("10.") or host.startswith("192.168.") or host.startswith("172."):
        return True
    return False


def _normalise_base(api: str) -> str:
    """``.../v1`` -> root, because ``/slots`` and ``/v1/models`` are siblings of it."""
    base = (api or "").strip().rstrip("/")
    if base.endswith("/v1"):
        base = base[: -len("/v1")]
    return base


def _candidate_bases() -> list[str]:
    """Host-local provider roots to probe, explicit env first, de-duplicated in order."""
    bases: list[str] = []
    raw = (os.environ.get("HERMES_KANBAN_LLM_BASE_URLS") or "").strip()
    if raw:
        bases.extend(part.strip() for part in raw.split(",") if part.strip())
    try:
        from hermes_cli.config import load_config_readonly

        providers = ((load_config_readonly() or {}).get("providers") or {})
    except Exception:
        providers = {}
    if isinstance(providers, dict):
        for name, spec in providers.items():
            if not isinstance(spec, dict):
                continue
            api = str(spec.get("api") or "").strip()
            if not api:
                continue
            if any(hint in str(name).lower() for hint in _LOCAL_PROVIDER_HINTS) or _is_host_local(api):
                bases.append(api)
    out: list[str] = []
    seen: set[str] = set()
    for base in bases:
        normalised = _normalise_base(base)
        if normalised and normalised not in seen:
            seen.add(normalised)
            out.append(normalised)
    return out


def _headers_for(base: str) -> dict[str, str]:
    """Bearer token from the matching provider's ``key_env``, when it resolves."""
    try:
        from hermes_cli.config import load_config_readonly

        providers = ((load_config_readonly() or {}).get("providers") or {})
    except Exception:
        return {}
    if not isinstance(providers, dict):
        return {}
    for spec in providers.values():
        if not isinstance(spec, dict) or _normalise_base(str(spec.get("api") or "")) != base:
            continue
        key = (os.environ.get(str(spec.get("key_env") or "")) or "").strip()
        if key:
            return {"Authorization": f"Bearer {key}"}
    return {}


def _get_json(url: str, headers: dict[str, str], timeout: float) -> Any:
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def _router_busy(base: str, timeout: float) -> Optional[bool]:
    """``True``/``False`` for one router, ``None`` when its state could not be read.

    Never guesses: a failed ``/slots`` read for a loaded model returns ``None`` rather
    than ``False`` so an unreadable router cannot be mistaken for an idle one.
    """
    headers = _headers_for(base)
    try:
        payload = _get_json(f"{base}/v1/models", headers, timeout)
    except Exception:
        return None
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        return None

    loaded = [
        str(model.get("id") or "")
        for model in data
        if isinstance(model, dict)
        and str((model.get("status") or {}).get("value") or "").lower() in _LOADED_STATES
    ]
    loaded = [mid for mid in loaded if mid]
    if not loaded:
        # Reachable, nothing loaded: nothing can be generating.
        return False

    probed = False
    for model_id in loaded:
        try:
            slots = _get_json(
                f"{base}/slots?model={urllib.parse.quote(model_id)}", headers, timeout
            )
        except Exception:
            continue
        probed = True
        if isinstance(slots, dict):
            slots = [slots]
        if isinstance(slots, list) and any(
            isinstance(slot, dict) and slot.get("is_processing") for slot in slots
        ):
            return True
    return False if probed else None


def local_llm_busy(*, timeout: float = _TIMEOUT_SECONDS, use_cache: bool = True) -> Optional[bool]:
    """Whether any host-local model server is processing right now.

    ``True`` when a loaded model has a processing slot, ``False`` when every probed
    router answered with idle slots, ``None`` when there is no local router to ask or
    none answered. Cached for ``_CACHE_TTL_SECONDS`` unless ``use_cache`` is False.
    """
    global _cache
    now = time.monotonic()
    if use_cache and (now - _cache[0]) < _CACHE_TTL_SECONDS:
        return _cache[1]

    bases = _candidate_bases()
    if not bases:
        _cache = (now, None)
        return None

    answered = False
    verdict: Optional[bool] = None
    for base in bases:
        busy = _router_busy(base, timeout)
        if busy is None:
            continue
        answered = True
        if busy:
            verdict = True
            break
    if verdict is None and answered:
        verdict = False
    _cache = (now, verdict)
    return verdict


def llm_processing_veto() -> bool:
    """True only on positive evidence: the gate is on and a local model is generating."""
    if not gate_enabled():
        return False
    try:
        return local_llm_busy() is True
    except Exception:
        logger.debug("local model liveness probe failed", exc_info=True)
        return False
