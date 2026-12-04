"""Opt-in, tenant-scoped dispatch to explicitly configured n8n webhooks."""
from __future__ import annotations

import hmac
import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Dict
from urllib.parse import urlparse

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Extra, Field


router = APIRouter(prefix="/api/v1/integrations/n8n", tags=["n8n"])
_AGENCY_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_ACTION_RE = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
_IDEMPOTENCY_RE = re.compile(r"^[A-Za-z0-9._:-]{8,128}$")
_MAX_PAYLOAD_BYTES = 16 * 1024
_MAX_RESPONSE_BYTES = 8 * 1024


class DispatchRequest(BaseModel):
    agency_id: str = Field(..., min_length=1, max_length=64)
    action: str = Field(..., min_length=2, max_length=64)
    data: Dict[str, Any] = Field(default_factory=dict)
    idempotency_key: str | None = Field(default=None, min_length=8, max_length=128)

    class Config:
        extra = Extra.forbid


def _configured_webhooks() -> Dict[str, str]:
    raw = os.environ.get("N8N_ACTION_WEBHOOKS", "")
    if not raw:
        return {}
    try:
        configured = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=503, detail="n8n gateway is not configured") from exc
    if not isinstance(configured, dict):
        raise HTTPException(status_code=503, detail="n8n gateway is not configured")
    return configured


def _auth_matches(authorization: str | None, expected: str) -> bool:
    if not authorization:
        return False
    scheme, separator, supplied = authorization.partition(" ")
    return bool(separator and scheme.lower() == "bearer" and hmac.compare_digest(supplied, expected))


def _validated_webhook(action: str, webhooks: Dict[str, str]) -> str:
    if not _ACTION_RE.fullmatch(action):
        raise HTTPException(status_code=422, detail="invalid action")
    url = webhooks.get(action)
    if not isinstance(url, str):
        raise HTTPException(status_code=404, detail="action is not configured")
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc or parsed.username or parsed.password or parsed.fragment:
        raise HTTPException(status_code=503, detail="n8n gateway is not configured")
    return url


@router.post("/dispatch")
def dispatch_to_n8n(
    payload: DispatchRequest,
    authorization: str | None = Header(default=None),
):
    """Dispatch only allowlisted actions to their configured, authenticated n8n webhook."""
    api_key = os.environ.get("N8N_GATEWAY_API_KEY", "")
    if not api_key:
        raise HTTPException(status_code=503, detail="n8n gateway is not configured")
    if not _auth_matches(authorization, api_key):
        raise HTTPException(status_code=401, detail="unauthorized")

    expected_agency = os.environ.get("N8N_AGENCY_ID", "")
    if not expected_agency or not _AGENCY_ID_RE.fullmatch(expected_agency):
        raise HTTPException(status_code=503, detail="n8n gateway is not configured")
    if not _AGENCY_ID_RE.fullmatch(payload.agency_id):
        raise HTTPException(status_code=422, detail="invalid agency_id")
    if not hmac.compare_digest(payload.agency_id, expected_agency):
        raise HTTPException(status_code=403, detail="agency_id is not authorized")

    webhooks = _configured_webhooks()
    webhook_url = _validated_webhook(payload.action, webhooks)
    for configured_action, configured_url in webhooks.items():
        if not isinstance(configured_action, str) or not _ACTION_RE.fullmatch(configured_action):
            raise HTTPException(status_code=503, detail="n8n gateway is not configured")
        parsed = urlparse(configured_url) if isinstance(configured_url, str) else None
        if not parsed or parsed.scheme != "https" or not parsed.netloc or parsed.username or parsed.password or parsed.fragment:
            raise HTTPException(status_code=503, detail="n8n gateway is not configured")

    try:
        encoded = json.dumps({
            "agency_id": payload.agency_id,
            "action": payload.action,
            "data": payload.data,
            "idempotency_key": payload.idempotency_key,
        }, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="invalid request data") from exc
    if len(encoded) > _MAX_PAYLOAD_BYTES:
        raise HTTPException(status_code=413, detail="request data is too large")
    if payload.idempotency_key and not _IDEMPOTENCY_RE.fullmatch(payload.idempotency_key):
        raise HTTPException(status_code=422, detail="invalid idempotency_key")

    webhook_token = os.environ.get("N8N_WEBHOOK_TOKEN", "")
    if not webhook_token:
        raise HTTPException(status_code=503, detail="n8n gateway is not configured")
    try:
        timeout = float(os.environ.get("N8N_TIMEOUT_SECONDS", "8"))
    except ValueError as exc:
        raise HTTPException(status_code=503, detail="n8n gateway is not configured") from exc
    if not 1 <= timeout <= 30:
        raise HTTPException(status_code=503, detail="n8n gateway is not configured")

    headers = {
        "Authorization": f"Bearer {webhook_token}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "EstateFlow-n8n-gateway/1.0",
    }
    if payload.idempotency_key:
        headers["Idempotency-Key"] = payload.idempotency_key
    request = urllib.request.Request(webhook_url, data=encoded, headers=headers, method="POST")

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            response_body = response.read(_MAX_RESPONSE_BYTES + 1)
            if len(response_body) > _MAX_RESPONSE_BYTES:
                raise HTTPException(status_code=502, detail="n8n returned an invalid response")
            result: Any = None
            if response_body:
                try:
                    result = json.loads(response_body.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    raise HTTPException(status_code=502, detail="n8n returned an invalid response")
            if result is not None and not isinstance(result, (dict, list, str, int, float, bool)):
                raise HTTPException(status_code=502, detail="n8n returned an invalid response")
            return {"status": "accepted", "action": payload.action, "result": result}
    except HTTPException:
        raise
    except urllib.error.HTTPError as exc:
        status_code = 504 if exc.code in (408, 504) else 502
        detail = "n8n request timed out" if status_code == 504 else "n8n request failed"
        raise HTTPException(status_code=status_code, detail=detail) from exc
    except (TimeoutError, urllib.error.URLError) as exc:
        if isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, TimeoutError):
            raise HTTPException(status_code=504, detail="n8n request timed out") from exc
        if isinstance(exc, TimeoutError):
            raise HTTPException(status_code=504, detail="n8n request timed out") from exc
        raise HTTPException(status_code=502, detail="n8n request failed") from exc
    except OSError as exc:
        raise HTTPException(status_code=502, detail="n8n request failed") from exc
