"""
Hands an accepted order to the client's transport system.

POSTs JSON to ORDER_WEBHOOK_URL: a TMS endpoint, or a small bridge in front of one. Each request carries
an `Idempotency-Key` (the order id, so a retry cannot create a second order) and, when a secret is set,
`X-Signature: sha256=<hmac of the body>`.
"""

from __future__ import annotations

import hashlib
import hmac
import json

import httpx

from strategic_analyst.settings import get_settings


async def deliver(order_id: str, payload: dict, transport: httpx.AsyncBaseTransport | None = None) -> str:
    """Send one order. Returns a short note for the audit trail, or raises httpx.HTTPError."""
    settings = get_settings()
    body = json.dumps(payload, sort_keys=True).encode()
    headers = {"Content-Type": "application/json", "Idempotency-Key": order_id}
    if settings.order_webhook_secret:
        digest = hmac.new(settings.order_webhook_secret.encode(), body, hashlib.sha256).hexdigest()
        headers["X-Signature"] = f"sha256={digest}"
    async with httpx.AsyncClient(timeout=20, transport=transport) as client:
        response = await client.post(settings.order_webhook_url, content=body, headers=headers)
        response.raise_for_status()
    return f"Accepted by the transport system (HTTP {response.status_code})."
