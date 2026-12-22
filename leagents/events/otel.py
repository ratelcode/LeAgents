"""Optional OTLP/HTTP exporter for loop events.

Off unless ``LEAGENTS_OTEL_ENDPOINT`` is set (for example
``http://localhost:4318``). Export failures never affect the loop.
"""

from __future__ import annotations

import hashlib
import json
import urllib.error
import urllib.request

from leagents.events.bus import Event


def _hex_id(text: str, nbytes: int) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[: nbytes * 2]


def span_body(event: Event) -> dict:
    start_ns = int(event.ts * 1_000_000_000)
    duration_s = float(event.payload.get("duration_s") or 0.0)
    end_ns = start_ns + int(duration_s * 1_000_000_000)
    attributes = [
        {"key": "leagents.stage", "value": {"stringValue": event.stage}},
        {"key": "leagents.kind", "value": {"stringValue": event.kind}},
        {"key": "leagents.run_id", "value": {"stringValue": event.run_id}},
    ]
    if event.cycle is not None:
        attributes.append(
            {"key": "leagents.cycle", "value": {"intValue": str(event.cycle)}}
        )
    return {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [
                        {"key": "service.name", "value": {"stringValue": "leagents"}}
                    ]
                },
                "scopeSpans": [
                    {
                        "scope": {"name": "leagents.events"},
                        "spans": [
                            {
                                "traceId": _hex_id(event.run_id, 16),
                                "spanId": _hex_id(
                                    f"{event.run_id}:{event.cycle}:{event.stage}:{event.kind}:{event.ts}",
                                    8,
                                ),
                                "name": f"{event.stage}/{event.kind}",
                                "kind": 1,
                                "startTimeUnixNano": str(start_ns),
                                "endTimeUnixNano": str(end_ns),
                                "attributes": attributes,
                            }
                        ],
                    }
                ],
            }
        ]
    }


def make_otel_subscriber(endpoint: str):
    url = endpoint.rstrip("/") + "/v1/traces"

    def _export(event: Event) -> None:
        body = json.dumps(span_body(event)).encode()
        request = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=0.4):
                return
        except (urllib.error.URLError, TimeoutError, OSError):
            return

    return _export
