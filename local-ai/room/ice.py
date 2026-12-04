"""ICE servers for the room's video call: STUN always, plus a TURN relay when one is configured.

With STUN only, the two browsers must reach each other directly. That fails when either side is
behind a carrier NAT (a phone hotspot, mobile data) or a strict firewall, and the interviewer sees
"could not connect" even though the candidate joined. A TURN server relays the call instead. The
media stays end-to-end encrypted (DTLS-SRTP), so the relay passes it on without seeing or hearing it.

Set one of these in the environment or ~/.openmeet/room.env:
- OPENMEET_TURN_CLOUDFLARE_KEY_ID and OPENMEET_TURN_CLOUDFLARE_TOKEN: a Cloudflare Realtime TURN key
  (dashboard: Realtime > TURN Server > Create). Short-lived credentials are generated from it, so
  the key itself never reaches a browser.
- OPENMEET_TURN_URLS (comma-separated turn:/turns: URLs), OPENMEET_TURN_USERNAME and
  OPENMEET_TURN_CREDENTIAL: any TURN server with fixed credentials (Metered, coturn, ...).
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Mapping
from urllib.parse import urlparse

LOG = logging.getLogger("openmeet.room.ice")

STUN = [{"urls": ["stun:stun.l.google.com:19302"]}]
CLOUDFLARE_URL = "https://rtc.live.cloudflare.com/v1/turn/keys/{key_id}/credentials/generate-ice-servers"
# Credentials are short-lived on purpose: TURN is billed by relayed bandwidth, so a login copied out
# of a browser should stop working soon. Every browser gets at least TTL - REFRESH_AFTER (4 h).
TTL = 6 * 3600
REFRESH_AFTER = 2 * 3600
RETRY_AFTER = 60  # after a failed fetch, wait this long before asking Cloudflare again


def _post(url: str, token: str, body: dict[str, Any]) -> Any:
    import httpx

    response = httpx.post(url, json=body, headers={"Authorization": f"Bearer {token}"}, timeout=10)
    response.raise_for_status()
    return response.json()


class IceServers:
    """The ICE list each browser gets in the signaling "hello". Without TURN settings: STUN only."""

    def __init__(self, settings: Mapping[str, str], post: Callable[[str, str, dict[str, Any]], Any] = _post,
                 clock: Callable[[], float] = time.time) -> None:
        self._post, self._clock = post, clock
        self._key_id = settings.get("OPENMEET_TURN_CLOUDFLARE_KEY_ID", "").strip()
        self._token = settings.get("OPENMEET_TURN_CLOUDFLARE_TOKEN", "").strip()
        urls = [u.strip() for u in settings.get("OPENMEET_TURN_URLS", "").split(",") if u.strip()]
        self._static: dict[str, Any] | None = None
        if self._key_id and self._token:
            self.provider: str | None = "cloudflare"
        elif urls:
            self.provider = "static"
            self._static = {"urls": urls, "username": settings.get("OPENMEET_TURN_USERNAME", ""),
                            "credential": settings.get("OPENMEET_TURN_CREDENTIAL", "")}
        else:
            self.provider = None
        self._lock = threading.Lock()
        self._cached: list[dict[str, Any]] | None = None
        self._fetched_at = 0.0
        self._failed_at: float | None = None
        self.error = ""

    @property
    def relay_name(self) -> str | None:
        """Who runs the relay, for the startup line and the candidate's join page (None: no relay)."""
        if self.provider == "cloudflare":
            return "Cloudflare"
        if self._static:
            host = urlparse(self._static["urls"][0].replace("turns:", "turns://").replace("turn:", "turn://")).hostname
            return host or "a relay server"
        return None

    def servers(self) -> list[dict[str, Any]]:
        """STUN plus TURN. A Cloudflare failure is logged and answered with STUN only, so the call can
        still connect directly where the networks allow it."""
        if self.provider == "static":
            return STUN + [self._static]  # type: ignore[list-item]
        if self.provider != "cloudflare":
            return list(STUN)
        with self._lock:
            now = self._clock()
            if self._cached is not None and now - self._fetched_at < REFRESH_AFTER:
                return self._cached
            if self._failed_at is not None and now - self._failed_at < RETRY_AFTER:
                return self._cached or list(STUN)
            try:
                body = self._post(CLOUDFLARE_URL.format(key_id=self._key_id), self._token, {"ttl": TTL})
                servers = [s for s in body["iceServers"] if s.get("urls")]
                if not has_turn(servers):
                    raise ValueError("Cloudflare returned no TURN servers")
            except Exception as error:  # network down, wrong key, revoked token...
                self._failed_at = now
                self.error = f"{type(error).__name__}: {error}"[:300]
                LOG.warning("TURN credentials unavailable (%s); the call can only connect directly", self.error)
                return self._cached or list(STUN)
            self._cached, self._fetched_at, self._failed_at, self.error = servers, now, None, ""
            return servers


def has_turn(servers: list[dict[str, Any]]) -> bool:
    return any(str(u).startswith("turn") for s in servers for u in _as_list(s.get("urls")))


def _as_list(urls: Any) -> list[Any]:
    return urls if isinstance(urls, list) else [urls] if urls else []
