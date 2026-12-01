"""One (server − local) clock estimate shared by every signed request.

The adapter rejects signatures whose timestamp is more than 300 s off its
clock. :class:`~.client.TripoDccClient` measures the offset from a ``Date``
header when a signature is refused, and every :class:`~.request_auth.DccRequestAuth`
adds the same estimate before signing, so a skewed machine recovers once for
all services instead of failing every signed call.
"""

from __future__ import annotations

from threading import Lock


class ClockOffset:
    """Thread-safe seconds to add to the local clock before signing."""

    def __init__(self, seconds: float = 0.0) -> None:
        self._seconds = float(seconds)
        self._lock = Lock()

    def get(self) -> float:
        with self._lock:
            return self._seconds

    def set(self, seconds: float) -> None:
        with self._lock:
            self._seconds = float(seconds)


# The process-wide estimate: measured by the adapter client, read by every signer.
SHARED_CLOCK_OFFSET = ClockOffset()

__all__ = ["ClockOffset", "SHARED_CLOCK_OFFSET"]
