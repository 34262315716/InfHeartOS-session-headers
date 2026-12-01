"""Opt-in, bounded CPU timings for local-reference diagnostics.

These measurements describe main-thread work, not GPU frame rate or provider
latency. No paths, attachment text, identities or credentials are collected.
"""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from time import perf_counter
from typing import Iterator


class FocusPerformance:
    def __init__(self, capacity: int = 600) -> None:
        self.enabled = False
        self.capacity = capacity
        self.samples: dict[str, deque[float]] = {}

    def clear(self) -> None:
        self.samples.clear()

    @contextmanager
    def measure(self, phase: str) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        started = perf_counter()
        try:
            yield
        finally:
            self.samples.setdefault(phase, deque(maxlen=self.capacity)).append((perf_counter() - started) * 1000)

    def snapshot(self) -> dict[str, dict[str, float | int]]:
        result = {}
        for phase, samples in self.samples.items():
            values = sorted(samples)
            if values:
                result[phase] = dict(samples=len(values), p50_ms=values[len(values) // 2],
                    p95_ms=values[min(len(values) - 1, int(len(values) * .95))], max_ms=values[-1])
        return result


FOCUS_PERFORMANCE = FocusPerformance()
