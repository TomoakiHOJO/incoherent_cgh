"""Behavior-preserving helpers shared by forward benchmark implementations."""

from __future__ import annotations

import resource
import sys

import torch


def format_bytes(byte_count: int) -> str:
    """Format byte counts with the legacy three-decimal IEC representation."""
    value = float(byte_count)
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    for unit in units:
        if value < 1024 or unit == units[-1]:
            return f"{value:.3f} {unit}"
        value /= 1024
    raise AssertionError("unreachable")


def process_peak_rss_bytes() -> int:
    """Return process-lifetime peak RSS using the platform's native units."""
    maximum_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(maximum_rss)
    return int(maximum_rss * 1024)


def is_memory_error(error: BaseException) -> bool:
    """Recognize the same Python, PyTorch, and message-based OOM cases."""
    if isinstance(error, MemoryError):
        return True
    torch_oom = getattr(torch, "OutOfMemoryError", None)
    if torch_oom is not None and isinstance(error, torch_oom):
        return True
    message = str(error).lower()
    return any(
        phrase in message
        for phrase in (
            "out of memory",
            "cannot allocate memory",
            "can't allocate memory",
            "not enough memory",
        )
    )
