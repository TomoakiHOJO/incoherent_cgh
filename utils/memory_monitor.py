"""Small process-memory monitors shared by out-of-core experiments."""

from __future__ import annotations

import os
import psutil
import threading


class RssSampler:
    """Sample current-process RSS on a background thread."""

    def __init__(self, interval_seconds: float = 0.001):
        if interval_seconds <= 0:
            raise ValueError("RSS sampling interval must be positive")
        self.interval_seconds = interval_seconds
        self.process = psutil.Process(os.getpid())
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.baseline_rss_bytes = 0
        self.peak_rss_bytes = 0
        self.sample_count = 0
        self.error: BaseException | None = None

    def _sample(self) -> None:
        self.peak_rss_bytes = max(
            self.peak_rss_bytes, int(self.process.memory_info().rss)
        )
        self.sample_count += 1

    def _run(self) -> None:
        try:
            while not self.stop_event.wait(self.interval_seconds):
                self._sample()
        except BaseException as error:
            self.error = error

    def start(self) -> None:
        """Establish the baseline and start sampling."""
        if self.thread is not None:
            raise RuntimeError("RSS sampler is already running")
        self.baseline_rss_bytes = int(self.process.memory_info().rss)
        self.peak_rss_bytes = self.baseline_rss_bytes
        self.sample_count = 1
        self.stop_event.clear()
        self.thread = threading.Thread(
            target=self._run,
            name="rss-sampler",
            daemon=True,
        )
        self.thread.start()

    def stop(self) -> None:
        """Take a final sample and stop the sampling thread."""
        if self.thread is None:
            return
        try:
            self._sample()
        except BaseException as error:
            if self.error is None:
                self.error = error
        self.stop_event.set()
        self.thread.join()
        self.thread = None
        if self.error is not None:
            raise RuntimeError("RSS sampling thread failed") from self.error

    def current_rss_bytes(self) -> int:
        """Read current RSS without changing the sampled peak."""
        return int(self.process.memory_info().rss)


def iteration_metrics(
    step: int,
    loss: float,
    amplitude: float,
    forward: dict[str, float],
    backward: dict[str, float],
    update_seconds: float,
    total_seconds: float,
    sampler: RssSampler,
) -> dict[str, int | float]:
    """Assemble one row in the established optimization CSV schema."""
    return {
        "iteration": step-1,
        "loss": loss,
        "amplitude": amplitude,
        "forward_seconds": forward["total_seconds"],
        "backward_seconds": backward["total_seconds"],
        "adam_update_seconds": update_seconds,
        "iteration_total_seconds": total_seconds,
        "baseline_rss_bytes": sampler.baseline_rss_bytes,
        "peak_rss_bytes": sampler.peak_rss_bytes,
        "peak_additional_rss_bytes": max(
            sampler.peak_rss_bytes-sampler.baseline_rss_bytes, 0
        ),
        "forward_input_read_seconds": forward["input_read_seconds"],
        "forward_fft_seconds": forward["fft_seconds"],
        "forward_output_write_seconds": forward["output_write_seconds"],
        "backward_gradient_read_seconds": backward["gradient_read_seconds"],
        "backward_adjoint_seconds": backward["adjoint_seconds"],
        "backward_gradient_write_seconds": backward["gradient_write_seconds"],
    }
