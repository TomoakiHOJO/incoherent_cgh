"""Online statistics for sampled optical fields and gradients."""


import numpy as np
import torch


class Moments:
    """Accumulate elementwise means and sample variances in float64."""

    def __init__(self):
        self.count = 0
        self.mean = None
        self.m2 = None

    def add(self, value):
        value = value.detach().double()
        self.count += 1
        if self.mean is None:
            self.mean = value.clone()
            self.m2 = torch.zeros_like(value)
            return
        delta = value - self.mean
        self.mean.add_(delta / self.count)
        self.m2.add_(delta * (value - self.mean))

    def variance(self):
        return self.m2 / (self.count - 1)


def plateau(values):
    # Compare adjacent 300-update windows on a fixed held-out full-screen set.
    if len(values)<7:
        return False
    previous=np.mean(values[-6:-3])
    recent=np.mean(values[-3:])
    return bool(abs(recent-previous)/max(previous,1e-12)<.01
                and np.ptp(values[-3:])/max(recent,1e-12)<.02)
