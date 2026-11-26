"""Adam update primitives shared by CGH memory comparisons."""

import math


def update_adam_moments(moment, variance, gradient):
    """Adam's default beta values, applied to a completed tile gradient."""
    moment.lerp_(gradient, .1)
    variance.mul_(.999).addcmul_(gradient, gradient, value=.001)


def apply_adam_tile(parameter, moment, variance, iteration, rate):
    """Apply the bias-corrected update without a full-screen denominator."""
    bias1 = 1 - .9**iteration
    bias2 = math.sqrt(1 - .999**iteration)
    denominator = variance.sqrt().div_(bias2).add_(1e-8)
    parameter.addcdiv_(moment, denominator, value=-rate / bias1)
