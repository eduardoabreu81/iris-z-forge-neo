# Iris-Z support for Forge Neo
# The FLUX.2 schedule, which Iris-Z samples on: timesteps shifted by the number of image tokens and of steps (Black
# Forest Labs' flux2 repository, src/flux2/sampling.py). Forge Neo has it as its "Flux2" schedule type; this copy is for
# reForge, which has not. Torch only.

import math

import torch

NAME = "flux2"
LABEL = "Flux2"
PIXELS_PER_TOKEN = 16


def shift_mu(tokens: int, steps: int) -> float:
    at_200 = 0.00016927 * tokens + 0.45666666
    if tokens > 4300:
        return at_200
    at_10 = 8.73809524e-05 * tokens + 1.89833333
    slope = (at_200 - at_10) / 190.0
    return slope * steps + at_200 - 200.0 * slope


def sigmas(steps: int, width: int, height: int) -> torch.Tensor:
    mu = shift_mu(round(width * height / PIXELS_PER_TOKEN**2), steps)
    t = torch.linspace(1, 0, steps + 1)
    return math.exp(mu) / (math.exp(mu) + (1 / t - 1))
