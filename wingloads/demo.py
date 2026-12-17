"""Procedural signals for exercising the API without flight data.

All coefficients and waveforms are illustrative. No inputs, trained parameters,
channel statistics or time histories are read from the measurement campaign.
"""

import numpy as np
import pandas as pd

from .data import assemble
from .features import CHANNELS


def example_record(seed: int, n: int = 480) -> pd.DataFrame:
    """Generate an independent, dimensionless toy record with a known response."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n)
    phase = rng.uniform(-np.pi, np.pi)
    # Smooth nuisance channels expose accidental overfitting in small examples.
    data = {
        key: np.interp(t, np.linspace(0, 1, 16), rng.normal(0, .1, 16))
        for key in CHANNELS
    }
    normal = 1 + .06 * np.sin(20 * t + phase) + rng.normal(0, .018, n)
    if seed % 3:
        for center, height in ((.33, -.65), (.72, .82)):
            offset = center + rng.uniform(-.06, .06)
            normal += height * np.exp(-.5 * ((t - offset) / .025) ** 2)
    weight = rng.uniform(.86, 1.1) - .07 * t
    q = .65 + .22 * np.sin(7 * t + phase)
    alpha = .3 / q + .4 * (normal - 1) + rng.normal(0, .02, n)
    aileron = .18 * np.sin(14 * t - phase)
    data.update(normal_load=normal, weight=weight, dynamic_pressure=q, alpha=alpha,
                aileron_l=aileron, aileron_r=-aileron, mach=np.sqrt(q),
                elevator_r=.3 * (normal - 1), fuel=1 - .25 * t)
    # An artificial lag and nonlinear response provide a test for history features.
    delayed = np.r_[normal[:1].repeat(4), normal[:-4]]
    data["moment"] = (
        .56 * weight * normal + .18 * q * alpha + .14 * q * aileron
        + .2 * (normal - delayed) - .13 * np.maximum(normal - 1.2, 0) ** 2
        + rng.normal(0, .012, n)
    )
    return pd.DataFrame(data)


def demo_batches():
    train = assemble((f"toy-{i}", example_record(i)) for i in range(8))
    test = assemble((f"toy-{i}", example_record(i)) for i in range(8, 11))
    return train, test
