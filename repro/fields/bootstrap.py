"""Reusable bootstrap over complete MDPs, conditional on ensemble size counts."""

from collections import defaultdict
from collections.abc import Mapping

import numpy as np


BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 2026112804


class StratifiedMDPBootstrap:
    """Use one fixed set of bootstrap draws for all MDP-aligned statistics."""

    def __init__(
        self,
        seed_sizes: Mapping[int, tuple[int, int]],
        *,
        draws: int = BOOTSTRAP_DRAWS,
        seed: int = BOOTSTRAP_SEED,
    ):
        if not seed_sizes or draws < 1:
            raise ValueError("Pass at least one MDP and one bootstrap draw.")

        self.seeds = tuple(sorted(seed_sizes))
        self.draws = draws
        self.seed = seed
        strata = defaultdict(list)
        for i, mdp_seed in enumerate(self.seeds):
            strata[tuple(seed_sizes[mdp_seed])].append(i)
        self.strata = dict(sorted(strata.items()))
        rng = np.random.default_rng(seed)
        self.indices = np.concatenate(
            [
                rng.choice(indices, size=(draws, len(indices)), replace=True)
                for indices in self.strata.values()
            ],
            axis=1,
        )

    def interval(self, values: np.ndarray) -> tuple[float, float, float]:
        """Return the cluster mean and the percentile 95% interval.

        Pass one equally weighted value per MDP in the order of
        ``self.seeds``. For a paired contrast, difference these MDP-level
        quantities before calling this method.
        """
        values = np.asarray(values, dtype=float)
        if values.shape != (len(self.seeds),) or not np.isfinite(values).all():
            raise ValueError("Pass one finite value per MDP in sorted seed order.")

        lower, upper = np.quantile(values[self.indices].mean(axis=1), [0.025, 0.975])
        return float(values.mean()), float(lower), float(upper)

    def specification(self) -> dict:
        """Record the assignments needed to recreate the cluster draws."""
        return {
            "resamples": self.draws,
            "seed": self.seed,
            "resampling_unit": "complete MDP",
            "interval": "pointwise 95% percentile",
            "stratification": "state and action count",
            "strata": [
                {
                    "states": states,
                    "actions": actions,
                    "seeds": [self.seeds[i] for i in indices],
                }
                for (states, actions), indices in self.strata.items()
            ],
        }
