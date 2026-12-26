"""Times until an event, seen exactly, up to the end of the trial, or only at inspections.

log T = eta + sigma * W. One formula covers all kinds of observation: the outcome is one of
several intervals of time (or "no event until the end"), and with probabilities q_j the
information about the parameters is the sum of grad(q_j) grad(q_j)' / q_j. Exact times are
treated as very short intervals.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.special import expit, ndtr, ndtri

FINE = 300  # intervals that stand for an exact observation


def _weibull(z):
    e = np.exp(np.minimum(z, 40))
    return -np.expm1(-e), e * np.exp(-e)


def _lognormal(z):
    return ndtr(z), np.exp(-z * z / 2) / np.sqrt(2 * np.pi)


def _loglogistic(z):
    p = expit(z)
    return p, p * (1 - p)


CDF = {"weibull": _weibull, "lognormal": _lognormal, "loglogistic": _loglogistic}
QUANTILE = {
    "weibull": lambda u: np.log(-np.log1p(-u)),
    "lognormal": ndtri,
    "loglogistic": lambda u: np.log(u) - np.log1p(-u),
}


@dataclass(frozen=True)
class Model:
    """kind: weibull (then hazards are proportional), lognormal or loglogistic.

    sigma: spread of log time; 1/sigma is the Weibull shape. end: last day of the trial.
    inspect: days of inspection; None means that events are seen when they happen.
    immune: share of units that never have the event (hard seeds, resistant plants).
    """

    kind: str = "weibull"
    sigma: float = 0.5
    end: float = np.inf
    inspect: tuple[float, ...] | None = None
    immune: float = 0.0

    def __post_init__(self):
        if self.kind not in CDF:
            raise ValueError(f"kind must be one of {', '.join(CDF)}")
        if not self.sigma > 0 or not 0 <= self.immune < 1 or not self.end > 0:
            raise ValueError("sigma and end must be positive, immune in [0, 1)")
        if self.inspect is not None:
            t = tuple(sorted(float(x) for x in self.inspect if x <= self.end))
            if not t or t[0] <= 0:
                raise ValueError("inspections must be at positive times before the end")
            object.__setattr__(self, "inspect", t)

    @property
    def size(self) -> int:
        """Parameters of one unit: eta, log sigma and, if some are immune, logit immune."""
        return 3 if self.immune > 0 else 2

    def cdf(self, t, eta):
        """Share of units with an event until day t."""
        with np.errstate(divide="ignore"):
            z = (np.log(np.asarray(t, float)) - eta) / self.sigma
        return (1 - self.immune) * CDF[self.kind](z)[0]

    def events(self, eta) -> np.ndarray:
        """Expected share of units with an observed event."""
        last = self.end if self.inspect is None else self.inspect[-1]
        return self.cdf(last, np.asarray(eta, float))

    def _limits(self, eta):
        """Limits of the intervals on the scale of z: (..., m), without -inf and +inf."""
        eta = np.asarray(eta, float)[..., None]
        if self.inspect is not None:
            return (np.log(np.array(self.inspect)) - eta) / self.sigma
        top = (
            CDF[self.kind]((np.log(self.end) - eta) / self.sigma)[0]
            if np.isfinite(self.end)
            else 1.0
        )
        # equal steps of the angle: short intervals in both tails
        u = (
            1
            - np.cos(np.pi * np.arange(1, FINE + 1) / (FINE + (0 if np.isfinite(self.end) else 1)))
        ) / 2
        z = QUANTILE[self.kind](np.clip(u * top, 1e-300, 1 - 1e-16)) + 0 * eta
        if np.isfinite(self.end):
            z[..., -1] = ((np.log(self.end) - eta) / self.sigma)[..., 0]
        return z

    def weight(self, eta) -> np.ndarray:
        """Information of one unit about (eta, log sigma[, logit immune]): (..., q, q)."""
        z = self._limits(eta)
        P, d = CDF[self.kind](z)
        c, s = self.immune, self.sigma
        # share of units with an event before each limit and its derivatives
        Q = (1 - c) * P
        G = [-(1 - c) * d / s, -(1 - c) * d * z, -c * (1 - c) * P]
        G = np.stack(G[: self.size], -1)
        zero, one = np.zeros_like(Q[..., :1]), np.ones_like(Q[..., :1])
        q = np.diff(np.concatenate([zero, Q, one], -1), axis=-1)
        edge = np.zeros_like(G[..., :1, :])
        g = np.diff(np.concatenate([edge, G, edge], -2), axis=-2)
        w = np.where(q > 1e-14, 1 / np.maximum(q, 1e-14), 0)
        return np.einsum("...ja,...jb,...j->...ab", g, g, w)

    def draw(self, eta, rng) -> tuple[np.ndarray, np.ndarray]:
        """Simulated observations as intervals (lower, upper]; exact times have lower = upper."""
        eta = np.asarray(eta, float)
        t = np.exp(eta + self.sigma * QUANTILE[self.kind](rng.random(eta.shape)))
        t = np.where(rng.random(eta.shape) < self.immune, np.inf, t)
        if self.inspect is None:
            seen = t <= self.end
            return np.where(seen, t, self.end), np.where(seen, t, np.inf)
        days = np.array([0.0, *self.inspect, np.inf])
        i = np.searchsorted(days, t, side="left")
        i = np.where(np.isinf(t), len(days) - 1, i)
        return days[i - 1], days[i]

    def loglik(self, lower, upper, eta) -> np.ndarray:
        """Log-likelihood of each unit."""
        exact = lower == upper
        with np.errstate(divide="ignore", invalid="ignore"):
            a = np.where(lower > 0, self.cdf(np.maximum(lower, 1e-300), eta), 0.0)
            b = np.where(np.isinf(upper), 1.0, self.cdf(np.where(np.isinf(upper), 1, upper), eta))
            z = (np.log(np.where(exact, lower, 1)) - eta) / self.sigma
            f = (1 - self.immune) * CDF[self.kind](z)[1] / (self.sigma * np.where(exact, lower, 1))
            return np.log(np.maximum(np.where(exact, f, b - a), 1e-300))

    def but(self, **changes) -> "Model":
        return replace(self, **changes)
