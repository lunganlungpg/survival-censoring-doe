"""Cox regression: the baseline hazard is left open."""

import numpy as np

from .model import Model


def cox_information(F, beta, model: Model, blocks=None, points: int = 400) -> np.ndarray:
    """Information of the partial likelihood about beta (without an intercept) in large samples.

    F: rows of the design without a constant column. The times follow the Weibull model with
    log-time effects beta, so the log hazard ratios are -beta / sigma, and the result is given
    on the scale of beta with sigma known. blocks: strata with a baseline hazard of their own.
    The cumulative baseline hazard serves as time, so only the end of the trial matters.
    """
    if model.kind != "weibull" or model.inspect is not None or model.immune:
        raise ValueError("needs the Weibull model with exact event times")
    F, g = np.asarray(F, float), -np.asarray(beta, float) / model.sigma
    blocks = np.zeros(len(F), int) if blocks is None else np.asarray(blocks)
    risk = np.exp(F @ g)
    top = min(model.end ** (1 / model.sigma) if np.isfinite(model.end) else np.inf, 40 / risk.min())
    x, w = np.polynomial.legendre.leggauss(points)
    # integrate over s in (0, 1) with u = top * s^3: many points at early times
    s = (x + 1) / 2
    u, du = top * s**3, w / 2 * top * 3 * s**2
    out = np.zeros((F.shape[1],) * 2)
    for b in np.unique(blocks):
        X, r = F[blocks == b], risk[blocks == b]
        a = r[:, None] * np.exp(-r[:, None] * u)  # hazard times share still at risk
        S0 = np.maximum(a.sum(0), 1e-300)
        S1 = X.T @ a
        S2 = np.einsum("ni,nj,nu->iju", X, X, a)
        out += ((S2 - S1[:, None] * S1[None] / S0) * du).sum(-1)
    return out / model.sigma**2


def partial_loglik(X, time, event, gamma, blocks=None) -> float:
    """Log partial likelihood of log hazard ratios gamma, strata for blocks, no ties."""
    blocks = np.zeros(len(X), int) if blocks is None else np.asarray(blocks)
    total = 0.0
    for b in np.unique(blocks):
        i = np.where(blocks == b)[0]
        i = i[np.argsort(-time[i], kind="stable")]
        e = X[i] @ gamma
        total += float((event[i] * (e - np.logaddexp.accumulate(e))).sum())
    return total
