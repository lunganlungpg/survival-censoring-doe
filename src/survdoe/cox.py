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


def partial_loglik(X, time, event, gamma, blocks=None, ties: str = "efron") -> float:
    """Log partial likelihood of log hazard ratios gamma, strata for blocks.

    Units that are censored on day t are still at risk for the events of day t. Several events on
    the same day, as with daily scoring, are handled with Efron's formula or, with
    ties="breslow", with the simpler and less accurate one. Without ties both are the same.
    """
    if ties not in ("efron", "breslow"):
        raise ValueError("ties must be efron or breslow")
    X, time, event = np.asarray(X, float), np.asarray(time, float), np.asarray(event, bool)
    blocks = np.zeros(len(X), int) if blocks is None else np.asarray(blocks)
    score = X @ np.asarray(gamma, float)
    total = 0.0
    for b in np.unique(blocks):
        e, t, d = score[blocks == b], time[blocks == b], event[blocks == b]
        order = np.argsort(-t, kind="stable")
        e, t, d = e[order], t[order], d[order]
        top = e.max()
        risk = np.cumsum(np.exp(e - top))
        # the last position of every day holds the sum over all units at risk on that day
        last = np.searchsorted(-t, -t, side="right") - 1
        days, group = np.unique(t[d], return_inverse=True)
        if len(days) == 0:
            continue
        at_risk = risk[last[d]]
        if ties == "efron":
            tied = np.bincount(group, np.exp(e[d] - top))[group]
            count = np.bincount(group)[group]
            first = np.r_[True, group[1:] != group[:-1]]
            start = np.maximum.accumulate(np.where(first, np.arange(len(group)), 0))
            at_risk = at_risk - (np.arange(len(group)) - start) / count * tied
        total += float((e[d] - top - np.log(at_risk)).sum())
    return total
