"""Maximum likelihood for the data that such trials give, mainly to check the designs."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logit, logsumexp

from .model import Model


def frailty_loglik(F, lower, upper, beta, model: Model, blocks=None, tau=0.0, nodes=25) -> float:
    """Log-likelihood; normal block effects on log time are integrated out (Gauss-Hermite)."""
    eta = np.asarray(F, float) @ np.asarray(beta, float)
    if blocks is None or tau == 0:
        return float(model.loglik(lower, upper, eta).sum())
    x, w = np.polynomial.hermite_e.hermegauss(nodes)
    each = np.stack([model.loglik(lower, upper, eta + tau * z) for z in x])
    ids = np.unique(blocks, return_inverse=True)[1]
    sums = np.zeros((nodes, ids.max() + 1))
    np.add.at(sums, (slice(None), ids), each)
    return float(logsumexp(sums + np.log(w / w.sum())[:, None], 0).sum())


def fit(F, lower, upper, model: Model, blocks=None, start=None):
    """Estimates of beta, sigma, the immune share (if model.immune > 0) and tau (if blocks).

    Returns (beta, model with the estimated values, tau).
    """
    F = np.asarray(F, float)
    p = F.shape[1]
    cure = model.immune > 0
    if start is None:
        mid = np.log(np.where(np.isinf(upper), np.maximum(lower, 1e-3), (lower + upper) / 2))
        start = np.linalg.lstsq(F, mid, rcond=None)[0]
    t0 = np.r_[
        start, np.log(model.sigma), [logit(model.immune)] * cure, [-1.0] * (blocks is not None)
    ]

    def unpack(t):
        share = 1 / (1 + np.exp(-t[p + 1])) if cure else 0.0
        m = model.but(
            sigma=float(np.exp(np.clip(t[p], -5, 3))), immune=float(np.clip(share, 0, 0.999))
        )
        return t[:p], m, float(np.exp(np.clip(t[-1], -6, 2))) if blocks is not None else 0.0

    def loss(t):
        b, m, tau = unpack(t)
        return -frailty_loglik(F, lower, upper, b, m, blocks, tau)

    r = minimize(loss, t0, method="BFGS", options={"gtol": 1e-4})
    return unpack(r.x)
