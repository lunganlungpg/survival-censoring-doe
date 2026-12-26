"""Information of whole designs and the search for the best one."""

from dataclasses import dataclass

import numpy as np

from .model import Model


def _unit(F, beta, model: Model):
    """Information of each candidate about (beta, log sigma[, immune]) and its link to a shift.

    F: (c, p); beta: (p) or (draws, p). Returns H (draws, c, P, P), h (draws, c, P), w (draws, c),
    where the shift is a block effect added to eta.
    """
    F, B = np.asarray(F, float), np.atleast_2d(np.asarray(beta, float))
    W = model.weight(B @ F.T)  # (draws, c, q, q)
    c, p = F.shape
    A = np.zeros((c, W.shape[-1], p + W.shape[-1] - 1))
    A[:, 0, :p] = F
    for j in range(1, W.shape[-1]):
        A[:, j, p + j - 1] = 1
    H = np.einsum("cqi,rcqs,csj->rcij", A, W, A)
    return H, np.einsum("cqi,rcq->rci", A, W[..., 0]), W[..., 0, 0]


def _loss(M, p, L, criterion):
    """Criterion for the first p parameters, the others unknown. M: (draws, ..., P, P)."""
    M = M + 1e-10 * np.eye(M.shape[-1])
    if criterion == "D":
        whole = np.linalg.slogdet(M)[1]
        rest = np.linalg.slogdet(M[..., p:, p:])[1]
        return np.mean(-(whole - rest) / p, axis=0)
    V = np.linalg.inv(M)[..., :p, :p]
    each = np.einsum("li,...ij,lj->...", L, V, L) / len(L)
    return np.mean(np.log(np.maximum(each, 1e-300)), axis=0)


def _reduce(S, s, w, tau):
    """Remove the block effect with variance tau^2 from summed information."""
    if tau == 0:
        return S
    return (
        S
        - s[..., :, None]
        * s[..., None, :]
        / (w + (0 if np.isinf(tau) else tau**-2))[..., None, None]
    )


def information(F, beta, model: Model, blocks=None, tau: float = 0.0, nuisance=False) -> np.ndarray:
    """Information about beta of a design with rows F, sigma (and the immune share) unknown.

    blocks: a label for each unit. tau: standard deviation of the block effects on log time
    (frailty); np.inf for fixed blocks. With blocks this is an approximation: every unit is
    replaced by a normal observation with the same information, given a block effect of zero.
    """
    H, h, w = _unit(F, beta, model)
    blocks = np.zeros(len(F), int) if blocks is None else np.unique(blocks, return_inverse=True)[1]
    M = sum(
        _reduce(H[:, blocks == b].sum(1), h[:, blocks == b].sum(1), w[:, blocks == b].sum(1), tau)
        for b in range(blocks.max() + 1)
    ).mean(0)
    p = np.shape(F)[1]
    if nuisance:
        return M
    return M[:p, :p] - M[:p, p:] @ np.linalg.solve(M[p:, p:], M[p:, :p])


@dataclass
class Design:
    rows: np.ndarray  # indices of the candidates, one for each unit
    blocks: np.ndarray
    loss: float  # D: -log det / p; A: log of the mean variance; averaged over the prior

    def counts(self, c: int) -> np.ndarray:
        return np.bincount(self.rows, minlength=c)


def optimise(
    F, units, beta, model: Model, criterion="D", contrasts=None, tau=0.0, starts=10, rng=None
) -> Design:
    """Exact optimal design by exchanging candidates and swapping units between blocks.

    F: candidates (c, p). units: number of units, or a list of block sizes. beta: guess (p) or
    draws from a prior (draws, p); then the criterion is averaged. criterion: "D" for all of beta,
    "A" for the mean variance of the rows of `contrasts` @ beta (default: each element).
    """
    rng = rng or np.random.default_rng(0)
    F = np.asarray(F, float)
    sizes = [units] if np.isscalar(units) else list(units)
    if criterion not in ("A", "D"):
        raise ValueError("criterion must be A or D")
    n, (c, p) = sum(sizes), F.shape
    block = np.repeat(np.arange(len(sizes)), sizes)
    L = np.eye(p) if contrasts is None else np.atleast_2d(np.asarray(contrasts, float))
    H, h, w = _unit(F, beta, model)
    loss = lambda M: _loss(M, p, L, criterion)  # noqa: E731
    best = None
    for _ in range(starts):
        x = np.concatenate([rng.permutation(np.arange(c * (k // c + 1)) % c)[:k] for k in sizes])
        S = np.stack([H[:, x[block == b]].sum(1) for b in range(len(sizes))], 1)
        s = np.stack([h[:, x[block == b]].sum(1) for b in range(len(sizes))], 1)
        v = np.stack([w[:, x[block == b]].sum(1) for b in range(len(sizes))], 1)
        R = _reduce(S, s, v, tau)
        value, moved = float(loss(R.sum(1))), True
        while moved:
            moved = False
            for i in rng.permutation(n):
                b, a = block[i], x[i]
                S1, s1, v1 = (
                    S[:, [b]] - H[:, [a]] + H,
                    s[:, [b]] - h[:, [a]] + h,
                    v[:, [b]] - w[:, [a]] + w,
                )
                R1 = _reduce(S1, s1, v1, tau)
                new = loss((R.sum(1) - R[:, b])[:, None] + R1)
                j = int(np.argmin(new))
                if new[j] < value - 1e-9:
                    x[i], value, moved = j, float(new[j]), True
                    S[:, b], s[:, b], v[:, b], R[:, b] = S1[:, j], s1[:, j], v1[:, j], R1[:, j]
            if tau == 0 or len(sizes) == 1:
                continue
            for i in range(n):
                for k in range(i + 1, n):
                    a, e, b, d = x[i], x[k], block[i], block[k]
                    if b == d or a == e:
                        continue
                    up = lambda q: q[:, e] - q[:, a]  # noqa: B023, E731
                    Sb, sb, vb = S[:, b] + up(H), s[:, b] + up(h), v[:, b] + up(w)
                    Sd, sd, vd = S[:, d] - up(H), s[:, d] - up(h), v[:, d] - up(w)
                    Rb, Rd = _reduce(Sb, sb, vb, tau), _reduce(Sd, sd, vd, tau)
                    new = float(loss(R.sum(1) - R[:, b] - R[:, d] + Rb + Rd))
                    if new < value - 1e-9:
                        x[i], x[k], value, moved = e, a, new, True
                        S[:, b], s[:, b], v[:, b], R[:, b] = Sb, sb, vb, Rb
                        S[:, d], s[:, d], v[:, d], R[:, d] = Sd, sd, vd, Rd
        if best is None or value < best.loss - 1e-12:
            best = Design(x.copy(), block, value)
    return best


def evaluate(F, rows, beta, model, criterion="D", contrasts=None, tau=0.0, blocks=None) -> float:
    """The loss that `optimise` minimises, for any design."""
    F, rows = np.asarray(F, float), np.asarray(rows)
    H, h, w = _unit(F, beta, model)
    b = np.zeros(len(rows), int) if blocks is None else np.asarray(blocks)
    M = sum(
        _reduce(
            H[:, rows[b == k]].sum(1), h[:, rows[b == k]].sum(1), w[:, rows[b == k]].sum(1), tau
        )
        for k in np.unique(b)
    )
    L = np.eye(F.shape[1]) if contrasts is None else np.atleast_2d(np.asarray(contrasts, float))
    return float(_loss(M, F.shape[1], L, criterion))


def efficiency(loss: float, best: float) -> float:
    """Share of the units that the best design would need for the same precision."""
    return float(np.exp(best - loss))


def best_inspections(
    k,
    F,
    rows,
    beta,
    model: Model,
    criterion="D",
    contrasts=None,
    days=None,
    tau=0.0,
    blocks=None,
    rng=None,
):
    """The k best days of inspection for a given design, from a list of possible days.

    The last inspection is free too: a trial can be too long. Returns (days, loss).
    """
    days = np.asarray(days if days is not None else np.arange(1, model.end + 1), float)
    if k > len(days):
        raise ValueError("more inspections than possible days")
    rng = rng or np.random.default_rng(0)
    seen = {}

    def loss(t):
        t = tuple(sorted(t))
        if t not in seen:
            seen[t] = evaluate(
                F,
                rows,
                beta,
                model.but(inspect=tuple(days[list(t)])),
                criterion,
                contrasts,
                tau,
                blocks,
            )
        return seen[t]

    best = None
    for start in range(4):
        even = np.unique(np.linspace(0, len(days) - 1, k + 1).round().astype(int)[1:])
        t = (
            set(map(int, even))
            if start == 0 and len(even) == k
            else set(map(int, rng.choice(len(days), k, replace=False)))
        )
        value, moved = loss(t), True
        while moved:
            moved = False
            for i in sorted(t):
                options = [(loss(t - {i} | {j}), j) for j in range(len(days)) if j not in t]
                new, j = min(options, default=(np.inf, 0))
                if new < value - 1e-10:
                    t, value, moved = t - {i} | {j}, new, True
                    break
        if best is None or value < best[1]:
            best = (tuple(float(d) for d in days[sorted(t)]), value)
    return best
