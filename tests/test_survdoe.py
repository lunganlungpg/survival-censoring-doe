import itertools

import numpy as np
import pytest
from scipy.optimize import approx_fprime

import survdoe as S


def test_information_for_exact_times():
    """Known values: Weibull, normal and logistic location-scale families."""
    g = 1 - np.euler_gamma
    W = S.Model("weibull", 0.5).weight(np.array([0.3]))[0]
    assert np.allclose(W, [[4, 2 * g], [2 * g, np.pi**2 / 6 + g**2]], atol=2e-3)
    assert np.allclose(
        S.Model("lognormal", 1.0).weight(np.array([0.0]))[0], [[1, 0], [0, 2]], atol=2e-3
    )
    W = S.Model("loglogistic", 1.0).weight(np.array([0.0]))[0]
    assert np.allclose(W, [[1 / 3, 0], [0, (3 + np.pi**2) / 9]], atol=2e-3)


def test_weibull_information_is_the_share_of_events():
    for end in (0.5, 1.0, 3.0):
        m = S.Model("weibull", 0.7, end=end)
        e = np.array([-0.5, 0.0, 1.0])
        assert np.allclose(m.weight(e)[:, 0, 0], m.events(e) / 0.49, rtol=1e-3)


MODELS = [
    S.Model("weibull", 0.5, end=2.0),
    S.Model("lognormal", 0.6, inspect=(0.5, 1, 2, 4)),
    S.Model("loglogistic", 0.4, inspect=(1.0,)),
    S.Model("weibull", 0.4, end=3.0, immune=0.2),
    S.Model("lognormal", 0.5, inspect=(1, 2, 3), immune=0.3),
]


@pytest.mark.parametrize("m", MODELS, ids=str)
def test_information_is_the_variance_of_the_score(m):
    """Simulated units, numerical derivatives of the log-likelihood."""
    rng, n = np.random.default_rng(0), 60_000
    lo, up = m.draw(np.full(n, 0.3), rng)
    base = np.array(
        [0.3, np.log(m.sigma)] + ([np.log(m.immune / (1 - m.immune))] if m.immune else [])
    )

    def loglik(t):
        k = m.but(
            sigma=float(np.exp(t[1])), immune=float(1 / (1 + np.exp(-t[2]))) if m.immune else 0.0
        )
        return k.loglik(lo, up, np.full(n, t[0]))

    h = 1e-4
    score = np.stack(
        [(loglik(base + h * e) - loglik(base - h * e)) / (2 * h) for e in np.eye(len(base))]
    )
    assert np.allclose(score.mean(1), 0, atol=0.05)
    W = m.weight(np.array([0.3]))[0]
    assert np.allclose(score @ score.T / n, W, atol=0.03 * np.abs(W).max())


def test_more_inspections_and_longer_trials_never_lose_information():
    e = np.array([0.0, 1.0])
    few = S.Model(inspect=(1, 3)).weight(e)
    more = S.Model(inspect=(1, 2, 3)).weight(e)
    all_ = S.Model(end=3).weight(e)
    long = S.Model(end=5).weight(e)
    for a, b in ((few, more), (more, all_), (all_, long)):
        assert np.linalg.eigvalsh(b - a).min() > -1e-3


def test_cox_information_without_effects():
    """gamma = 0, complete follow-up: n p (1 - p); with censoring times the share of events."""
    x = np.repeat([0.0, 1.0], [30, 10])[:, None]
    m = S.Model("weibull", 1.0)
    assert S.cox_information(x, [0.0], m)[0, 0] == pytest.approx(40 * 0.75 * 0.25, rel=1e-4)
    m = m.but(end=0.5)
    assert S.cox_information(x, [0.0], m)[0, 0] == pytest.approx(7.5 * (1 - np.exp(-0.5)), rel=1e-4)


def test_cox_information_against_simulation_and_the_weibull_model():
    rng = np.random.default_rng(1)
    x = np.tile([0.0, 1.0, 2.0], 60)[:, None]
    m, beta = S.Model("weibull", 0.5, end=1.5), np.array([0.3])
    info = S.cox_information(x, beta, m)[0, 0]
    curve = []
    for _ in range(600):
        lo, up = m.draw(x @ beta, rng)
        f = lambda g: S.partial_loglik(x, lo, lo == up, np.array([g]))  # noqa: B023, E731
        g, h = -beta[0] / 0.5, 1e-3
        curve.append(-(f(g + h) - 2 * f(g) + f(g - h)) / h**2)
    assert np.mean(curve) / 0.25 == pytest.approx(info, rel=0.03)
    # the full model knows more than the partial likelihood
    F = np.column_stack([np.ones(180), x])
    H = S.information(F, np.r_[0.0, beta], m, nuisance=True)
    known_sigma = H[1, 1] - H[0, 1] ** 2 / H[0, 0]
    assert info < known_sigma * 1.001


def test_block_information_limits():
    m = S.Model("lognormal", 1.0)  # exact normal data: the approximation is exact
    F = np.eye(3)[[0, 1, 1, 2, 2, 0]]
    b = np.array([0, 0, 1, 1, 2, 2])
    for tau in (0.0, 0.5, 2.0):
        V = np.eye(6) + tau**2 * (b[:, None] == b[None])
        assert np.allclose(
            S.information(F, np.zeros(3), m, b, tau), F.T @ np.linalg.inv(V) @ F, atol=2e-3
        )
    fixed = S.information(F, np.zeros(3), m, b, np.inf)
    assert np.allclose(fixed.sum(0), 0, atol=1e-6)


def test_information_with_frailty_against_the_exact_likelihood():
    """Variance of the exact marginal score in 4000 simulated trials."""
    rng = np.random.default_rng(2)
    m, tau, beta = S.Model("weibull", 0.5, end=1.5), 0.4, np.array([0.0, 0.4])
    F = np.array([[1, 0], [1, 1], [1, 0], [1, 1]], float)
    R = 4000
    b = np.repeat(np.arange(R), 4)
    G = np.tile(F, (R, 1))
    lo, up = m.draw(G @ beta + tau * rng.normal(size=R)[b], rng)
    x, w = np.polynomial.hermite_e.hermegauss(25)

    def each(t):
        L = np.stack(
            [
                m.but(sigma=float(np.exp(t[2])))
                .loglik(lo, up, G @ t[:2] + tau * z)
                .reshape(R, 4)
                .sum(1)
                for z in x
            ]
        )
        top = L.max(0)
        return top + np.log((np.exp(L - top) * (w / w.sum())[:, None]).sum(0))

    t0, h = np.r_[beta, np.log(0.5)], 1e-4
    score = np.stack([(each(t0 + h * e) - each(t0 - h * e)) / (2 * h) for e in np.eye(3)])
    exact = score @ score.T / R
    exact = exact[:2, :2] - np.outer(exact[:2, 2], exact[:2, 2]) / exact[2, 2]
    ours = S.information(F, beta, m, np.zeros(4), tau)
    assert np.allclose(np.linalg.inv(ours)[1, 1], np.linalg.inv(exact)[1, 1], rtol=0.12)


def test_optimal_design_against_all_designs():
    x = np.linspace(-1, 1, 5)
    F = np.column_stack([np.ones(5), x])
    beta, m = np.array([0.5, 0.8]), S.Model("weibull", 0.5, end=2.0)
    for crit in ("D", "A"):
        best = min(
            S.evaluate(F, r, beta, m, crit)
            for r in itertools.combinations_with_replacement(range(5), 6)
        )
        d = S.optimise(F, 6, beta, m, crit)
        assert d.loss == pytest.approx(best, abs=1e-6)
        assert d.loss == pytest.approx(S.evaluate(F, d.rows, beta, m, crit), abs=1e-9)
        assert S.efficiency(d.loss, best) == pytest.approx(1)


def test_optimal_design_in_blocks_against_all_designs():
    F, m, beta = np.eye(3), S.Model("weibull", 0.5, end=1.2), np.array([-0.5, 0.0, 0.8])
    L = np.array([[1, -1, 0], [1, 0, -1], [0, 1, -1]])
    pairs = list(itertools.combinations_with_replacement(range(3), 2))
    blocks = np.repeat(np.arange(4), 2)
    best = min(
        S.evaluate(F, np.array(q).ravel(), beta, m, "A", L, 1.0, blocks)
        for q in itertools.combinations_with_replacement(pairs, 4)
    )
    d = S.optimise(F, [2] * 4, beta, m, "A", L, tau=1.0)
    assert d.loss == pytest.approx(best, abs=1e-6)


def test_more_units_where_events_are_rare():
    F, m = np.eye(2), S.Model("weibull", 0.5, end=1.0)
    beta = np.array([-0.5, 0.7])
    P = m.events(beta)
    assert P[0] > 2 * P[1]
    d = S.optimise(F, 60, beta, m, "A", [[1, -1]])
    share = d.counts(2)[1] / 60
    # with sigma known the best share is proportional to 1 / sqrt(share of events)
    known = P[1] ** -0.5 / (P**-0.5).sum()
    H = np.stack([np.diag([k * P[0], (60 - k) * P[1]]) for k in range(1, 60)])
    v = np.linalg.inv(H).sum((1, 2))
    assert 1 - (np.argmin(v) + 1) / 60 == pytest.approx(known, abs=0.01)
    # with sigma unknown it lies between that and equal shares here
    each = [S.evaluate(F, [0] * k + [1] * (60 - k), beta, m, "A", [[1, -1]]) for k in range(1, 60)]
    assert share == pytest.approx(1 - (np.argmin(each) + 1) / 60, abs=1e-9)
    assert 0.5 < share < known


def test_best_inspections_against_all_choices():
    F, rows = np.eye(2), np.repeat([0, 1], 10)
    m, beta = S.Model("weibull", 0.4, end=12), np.array([1.2, 1.8])
    days, loss = S.best_inspections(2, F, rows, beta, m)
    best = min(
        S.evaluate(F, rows, beta, m.but(inspect=t)) for t in itertools.combinations(range(1, 13), 2)
    )
    assert loss == pytest.approx(best, abs=1e-9) and len(days) == 2


def test_estimates_have_the_predicted_precision():
    rng = np.random.default_rng(3)
    F = np.column_stack([np.ones(80), np.repeat([-1.0, 1.0], 40)])
    m, beta = S.Model("weibull", 0.5, inspect=(1, 2, 3, 5)), np.array([0.9, 0.3])
    V = np.linalg.inv(S.information(F, beta, m))
    est = []
    for _ in range(200):
        lo, up = m.draw(F @ beta, rng)
        est.append(S.fit(F, lo, up, m)[0])
    assert np.mean(est, 0) == pytest.approx(beta, abs=0.03)
    assert np.var(est, 0) == pytest.approx(np.diag(V), rel=0.3)


def test_fit_with_blocks_and_immune_units():
    rng = np.random.default_rng(4)
    b = np.repeat(np.arange(60), 8)
    F = np.column_stack([np.ones(480), np.tile([-1.0, 1.0], 240)])
    m = S.Model("weibull", 0.3, inspect=tuple(range(1, 15)), immune=0.25)
    lo, up = m.draw(F @ [1.3, 0.2] + 0.3 * rng.normal(size=60)[b], rng)
    beta, est, tau = S.fit(F, lo, up, m.but(immune=0.1, sigma=0.5), b)
    assert beta == pytest.approx([1.3, 0.2], abs=0.12)
    assert est.immune == pytest.approx(0.25, abs=0.07) and tau == pytest.approx(0.3, abs=0.12)
    g = approx_fprime(beta, lambda q: S.frailty_loglik(F, lo, up, q, est, b, tau), 1e-5)
    assert np.abs(g).max() < 1.0


def test_bad_input_is_refused():
    with pytest.raises(ValueError, match="kind"):
        S.Model("gamma")
    with pytest.raises(ValueError, match="before the end"):
        S.Model(end=5, inspect=(6, 7))
    with pytest.raises(ValueError, match="criterion"):
        S.optimise(np.eye(2), 4, [0, 0], S.Model(), "E")
    with pytest.raises(ValueError, match="Weibull"):
        S.cox_information(np.eye(2), [0, 0], S.Model("lognormal"))


def test_tied_event_times():
    """Checked against the definitions of Breslow and Efron, term by term."""
    rng = np.random.default_rng(12)
    n = 30
    X, g = rng.normal(size=(n, 2)), np.array([0.8, -0.5])
    time, event = rng.integers(1, 6, n), rng.random(n) < 0.7
    r = np.exp(X @ g)
    breslow = efron = 0.0
    for t in np.unique(time[event]):
        here = event & (time == t)
        d, at_risk = here.sum(), r[time >= t].sum()
        breslow += np.log(r[here]).sum() - d * np.log(at_risk)
        efron += np.log(r[here]).sum()
        efron -= sum(np.log(at_risk - k / d * r[here].sum()) for k in range(d))
    assert S.partial_loglik(X, time, event, g, ties="breslow") == pytest.approx(breslow)
    assert S.partial_loglik(X, time, event, g) == pytest.approx(efron)
    for _ in range(5):  # the order of the units in the table does not matter
        s = rng.permutation(n)
        assert S.partial_loglik(X[s], time[s], event[s], g) == pytest.approx(efron)


def test_no_ties_and_strata():
    rng = np.random.default_rng(13)
    X, g = rng.normal(size=(20, 1)), [0.4]
    time, event, block = rng.permutation(20) + 1.0, rng.random(20) < 0.8, np.arange(20) % 2
    a = S.partial_loglik(X, time, event, g, block)
    assert a == pytest.approx(S.partial_loglik(X, time, event, g, block, ties="breslow"))
    parts = [
        S.partial_loglik(X[block == b], time[block == b], event[block == b], g) for b in (0, 1)
    ]
    assert a == pytest.approx(sum(parts))
    assert S.partial_loglik(X, time, np.zeros(20, bool), g) == 0
