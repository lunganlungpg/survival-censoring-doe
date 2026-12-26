"""Worked examples. `python examples/run.py` rewrites results/ and assets/.

--quick runs small versions and does not touch the stored files.
"""

import sys

import figstyle as fs
import numpy as np

import survdoe as S

QUICK = "--quick" in sys.argv
if QUICK:
    fs.save = lambda fig, name: fs.plt.close(fig)
    fs.table = lambda name, rows, digits=5: print(name, rows[0])

X = np.linspace(-1, 1, 21)  # one factor, for example the water potential of the seed bed, coded
LINE = np.column_stack([np.ones(21), X])
SLOPE = [[0, 1]]
FIVE = np.repeat([0, 5, 10, 15, 20], 8)


def show(d):
    c = d.counts(21)
    return " + ".join(f"{c[i]} at {X[i]:+.1f}" for i in np.where(c)[0]).replace("+0.0", "0")


def settings():
    """Where to put 40 units if the trial ends after a while. Median time: 4.2 days at 0."""
    rows, beta = [], np.array([1.6, 0.8])
    for end in (14, 7) if QUICK else (np.inf, 14, 10, 7, 5, 4, 3):
        m = S.Model("weibull", 0.35, end=end)
        row = dict(
            end=end if np.isfinite(end) else "none",
            events_low=100 * float(m.events(0.8)),
            events_high=100 * float(m.events(2.4)),
        )
        for name, crit, L in (("D", "D", None), ("slope", "A", SLOPE)):
            d = S.optimise(LINE, 40, beta, m, crit, L)
            eff = lambda r: 100 * S.efficiency(S.evaluate(LINE, r, beta, m, crit, L), d.loss)  # noqa: B023, E731
            row |= {
                f"{name}_best": show(d),
                f"{name}_ends": eff([0] * 20 + [20] * 20),
                f"{name}_five_levels": eff(FIVE),
            }
            row[f"{name}_events_at_upper"] = 100 * float(m.events(beta @ LINE[d.rows.max()]))
        rows.append(row)
    fs.table("settings", rows, 3)
    return rows


def prior():
    """The best design depends on the unknown effect. What if the guess is wrong?"""
    rng = np.random.default_rng(1)
    m, guess = S.Model("weibull", 0.35, end=5), np.array([1.6, 0.8])
    draw = lambda n: guess + rng.normal(size=(n, 2)) * [0.3, 0.3]  # noqa: E731
    designs = {
        "best for the guess": S.optimise(LINE, 40, guess, m).rows,
        "best on average over the prior": S.optimise(
            LINE, 40, draw(20 if QUICK else 100), m, starts=3 if QUICK else 6, rng=rng
        ).rows,
        "five equal levels": FIVE,
        "both ends": np.repeat([0, 20], 20),
    }
    eff = {k: [] for k in designs}
    for b in draw(10 if QUICK else 400):
        best = S.optimise(LINE, 40, b, m, starts=2).loss
        for k, r in designs.items():
            eff[k].append(100 * S.efficiency(S.evaluate(LINE, r, b, m), best))
    rows = [
        dict(
            design=k,
            units=show(S.Design(designs[k], None, 0)),
            mean=float(np.mean(v)),
            worst_tenth=float(np.quantile(v, 0.1)),
            at_guess=float(
                100
                * S.efficiency(
                    S.evaluate(LINE, designs[k], guess, m), S.optimise(LINE, 40, guess, m).loss
                )
            ),
        )
        for k, v in eff.items()
    ]
    fs.table("prior", rows, 3)


def inspections():
    """Two seed lots, 14 days. On which days should somebody count?"""
    F, rows_, beta = np.eye(2), np.repeat([0, 1], 20), np.array([1.1, 2.1])  # typical days 3 and 8
    m, L = S.Model("weibull", 0.35, end=14), [[-1, 1]]
    full = S.evaluate(F, rows_, beta, m, "A", L)
    rows = []
    for k in (2, 3) if QUICK else range(2, 11):
        days, loss = S.best_inspections(k, F, rows_, beta, m, "A", L)
        even = tuple(np.round(np.linspace(0, 14, k + 1)[1:]))
        rows.append(dict(inspections=k, best_days=" ".join(f"{d:g}" for d in days), best=100 * S.efficiency(loss, full),
                         even_days=" ".join(f"{d:g}" for d in even), even=100 * S.efficiency(S.evaluate(F, rows_, beta, m.but(inspect=even), "A", L), full)))  # fmt: skip
    daily = S.evaluate(F, rows_, beta, m.but(inspect=tuple(range(1, 15))), "A", L)
    rows.append(
        dict(
            inspections=14,
            best_days="daily",
            best=100 * S.efficiency(daily, full),
            even_days="daily",
            even=100 * S.efficiency(daily, full),
        )
    )
    fs.table("inspections", rows, 3)
    return rows


def groups():
    """A control and four treatments in eight blocks of six; the treatments delay the event."""
    F, L = np.eye(5), np.column_stack([-np.ones(4), np.eye(4)])
    beta, blocks = np.log([8.0, 10, 14, 18, 25]), np.repeat(np.arange(8), 6)
    equal = np.array([(np.arange(6) + j) % 5 for j in range(8)]).ravel()
    rows = []
    for end in (12,) if QUICK else (30, 12, 7):
        for tau in (0.0, 0.4):
            m = S.Model("weibull", 0.5, end=end)
            d = S.optimise(F, [6] * 8, beta, m, "A", L, tau=tau, starts=6)
            old = S.optimise(F, [6] * 8, beta, S.Model("lognormal", 0.5), "A", L, tau=tau, starts=6)
            at = dict(beta=beta, model=m, criterion="A", contrasts=L, tau=tau, blocks=blocks)
            rows.append(dict(end=end, tau=tau, events=" ".join(f"{100 * e:.0f}" for e in m.events(beta)), best=" ".join(map(str, d.counts(5))),
                             optimal_without_censoring=100 * S.efficiency(S.evaluate(F, old.rows, **at), d.loss), equal=100 * S.efficiency(S.evaluate(F, equal, **at), d.loss)))  # fmt: skip
    fs.table("groups", rows, 3)


def length():
    """Units needed for the same precision if the trial is stopped earlier."""
    F, rows_, beta, L = np.eye(2), np.repeat([0, 1], 20), np.array([1.1, 2.1]), [[-1, 1]]
    rows = []
    never = {
        c: S.evaluate(F, rows_, beta, S.Model("weibull", 0.35, immune=c), "A", L)
        for c in (0.0, 0.2)
    }
    for end in (7, 14) if QUICK else (4, 5, 6, 7, 8, 10, 12, 14, 20):
        row = dict(end=end)
        for c in never:
            m = S.Model("weibull", 0.35, end=end, immune=c)
            row[f"units_immune_{100 * c:.0f}"] = 100 / S.efficiency(
                S.evaluate(F, rows_, beta, m, "A", L), never[c]
            )
        row["events_slow_group"] = 100 * float(S.Model("weibull", 0.35, end=end).events(2.1))
        rows.append(row)
    fs.table("length", rows, 3)
    return rows


def cox():
    """Precision of Cox regression as a share of the Weibull model, two groups of 50."""
    rows = []
    for ratio in (1.0, 2.0) if QUICK else (1.0, 1.5, 2.0, 3.0, 5.0, 10.0):
        for end in (np.inf, 1.0):
            m, beta = S.Model("weibull", 1.0, end=end), np.array([-np.log(ratio)])
            x = np.repeat([0.0, 1.0], 50)[:, None]
            semi = S.cox_information(x, beta, m)[0, 0]
            H = S.information(np.column_stack([np.ones(100), x]), np.r_[0, beta], m, nuisance=True)
            J = np.array([0, -1, beta[0]])  # log hazard ratio = -beta / sigma, here at sigma = 1
            whole = 1 / (J @ np.linalg.inv(H) @ J)
            rows.append(
                dict(
                    hazard_ratio=ratio,
                    end=end if np.isfinite(end) else "none",
                    cox_share=100 * semi / whole,
                )
            )
    fs.table("cox", rows, 4)


def check():
    """Predicted and simulated standard errors for small trials with blocks.

    From the quartiles, because a group without any event has an infinite estimate.
    """
    F0, L = np.eye(3), np.array([[-1, 1, 0], [-1, 0, 1]])
    beta, rows = np.log([5.0, 7, 10]), []
    for end, inspect, tau in (
        (10, None, 0.3),
        (10, (2, 4, 6, 8, 10), 0.3),
        (6, None, 0.3),
        (6, None, 0.8),
    ):
        m = S.Model("weibull", 0.4, end=end, inspect=inspect)
        d = S.optimise(F0, [6] * 8, beta, m, "A", L, tau=tau)
        F, rng, est = F0[d.rows], np.random.default_rng(2), []
        V = L @ np.linalg.inv(S.information(F, beta, m, d.blocks, tau)) @ L.T
        for _ in range(5 if QUICK else 300):
            lo, up = m.draw(F @ beta + tau * rng.normal(size=8)[d.blocks], rng)
            est.append(L @ S.fit(F, lo, up, m, d.blocks, start=beta)[0])
        est = np.array(est)
        quart = np.quantile(est, [0.25, 0.75], axis=0)
        empty = 1 - np.prod(1 - (1 - m.events(beta)) ** d.counts(3))
        rows.append(
            dict(
                end=end,
                inspections=len(inspect) if inspect else "continuous",
                tau=tau,
                predicted=float(np.sqrt(np.diag(V).mean())),
                simulated=float(np.sqrt((((quart[1] - quart[0]) / 1.349) ** 2).mean())),
                group_without_events=100 * float(empty),
            )
        )
    fs.table("check", rows, 3)


def main():
    a = settings()
    prior()
    b = inspections()
    groups()
    c = length()
    cox()
    check()
    if QUICK:
        return
    fig, ax = fs.plt.subplots(1, 3, figsize=(12.5, 3.8))
    a = [r for r in a if r["end"] != "none"]
    e = [r["end"] for r in a]
    ax[0].plot(
        e,
        [r["D_ends"] for r in a],
        "s-",
        color=fs.ORANGE,
        label="both ends (optimal without censoring)",
    )
    ax[0].plot(e, [r["D_five_levels"] for r in a], "^-", color=fs.GREY, label="five equal levels")
    ax[0].axhline(100, color=fs.BLUE, lw=1.6, label="best design for the trial")
    ax[0].set(
        xlabel="end of the trial, days",
        ylabel="efficiency, %",
        title="Where to put the units",
        ylim=(0, 106),
    )
    ax[0].legend(fontsize=8, loc="lower right")
    b = b[:-1]
    ax[1].plot(
        [r["inspections"] for r in b],
        [r["best"] for r in b],
        "o-",
        color=fs.BLUE,
        label="best days",
    )
    ax[1].plot(
        [r["inspections"] for r in b],
        [r["even"] for r in b],
        "s-",
        color=fs.ORANGE,
        label="evenly spread days",
    )
    ax[1].set(
        xlabel="number of inspections in 14 days",
        ylabel="% of the information of exact times",
        title="When to look",
        ylim=(0, 106),
    )
    ax[1].legend(fontsize=8, loc="lower right")
    ax[2].plot(
        [r["end"] for r in c],
        [min(r["units_immune_0"], 1e3) for r in c],
        "o-",
        color=fs.BLUE,
        label="all units react in the end",
    )
    ax[2].plot(
        [r["end"] for r in c],
        [min(r["units_immune_20"], 1e3) for r in c],
        "s-",
        color=fs.ORANGE,
        label="20 % never react",
    )
    ax[2].set(
        xlabel="end of the trial, days",
        ylabel="units for the same precision, %",
        title="When to stop",
        ylim=(80, 600),
    )
    ax[2].legend(fontsize=8)
    fs.save(fig, "designs")


if __name__ == "__main__":
    main()
