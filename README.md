![survival-censoring-doe](assets/banner.svg)

[![tests](https://github.com/lunganlungpg/survival-censoring-doe/actions/workflows/tests.yml/badge.svg)](https://github.com/lunganlungpg/survival-censoring-doe/actions/workflows/tests.yml)

Seed germination, flowering, pest onset and drought mortality are measured as the time until something happens. Some units never get there before the trial ends, and events between two inspections are only known to lie in between. This package computes how much such data say, and finds exact D- and A-optimal designs, the best inspection days and the right length of the trial.

**[Try it in the browser](https://lunganlungpg.github.io/survival-censoring-doe/)** · [Maths](docs/methods.md)

![Where to put the units, when to look, when to stop](assets/designs.svg)

## Quick start

```bash
git clone https://github.com/lunganlungpg/survival-censoring-doe
cd survival-censoring-doe
pip install -e ".[dev]"
pytest
python examples/run.py      # rebuilds results/ and assets/
```

```python
import numpy as np
import survdoe as S

x = np.linspace(-1, 1, 21)  # drought stress, coded
F = np.column_stack([np.ones(21), x])
guess = [1.6, 0.8]  # log days at x = 0, and the slowdown for each unit of x

trial = S.Model("weibull", sigma=0.35, end=7)  # stops after 7 days
d = S.optimise(F, 40, guess, trial, criterion="D")
print({round(float(v), 1): int(n) for v, n in zip(x, d.counts(21)) if n})  # {-1.0: 20, 0.4: 20}

ends = S.evaluate(F, [0] * 20 + [20] * 20, guess, trial)
print(f"both ends: {S.efficiency(ends, d.loss):.0%}")  # 78%

days, loss = S.best_inspections(4, F, d.rows, guess, trial)  # inspect only four times
print(days, f"{S.efficiency(loss, d.loss):.0%} of the information of exact times")

# control and two treatments in 8 blocks of 6 with block effects (frailty)
c = S.optimise(np.eye(3), [6] * 8, np.log([5, 7, 10]), trial, "A", [[-1, 1, 0], [-1, 0, 1]], tau=0.3)
print(c.counts(3))
```

Weibull (proportional hazards), lognormal and log-logistic times, right and interval censoring, units that never react (`immune`), random or fixed blocks, priors instead of a single guess, and `cox_information` for the partial likelihood.

## What came out

- **The classical design fails under strong censoring.** If all events are seen, half of the units go to each end of the range. With a trial that ends after 7 days, when 24 % of the events at the upper end are seen, that design has 78 % efficiency; with an end after 5 days, 69 %. The upper group should move to a setting where roughly half of the units still react.
- **The best design is robust to a wrong guess here.** With a prior sd of 0.3 for both parameters it still had 91 % efficiency on average, and averaging over the prior improved that by less than one point. Five equal levels had 73 %.
- **Few inspections are enough on the right days.** Two groups with typical days 3 and 8, 14 days long: four inspections on days 3, 4, 9 and 12 keep 83 % of the information of exact times, four evenly spread ones 66 %. Three evenly spread inspections keep only 31 %. Daily counts keep 95 %.
- **Units that never react make trials longer.** Without them, a stop after 10 days costs 12 % more units. If 20 % never react, it costs 85 % more, because slow and immune units look the same.
- **For comparing treatments, censoring matters less.** For a control and four treatments with 8 to 53 % events, equal replication had 94 % efficiency and the classical design with more control units 91 %.
- **Cox regression loses little for moderate effects.** With two groups it keeps at least 97 % of the information of the Weibull model for hazard ratios up to 2, and 80 % at a ratio of 10.
- **The predicted standard errors are slightly optimistic.** In small simulated trials with blocks (48 units) the real spread of the estimates was up to 14 % larger.

```mermaid
flowchart LR
  M[Time model, end, inspections, immune share] --> W[Information of one unit]
  G[Guess or prior] --> W
  W --> I[Information of a design, blocks, sigma unknown]
  I --> D[Exact D- or A-optimal design]
  I --> T[Best inspection days]
  I --> L[Length of the trial]
  D --> C[Check by simulation and fitting]
```

## Limits

- The designs need a guess of the effects. Use several draws from a prior, and check the design for other values.
- Block effects are treated by an approximation (one Gauss–Newton step around zero). It agrees with the exact likelihood within 12 % in the tested case. Strong heterogeneity between blocks needs a simulation.
- `cox_information` is a large-sample formula. Strata with very few units have less information than it says.
- Censoring by the end of the trial and by inspections is covered. Random losses of units, competing events and settings that change over time are not.
- A group in which no event is seen has no finite estimate. Large-sample theory does not warn about this; check `Model.events`.

## References

- Breslow, N. E. and Clayton, D. G. (1993). Approximate inference in generalized linear mixed models. *Journal of the American Statistical Association* 88, 9–25.
- Cox, D. R. (1972). Regression models and life-tables. *Journal of the Royal Statistical Society B* 34, 187–220.
- Efron, B. (1977). The efficiency of Cox's likelihood function for censored data. *Journal of the American Statistical Association* 72, 557–565.
- Kalbfleisch, J. D. and Prentice, R. L. (2002). *The Statistical Analysis of Failure Time Data*, 2nd ed. Wiley.
- Konstantinou, M., Biedermann, S. and Kimber, A. (2014). Optimal designs for two-parameter nonlinear models with application to survival models. *Statistica Sinica* 24, 415–428.
- López-Fidalgo, J., Rivas-López, M. J. and del Campo, R. (2009). Optimal designs for Cox regression. *Statistica Neerlandica* 63, 135–148.

MIT licence. To cite, see [CITATION.cff](CITATION.cff).
