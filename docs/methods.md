# Methods

## Model

The time $T$ until the event of a unit with settings $f$ follows

$$\log T = \eta + \sigma W, \qquad \eta = f^\top \beta + b ,$$

where $W$ has a known distribution: the smallest extreme value distribution gives Weibull times, the normal lognormal times, the logistic log-logistic times. $b$ is a block effect. A share $\pi$ of the units may be *immune* and never have the event, so $P(T \le t) = (1 - \pi)\thinspace  G\bigl((\log t - \eta)/\sigma\bigr)$.

For the Weibull model $\beta$ also describes proportional hazards: the log hazard ratio of two settings is $-(f_1 - f_2)^\top \beta / \sigma$.

## Information of one unit

What is recorded is one of several intervals of time: between two inspections, or "nothing until the end". Let $q_1, \dots, q_m$ be the probabilities of these outcomes. The information about $\theta = (\eta, \log\sigma, \mathrm{logit}\thinspace \pi)$ is

$$W(\eta) = \sum_{j=1}^m \frac{1}{q_j} \frac{\partial q_j}{\partial\theta} \frac{\partial q_j}{\partial\theta}^\top .$$

Times that are seen exactly are treated as 300 short intervals, which gives the exact information up to a relative error of about $2 \cdot 10^{-4}$. So right censoring, interval censoring and complete data need one formula only.

**A useful special case.** For Weibull times seen up to day $c$ the information about $\eta$ is $P(T \le c)/\sigma^2$: only events count. For known $\sigma$, two groups are compared best with group sizes proportional to $1/\sqrt{P(T \le c)}$. With unknown $\sigma$ the best sizes lie closer together in the tested case.

## Information of a design

A unit with settings $f_i$ contributes $A_i^\top W(\eta_i) A_i$ about $(\beta, \log\sigma, \mathrm{logit}\thinspace \pi)$, where $A_i$ has $f_i^\top$ in its first row and unit vectors below. For a **block** let $H$, $h$ and $w$ be the sums of $A_i^\top W_i A_i$, $A_i^\top W_i e_1$ and $e_1^\top W_i e_1$. With $b \sim N(0, \tau^2)$ the block contributes

$$H - \frac{h h^\top}{w + \tau^{-2}} .$$

$\tau = 0$ means no block effects, $\tau = \infty$ fixed blocks. This is exact for complete lognormal data. Otherwise it replaces each unit by a normal observation with the same information at $b = 0$, as penalised quasi-likelihood does (Breslow and Clayton 1993).

The nuisance parameters are eliminated by the Schur complement

$$M_\beta = M_{11} - M_{12} M_{22}^{-1} M_{21} .$$

## Criteria and search

- **D**: minimise $-\frac1p \log\det M_\beta$. The efficiency $e^{\text{best} - \text{loss}}$ is the share of units that the best design would need for the same precision.
- **A**: minimise the log of the mean variance of the contrasts, $\mathrm{tr}(L M_\beta^{-1} L^\top)/\mathrm{rows}(L)$.
- With draws from a prior the criterion is averaged over the draws.

`optimise` starts from random designs, replaces units by better candidates and swaps units between blocks until nothing improves. A change affects one or two blocks, so only their contribution is recomputed, for all candidates at once. `best_inspections` exchanges days in the same way.

**Why the upper setting moves.** At a setting where few events are seen, a unit contributes little. Moving it towards the middle shortens the distance between the groups but adds events. The optimum balances the two.

## Cox regression

The partial likelihood leaves the baseline hazard open. It depends only on the order of the times, so the cumulative baseline hazard can serve as time $u$, up to its value $u_c$ at the end of the trial. With $r_i = e^{x_i^\top \gamma}$ and $S_k(u) = \sum_i x_i^{\otimes k} r_i e^{-u r_i}$ the expected information in large samples is

$$\int_0^{u_c} \left( S_2 - \frac{S_1 S_1^\top}{S_0} \right) du ,$$

summed over strata if blocks have baseline hazards of their own. It equals the information of the Weibull model for $\gamma = 0$ and is smaller otherwise (Efron 1977).

## Checks

- Complete data: the known information matrices of the Weibull, normal and logistic families.
- The information equals the variance of the score in 60 000 simulated units for five models, among them interval-censored ones and ones with immune units.
- More inspections and longer trials never reduce the information (all eigenvalues of the difference are non-negative).
- Cox information: closed form for $\gamma = 0$; mean curvature of the partial likelihood in 600 simulated trials within 3 %.
- Blocks: exact for lognormal data; within 12 % of the variance from the exact marginal likelihood (Gauss–Hermite, 4000 blocks) for censored Weibull data.
- The search finds the best of all designs, with and without blocks, for small problems. `best_inspections` finds the best of all pairs of days.
- Maximum likelihood estimates from 200 simulated trials have the predicted variance within the simulation error.
