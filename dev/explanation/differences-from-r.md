# Differences from R

ScoringRules.jl is a port of the R package [`scoringRules`](https://github.com/FK83/scoringRules) (version 1.1.3). In most cases the two packages produce identical numerical results, but there are known divergences that users coming from R should be aware of.

## CRPS gradients and Hessians

R exports closed-form CRPS derivatives with respect to location and scale (`gradcrps_*`, `hesscrps_*`) for the normal, logistic and Student's $t$ families and their truncated and censored variants. ScoringRules.jl provides no closed-form derivatives; gradients come from automatic differentiation of `crps`.

## GEV CRPS: Gumbel limit (shape ≈ 0)

As the shape goes to zero the general closed form cancels two terms of size `1/ξ`, so it loses a relative `eps/ξ`. R falls back to numerical integration there (and warns that installing the `gsl` package would sharpen it). This package evaluates the Gumbel limit analytically with the exponential integral $\mathrm{Ei}$ from [SpecialFunctions.jl](https://github.com/JuliaMath/SpecialFunctions.jl):

$$\mathrm{CRPS}_\mathrm{Gumbel} = -z + \gamma_E - \log 2 - 2\,\mathrm{Ei}(-e^{-z})$$

where $z = (y - \mu)/\sigma$ and $\gamma_E = -\psi(1)$ is the Euler–Mascheroni constant. The switch between the two expressions sits at $|\xi| = 1.5 \times 10^{-7}$, where the error of each is around $10^{-7}$. R switches at $10^{-12}$ instead, which leaves its general expression to cancel for four more orders of magnitude: just above that threshold it is out by between $10^{-4}$ and $2 \times 10^{-3}$ relative. At $1.5 \times 10^{-7}$ R is on its general branch and accurate.

## Generalised Pareto CRPS near shape 0

R forms `(1 + ξz)^(-1/ξ)` directly. For a small shape the whole of `ξz` is lost to rounding in the `1 + ξz`, and dividing by `ξ` in the exponent multiplies that error by `1/ξ`: at `shape = 1e-12` and `y = 0.5`, `crps_gpd` gives 0.2130074 where the exponential limit is 0.2130613. This package takes the same expression through `log1p`, which keeps the part of `ξz` that `1 + ξz` loses, and continues it smoothly to the exponential limit at shape 0, so derivatives in the shape are also right there.

## Poisson CRPS at large means

Above a mean of $5 \times 10^4$ ($2\lambda > 10^5$), R's `besselI(x, nu, expon.scaled = TRUE)` returns zero, so `crps_pois` returns wrong scores. At $\lambda = 10^8$ with $y = \lambda$ it returns 7978.85, whereas the normal limit $\sqrt{\lambda}(\sqrt{2} - 1)/\sqrt{\pi}$ is about 2337 and ScoringRules.jl returns 2336.95.

ScoringRules.jl uses a large-argument expansion for the scaled Bessel functions and a saddle-point form for the Poisson mass once $2\lambda \ge 10^6$. Scores stay finite and accurate up to a mean of about $10^{28}$; beyond that the Poisson CDF throws a `DomainError`.

## Negative binomial CRPS at large sizes

The negative binomial CRPS needs the hypergeometric factor ${}_2F_1(r + 1, \tfrac{1}{2}; 2; -z)$ with $z = 4(1 - p)/p^2$. For an integer size R's `crps_nbinom` evaluates it through Euler's transformation, a polynomial of degree $r - 1$, and where that result is not finite it falls back to other transformations from the `hypergeo` package. Its result loses accuracy as the size $r$ grows. From a size of about $10^6$ R drifts from the exact score: with $y$ at the mean and $p = 0.5$ it is out by $1.8 \times 10^{-9}$ relative at $r = 10^6$, and at $r = 10^{12}$ it returns 328088.9 where a brute-force sum over the distribution gives 330494.6. At $p = 0.9999$ it returns `NA` from a size of about $1.8 \times 10^6$, and at $p = 0.999$ from about $1.8 \times 10^5$.

ScoringRules.jl keeps the Gauss series only where it is within $5 \times 10^{-14}$: for $r + 1 < 9$, for $r + 1 < 16$ with $z \ge 2$, and wherever $(r + 1) z < 6$. Elsewhere it uses the Pfaff transformation, a series of positive terms only, and for the largest arguments a Gauss-Laguerre rule on the Euler integral. Its scores agree with brute-force sums to $3 \times 10^{-12}$ relative up to a size of $10^6$ and to $1.5 \times 10^{-9}$ at $10^{12}$. Where R returns a score at an integer size, the two packages agree below a size of about $10^6$ and differ above it.

## GEV moments near the Gumbel limit

`dss` needs the GEV mean $\mu + \sigma(\Gamma(1-\xi) - 1)/\xi$ and variance $\sigma^2(\Gamma(1-2\xi) - \Gamma(1-\xi)^2)/\xi^2$. Both numerators vanish as $\xi \to 0$, so evaluating the expressions as written cancels. R's `dss_gev` and `Distributions.jl` both do so and switch to the Gumbel moments only once $|\xi|$ is below a tiny threshold. Just above that threshold the score is wrong: at $\xi = 10^{-8}$, $y = 1.3$ both give 1.033 where the Gumbel value is 0.815, at $\xi = 10^{-5}$ R is out by about $2 \times 10^{-7}$, and at $\xi = 10^{-12}$ R returns `NaN`.

For $|\xi| \le 0.1$ ScoringRules.jl takes both moments from the Maclaurin series $\log\Gamma(1-\xi) = \gamma_E\xi + \sum_{k \ge 2} \zeta(k)\xi^k/k$, dividing out the leading $\xi$ (mean) or $\xi^2$ (variance) term by term so nothing cancels. The moments are then accurate to a few units in the last place across that range, the Gumbel limit comes out at $\xi = 0$ without a special case, and derivatives in $\xi$ stay finite and correct there. For $|\xi| > 0.1$ the closed forms lose at most two digits and are used directly, so the two packages agree.

## Ensemble DSS: population vs sample variance

`dss(dat, y)` for an ensemble `dat` uses the **population** variance $\hat{\sigma}^2 = \frac{1}{n}\sum_i(x_i - \bar{x})^2$, computed as `mean(dat.^2) - mean(dat).^2`. This matches R's `dss_sample` / `dss_edf`, which also uses the biased (population) estimator. Julia's `var` function uses the $n-1$ denominator, so passing `var(dat)` directly would not match R. The implementation avoids `Statistics.var` deliberately.

## Ensemble member weights

The sample `crps` (`method = :edf`) and `dss` accept member weights `w`, matching R's `crps_sample` and `dss_sample`. Member weights are not supported for `method = :fair` and throw an `ArgumentError`.

Across all sample scores, member weights must be finite, non-negative and sum to a positive value, otherwise an error is thrown. R also errors on missing, infinite and negative weights but returns `NaN` for an all-zero weight vector.

## Fair ensemble scores

Both sample `crps` and `es` accept `method = :fair` to compute the finite-ensemble unbiased estimators of Ferro (2014) and Krüger et al. (2021) for unweighted ensembles with at least two members (`m >= 2`). R's `scoringRules` v1.1.3 provides only the empirical (`:edf`) and kernel density (`:kde`) estimators, so `method = :fair` is an extension in ScoringRules.jl.

## Weighted interval score

`wis` and the splits `decompose(wis, ...)` and `decompose(interval_score, ...)` are extensions: R `scoringRules` has neither a weighted interval score nor a split of the interval score into its parts. Their values match `wis` and the internal `interval_score` of the R package `scoringutils` (version 2.1.2). With its default `weigh = TRUE`, that `interval_score` is the interval score here multiplied by $(1 - \mathrm{level})/2$. `wis` here needs a median forecast, at quantile level 0.5 in the quantile form, and throws without one; scoringutils `wis` scores intervals without a median by dropping the median term and dividing by $K$ instead of $K + 1/2$.

## Parameter conventions

The following parameter conventions differ from R's function arguments:

| Quantity            | R convention                               | Julia / Distributions.jl                                                                                                            |
|:------------------- |:------------------------------------------ |:----------------------------------------------------------------------------------------------------------------------------------- |
| `LogLogistic`       | `locationlog, scalelog`                    | `LogLogistic(α, β)`: α = exp(locationlog), β = 1/scalelog                                                                           |
| `GeneralizedPareto` | `location, scale, shape`                   | `GeneralizedPareto(μ, σ, ξ)` — same order                                                                                           |
| `NegativeBinomial`  | `size, prob` (success prob)                | `NegativeBinomial(r, p)` — same meaning                                                                                             |
| `Hypergeometric`    | `m, n, k` (white, black, draws)            | `Hypergeometric(s, f, n)` (successes, failures, draws) — s=m, f=n, n=k                                                              |
| `TwoPieceNormal`    | `location, scale1, scale2`                 | `TwoPieceNormal(location, scale1, scale2)` — same                                                                                   |
| smooth weights      | `get_weight_func(name, mu, sigma, weight)` | [`weight_function`](/lib/public#ScoringRules.weight_function) and [`chaining_function`](/lib/public#ScoringRules.chaining_function) |

## Reporting discrepancies

If you find a numerical result that differs from R and is not listed above, please open an issue on the [GitHub repository](https://github.com/EpiAware/ScoringRules.jl). The test suite includes a set of reference values generated from R's `scoringRules` package, so discrepancies can usually be identified precisely.
