# Differences from R

ScoringRules.jl is a port of the R package [`scoringRules`](https://github.com/FK83/scoringRules) (version 1.1.3). In most cases the two packages produce identical numerical results, but there are known divergences that users coming from R should be aware of.

## CRPS gradients and Hessians

R exports closed-form CRPS derivatives with respect to location and scale (`gradcrps_*`, `hesscrps_*`) for the normal, logistic and Student's $t$ families and their truncated and censored variants. ScoringRules.jl provides no closed-form derivatives; gradients come from automatic differentiation of `crps`.

## GEV CRPS: Gumbel case (shape ≈ 0)

For a `GeneralizedExtremeValue(μ, σ, 0)` distribution (the Gumbel limit, $\xi \to 0$), the general closed-form expression is numerically unstable. R's implementation falls back to numerical integration in this limit.

ScoringRules.jl instead evaluates the Gumbel limit analytically using the exponential integral $\mathrm{Ei}$ from [SpecialFunctions.jl](https://github.com/JuliaMath/SpecialFunctions.jl):

$$\mathrm{CRPS}_\mathrm{Gumbel} = -z - \gamma_E - \log 2 - 2\,\mathrm{Ei}(-e^{-z})$$

where $z = (y - \mu)/\sigma$ and $\gamma_E = -\psi(1)$ is the Euler–Mascheroni constant. This is the same formula as for the general GEV but taken in the limit $\xi \to 0$. Numerically it is more accurate than the integrate fallback because `expinti` is implemented in arbitrary precision. Results agree with R's numerical integration to within the integration tolerance in all tested cases.

## Poisson CRPS at large means

Above a mean of $5 \times 10^4$ ($2\lambda > 10^5$), R's `besselI(x, nu, expon.scaled = TRUE)` returns zero, so `crps_pois` returns wrong scores. At $\lambda = 10^8$ with $y = \lambda$ it returns 7978.85, whereas the normal limit $\sqrt{\lambda}(\sqrt{2} - 1)/\sqrt{\pi}$ is about 2337 and ScoringRules.jl returns 2336.95.

ScoringRules.jl uses a large-argument expansion for the scaled Bessel functions and a saddle-point form for the Poisson mass once $2\lambda \ge 10^6$. Scores stay finite and accurate up to a mean of about $10^{28}$; beyond that the Poisson CDF throws a `DomainError`.

## Ensemble DSS: population vs sample variance

`dss(dat, y)` for an ensemble `dat` uses the **population** variance $\hat{\sigma}^2 = \frac{1}{n}\sum_i(x_i - \bar{x})^2$, computed as `mean(dat.^2) - mean(dat).^2`. This matches R's `dss_sample` / `dss_edf`, which also uses the biased (population) estimator. Julia's `var` function uses the $n-1$ denominator, so passing `var(dat)` directly would not match R. The implementation avoids `Statistics.var` deliberately.

## Ensemble member weights

The sample `crps` (`method = :edf`) and `dss` accept member weights `w`, matching R's `crps_sample` and `dss_sample`.

Across all sample scores, member weights must be finite, non-negative and sum to a positive value, otherwise an error is thrown. R also errors on missing, infinite and negative weights but returns `NaN` for an all-zero weight vector.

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
