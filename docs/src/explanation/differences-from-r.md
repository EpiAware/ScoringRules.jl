# [Differences from R](@id differences-from-r)

ScoringRules.jl is a port of the R package
[`scoringRules`](https://github.com/FK83/scoringRules) (version 1.1.3). In
most cases the two packages produce identical numerical results, but there are
known divergences that users coming from R should be aware of.

## CRPS gradients and Hessians

R exports closed-form CRPS derivatives with respect to location and scale
(`gradcrps_*`, `hesscrps_*`) for the normal, logistic and Student's ``t``
families and their truncated and censored variants. ScoringRules.jl provides
no closed-form derivatives; gradients come from automatic differentiation of
`crps`.

## GEV CRPS: Gumbel limit (shape ≈ 0)

As the shape goes to zero the general closed form cancels two terms of size `1/ξ`, so it loses a relative `eps/ξ`. R falls back to numerical integration there (and warns that installing the `gsl` package would sharpen it). This package evaluates the Gumbel limit analytically with the exponential integral ``\mathrm{Ei}`` from [SpecialFunctions.jl](https://github.com/JuliaMath/SpecialFunctions.jl):

```math
\mathrm{CRPS}_\mathrm{Gumbel} = -z + \gamma_E - \log 2 - 2\,\mathrm{Ei}(-e^{-z})
```

where ``z = (y - \mu)/\sigma`` and ``\gamma_E = -\psi(1)`` is the Euler–Mascheroni constant. The switch between the two expressions sits at ``|\xi| = \sqrt{\mathrm{eps}}``, where the error of each is around ``3 \times 10^{-8}``. R switches at ``10^{-12}`` instead, which leaves its general expression to cancel for four more orders of magnitude: just above that threshold it is out by between ``10^{-4}`` and ``2 \times 10^{-3}`` relative. At ``\sqrt{\mathrm{eps}}`` R is on its general branch and accurate.

## Generalised Pareto CRPS near shape 0

R forms `(1 + ξz)^(-1/ξ)` directly. For a small shape the whole of `ξz` is lost to rounding in the `1 + ξz`, and dividing by `ξ` in the exponent multiplies that error by `1/ξ`: at `shape = 1e-12` and `y = 0.5`, `crps_gpd` gives 0.2130074 where the exponential limit is 0.2130613. This package takes the same expression through `log1p`, which is accurate to the last bit or two for every shape, and continues it smoothly to the exponential limit at shape 0, so derivatives in the shape are also right there.

## Ensemble DSS: population vs sample variance

`dss(dat, y)` for an ensemble `dat` uses the **population** variance
``\hat{\sigma}^2 = \frac{1}{n}\sum_i(x_i - \bar{x})^2``, computed as
`mean(dat.^2) - mean(dat).^2`. This matches R's `dss_sample` / `dss_edf`,
which also uses the biased (population) estimator. Julia's `var` function uses
the ``n-1`` denominator, so passing `var(dat)` directly would not match R.
The implementation avoids `Statistics.var` deliberately.

## Ensemble member weights

The sample `crps` (`method = :edf`) and `dss` accept member weights `w`,
matching R's `crps_sample` and `dss_sample`.

Across all sample scores, member weights must be finite, non-negative and sum
to a positive value, otherwise an error is thrown. R also errors on missing,
infinite and negative weights but returns `NaN` for an all-zero weight vector.

## Parameter conventions

The following parameter conventions differ from R's function arguments:

| Quantity | R convention | Julia / Distributions.jl |
|:---|:---|:---|
| `LogLogistic` | `locationlog, scalelog` | `LogLogistic(α, β)`: α = exp(locationlog), β = 1/scalelog |
| `GeneralizedPareto` | `location, scale, shape` | `GeneralizedPareto(μ, σ, ξ)` — same order |
| `NegativeBinomial` | `size, prob` (success prob) | `NegativeBinomial(r, p)` — same meaning |
| `Hypergeometric` | `m, n, k` (white, black, draws) | `Hypergeometric(s, f, n)` (successes, failures, draws) — s=m, f=n, n=k |
| `TwoPieceNormal` | `location, scale1, scale2` | `TwoPieceNormal(location, scale1, scale2)` — same |
| smooth weights | `get_weight_func(name, mu, sigma, weight)` | [`weight_function`](@ref) and [`chaining_function`](@ref) |

## Reporting discrepancies

If you find a numerical result that differs from R and is not listed above,
please open an issue on the
[GitHub repository](https://github.com/EpiAware/ScoringRules.jl). The test
suite includes a set of reference values generated from R's `scoringRules`
package, so discrepancies can usually be identified precisely.
