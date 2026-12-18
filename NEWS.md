## Unreleased

- `pit(d, y)`, `pit(dat, y)` and `pit(q_levels, q_forecasts, y)` give the probability integral transform of a single distribution, sample or quantile forecast as a `(lower, upper)` range. For a continuous forecast the range is a point. `randomise = true` draws a value from the range, as in the randomised PIT of Czado, Gneiting and Held (2009).
- `wis` computes the weighted interval score of Bracher et al. (2021) from a median and central intervals or from a set of quantile forecasts. `decompose(wis, ...)` and `decompose(interval_score, ...)` split the weighted interval score and the interval score into dispersion, overprediction and underprediction.
- `crps` for `GeneralizedExtremeValue` and `GeneralizedPareto` stays accurate as the shape nears 0: the GEV switches to its Gumbel limit at `|ξ| < 1.5e-7` rather than `1e-12`, cutting the worst error near the switch from about 1e-2 to 1e-7 relative, and the GPD is computed through `log1p`, so it reaches the exponential limit with no threshold and its derivative in the shape is continuous at 0. A GEV forecast scores `Inf` at an infinite observation at every shape; it used to return `NaN` at shape 0.
- `crps(::Poisson, y)` returns `NaN` for a `NaN` observation, `Inf` for an infinite one and a finite score for an observation beyond the range of `Int`, as R's `crps_pois` does. It used to throw.
- `dss(::GeneralizedExtremeValue, y)` takes the mean and variance from a series near the Gumbel limit, so the score stays accurate for small nonzero shapes: at shape `1e-8` it used to be 1.033 where the Gumbel value is 0.815.
- `crps(dat, y; bw)` warns that `bw` is ignored when the method is `:edf`, as R's `crps_sample` does.
- The Poisson `crps` no longer throws an `AmosException` beyond `λ ≈ 5e8` and is accurate for large means.

## 1.0.0

First working version: a port of the R
[`scoringRules`](https://github.com/FK83/scoringRules) package (Jordan, Krüger,
Lerch and Allen). See the README for attribution and provenance.

- Three univariate scores via multiple dispatch: `crps`, `logs`, `dss`, for the
  forecast families R scoringRules scores with each. `crps` has a closed form
  for each family; `logs` and `dss` take the density and the first two
  moments from `Distributions.jl`.
- Closed-form CRPS for the normal (plus truncated, censored and generalised
  truncated/censored), logistic, Student-t, Laplace, exponential, gamma, beta,
  uniform, log-normal, log-logistic, log-Laplace, GEV, GPD, two-piece normal,
  two-piece exponential and mixture-of-normals families, and for the Poisson,
  negative binomial, binomial and hypergeometric discrete families.
- `LogLaplace`, `TwoPieceNormal` and `TwoPieceExponential` distribution types
  (the log-logistic uses `Distributions.LogLogistic`).
- `BoundaryMass(dist; lower, upper, lmass, umass)` distribution wrapper for
  forecasts with free point masses at the truncation bounds, with closed-form
  `crps` for normal, logistic and (location–scale) Student-t bases and for the
  point-mass exponential, uniform and generalised Pareto forms. As in R, `logs`
  and `dss` do not take the wrapper.
- Sample/ensemble forecasts: `crps` (empirical and kernel-density), `logs`,
  `dss` on vectors; the energy score `es`, variogram score `vs` and
  maximum-mean-discrepancy score `mmds` on multivariate ensembles. The sample
  `crps` (`method = :edf`) and `dss` take optional member weights `w`, matching
  R's `crps_sample` and `dss_sample`. All three multivariate
  scores also take optional member weights `w`, matching R. The pairwise `d × d`
  weight matrix of `vs` is named `w_vs` (as in R); it was briefly exposed as `w`,
  so any early code passing a matrix via `w` must switch to `w_vs`. Unlike R's
  `vs_sample`, which ignores `w_vs` when member weights are given, `vs` honours
  both together.
- Threshold- and outcome-weighted scores (`twcrps`, `owcrps`, `twes`, `owes`,
  `twvs`, `owvs`, `twmmds`, `owmmds`), all with optional member weights `w`:
  the tw\* scores weight the chained ensemble, and in the ow\* scores the
  outcome weights multiply the member weights, as in R. `twvs` and `owvs` also
  take the pairwise `d × d` weight matrix `w_vs`; unlike R, which drops `w_vs`
  whenever member or outcome weights are active, both scores honour it
  alongside `w`.
- Censored and conditional likelihood scores (`clogs`) of Diks et al. (2011).
- Quantile and interval scores (`quantile_score`, `interval_score`), the ranked
  probability score `rps`, and the moment-based `dss_moments` and `ess_moments`
  (error-spread score of Christensen, Moroz and Palmer 2015).
- `quantile_score` over a vector of quantile levels returns the mean pinball loss, the same scalar shape every other score in the package returns. Pass `reduce = identity` for one score per level, or another reduction such as `sum`.
- Smooth weight and chaining functions for the weighted scores, `weight_function(name; mu, sigma)` and `chaining_function(name; mu, sigma)`, covering the six shapes of R's `get_weight_func`: `:norm_cdf`, `:norm_surv`, `:norm_pdf`, `:logis_cdf`, `:logis_surv` and `:logis_pdf`. Each chaining function is the antiderivative of the weight of the same name, and the pairing keeps the threshold-weighted score proper. Length-`d` `mu` and `sigma` give the product weight and the element-wise chaining function of a `d`-dimensional forecast. As in R, a weight built with scalar `mu` and `sigma` is univariate only, a chaining function built with them applies in every dimension, and the logistic shapes take scalar parameters only.
- Every scoring function is checked against R `scoringRules` 1.1.3 in the test
  suite. Problems found in R while porting were reported upstream, and where R
  has fixed one since 1.1.3, as with the variance in the log-logistic DSS, the
  tests check against the fix.
- `dss` returns `NaN` whenever the forecast variance is not finite and
  positive (for example t with `df ≤ 2`, GEV/GPD with `shape ≥ 1/2`,
  log-Laplace with `σ ≥ 1/2`, log-logistic with `β ≤ 2`), matching R.
- `owcrps` returns `NaN` when no ensemble member has positive weight, matching
  R and the multivariate outcome-weighted scores.
- The sample quantile helper behind `quantile_score(dat, y; ...)` and
  `interval_score(dat, y; ...)` mirrors the index fuzz of R's
  `stats::quantile`, so quantile levels whose `n * p` lands just below an
  integer in floating point (e.g. `0.5 * (1 - 0.9)` at `n = 500`) pick the
  same order statistic as R.
- Closed-form CRPS is automatic-differentiation-safe for the Student-t, beta,
  log-logistic, gamma, GEV and Poisson families, whose CDFs route through
  `EpiAwareADTools` AD-safe primitives so gradients propagate dual numbers
  instead of hitting the non-differentiable `beta_inc`/`gamma_inc`. The
  per-backend AD test matrix (ForwardDiff, ReverseDiff, Enzyme, Mooncake)
  exercises real score gradients over these families.

This file tracks notes for major releases and significant milestones; GitHub
Releases (auto-generated from merged PRs) cover every release in between.
