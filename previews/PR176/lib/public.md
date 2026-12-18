# Public API — ScoringRules.jl

    ScoringRules

Proper scoring rules for probabilistic forecasts in Julia.

A port of the R package [`scoringRules`](https://github.com/FK83/scoringRules)
by Alexander I. Jordan, Fabian Krüger, Sebastian Lerch and Sam Allen. See
the package README for attribution and provenance. Distributed under
GPL-2.0-or-later.

Scores follow the *lower-is-better* convention (negative orientation) and are
broadcast-friendly. The three univariate entry points

  * [`crps`](@ref) — continuous ranked probability score
  * [`logs`](@ref) — logarithmic score
  * [`dss`](@ref)  — Dawid–Sebastiani score

dispatch on `Distributions.jl` types for parametric forecasts and on
`AbstractVector`s for simulated (ensemble) forecasts. Multivariate ensemble
forecasts are scored with [`es`](@ref) (energy score), [`vs`](@ref) (variogram
score) and [`mmds`](@ref) (maximum-mean-discrepancy score).

# Examples

```jldoctest
julia> using Distributions, ScoringRules

julia> crps(Normal(0, 1), 0.5)
0.3314035312548559
```

## `BoundaryMass`

    BoundaryMass(dist; lower, upper, lmass, umass)

A continuous forecast distribution `dist` truncated to the interval
`[lower, upper]`, with free point masses `lmass` at `lower` and `umass` at
`upper`; the interior carries the remaining probability `1 - lmass - umass`.
This is the "generalised truncated/censored" distribution of R `scoringRules`:
zero masses recover `truncated(dist; lower, upper)`, and
`lmass = cdf(dist, lower)`, `umass = ccdf(dist, upper)` recover
`censored(dist; lower, upper)`.

`lower` and `upper` default to the support bounds of `dist` (no truncation);
a bound must be finite to carry a nonzero mass. As for
`Distributions.Censored`, `pdf`/`logpdf` at a bound with nonzero mass return
the probability mass itself.

[`crps`](@ref) has closed forms for normal, logistic and (location–scale)
Student-t bases, and for the boundary-mass exponential, uniform and
generalised Pareto forms, as R scoringRules does; other bases throw. As in R,
[`logs`](@ref) and [`dss`](@ref) do not take this wrapper.

# Examples

```jldoctest
julia> using Distributions, ScoringRules

julia> d = BoundaryMass(Normal(0, 1); lower = 0, upper = 2, lmass = 0.1, umass = 0.2);

julia> crps(d, 0.5)
0.2408580216958423
```

## `LogLaplace`

    LogLaplace(μ, σ)

The log-Laplace distribution: `X ~ LogLaplace(μ, σ)` iff `log(X) ~ Laplace(μ, σ)`,
with `μ` the location and `σ > 0` the scale, both on the log scale. Supported on
the positive reals. The mean exists for `σ < 1` and the variance for `σ < 1/2`.
Not part of Distributions.jl; provided here so it flows through
[`crps`](@ref)/[`logs`](@ref)/[`dss`](@ref) dispatch.

## `TwoPieceExponential`

    TwoPieceExponential(location, scale1, scale2)

The two-piece (double / asymmetric) exponential distribution: back-to-back
exponential tails with scale `scale1` below `location` and `scale2` above it.
Not part of Distributions.jl; provided here so it flows through
[`crps`](@ref)/[`logs`](@ref)/[`dss`](@ref) dispatch.

## `TwoPieceNormal`

    TwoPieceNormal(location, scale1, scale2)

The two-piece (split) normal distribution: a normal density with scale `scale1`
below `location` and `scale2` above it, renormalised to a proper density. With
`scale1 == scale2` it reduces to `Normal(location, scale1)`. Not part of
Distributions.jl; provided here so it flows through
[`crps`](@ref)/[`logs`](@ref)/[`dss`](@ref) dispatch.

## `chaining_function`

    chaining_function(name; mu = 0.0, sigma = 1.0)

Build a smooth chaining function for the threshold-weighted scores (`twcrps`,
`twes`, `twvs`, `twmmds`), the counterpart of `get_weight_func(..., weight =
FALSE)` in R scoringRules.

# Arguments

  - `name`: one of `:norm_cdf`, `:norm_surv`, `:norm_pdf`, `:logis_cdf`,
    `:logis_surv`, `:logis_pdf`.

# Keyword Arguments

  - `mu`: location of the weight, a scalar or a length-`d` vector.
  - `sigma`: scale of the weight, strictly positive, a scalar or a length-`d`
    vector.

`name`, `mu` and `sigma` are as in [`weight_function`](@ref), and the function
returned is the antiderivative of the weight of the same name:

| `name`        | chaining function                            |
|:--------------|:---------------------------------------------|
| `:norm_cdf`   | `(z − μ)Φ((z − μ)/σ) + σφ((z − μ)/σ)`         |
| `:norm_surv`  | `z` minus the `:norm_cdf` function           |
| `:norm_pdf`   | `Φ((z − μ)/σ)`                               |
| `:logis_cdf`  | `σ·log(1 + exp((z − μ)/σ))`                  |
| `:logis_surv` | `z − σ·log(1 + exp((z − μ)/σ))`              |
| `:logis_pdf`  | the logistic CDF                             |

Being the antiderivative is what makes the threshold-weighted score a proper
scoring rule for that weight. With length-`d` `mu` and `sigma` the function
applies element-wise to a `d`-dimensional forecast.

# Examples

```jldoctest
julia> using ScoringRules

julia> dat = [-1.6, -0.9, -0.3, 0.0, 0.4, 0.7, 1.1, 1.8];

julia> v = chaining_function(:norm_cdf; mu = 1.0, sigma = 0.5);

julia> twcrps(dat, 0.5; chain_func = v)
0.037098512488276544
```

## `clogs`

    clogs(dat::AbstractVector{<:Real}, y::Real; a=-Inf, b=Inf, bw=nothing, cens=true)

Censored likelihood score (`cens = true`, the default) or conditional
likelihood score (`cens = false`) of an ensemble forecast `dat` at observation
`y`, emphasising the window `(a, b)` (Diks, Panchenko & van Dijk 2011).

Both scores are based on the Gaussian kernel density estimate ``\hat{f}`` of
the ensemble, with its probability mass in the window
``P = \hat{F}(b) - \hat{F}(a)`` and the indicator
``w(y) = \mathbf{1}\{a < y < b\}`` (strict inequalities):

  - censored: ``-\log \hat{f}(y)`` when `y` is inside the window and
    ``-\log(1 - P)`` otherwise, so outcomes outside the window enter only
    through their total probability.
  - conditional: ``-\log\bigl(\hat{f}(y) / P\bigr)`` when `y` is inside
    the window and `0` otherwise.

With the default unbounded window both variants reduce to `logs(dat, y; bw)`.
If `bw` is `nothing`, Silverman's rule-of-thumb bandwidth is used (matching
R's `bw.nrd`).  Lower is better.

# Arguments

  - `dat`: ensemble of simulation draws.
  - `y`: scalar observation.

# Keyword Arguments

  - `a`: lower end of the window (default `-Inf`).
  - `b`: upper end of the window (default `Inf`).
  - `bw`: optional bandwidth; defaults to Silverman's rule-of-thumb.
  - `cens`: `true` for the censored score, `false` for the conditional score.

# Provenance

Ported from `clogs_sample` in R scoringRules (scores_sample_univ_weighted.R;
mixn.cpp; Jordan, Krüger, Lerch, Allen).

# Examples

```jldoctest
julia> using ScoringRules

julia> dat = [-1.6, -0.9, -0.3, 0.0, 0.4, 0.7, 1.1, 1.8];

julia> clogs(dat, 0.5; a = 0.0, b = 1.0)
1.170691325014339
```

## `crps`

    crps(d, y)

Continuous ranked probability score of the forecast distribution `d` at the
observation `y`,

```math
\mathrm{CRPS}(F, y) = \int_{-\infty}^{\infty} \bigl(F(x) - \mathbf{1}\{x \ge y\}\bigr)^2 \, dx .
```

Each family R scoringRules scores has its own closed-form method; see
[Supported distributions](@ref supported-distributions) for the list. Lower is
better.

# Arguments

  - `d`: forecast distribution.
  - `y`: scalar observation.

# Examples

```jldoctest
julia> using Distributions, ScoringRules

julia> crps(Normal(0, 1), 0.5)
0.3314035312548559
```

CRPS of a `MixtureModel` of normal components at observation `y`.

Dispatches on `MixtureModel{Univariate,Continuous,<:Normal}`, extracting
component parameters via `components(d)` and `probs(d)`.

    crps(dat::AbstractVector{<:Real}, y::Real; method=:edf, w=nothing, bw=nothing)

CRPS of an ensemble forecast `dat` (a vector of `m` simulation draws) at
observation `y`.

Three methods are available via `method`:

  - `:edf` (default) — empirical distribution function approximation using the
    quantile decomposition of Laio & Tamea (2007).  Optional finite, non-negative weights
    `w` (length `m`) are normalised to sum to one internally. The `bw`
    argument is ignored for this method, with a warning, as in R.

  - `:fair` — fair (finite-ensemble unbiased) CRPS of Ferro (2014) and
    Krüger et al. (2021):

    ```math
    \mathrm{CRPS}_{\mathrm{fair}} =
      \frac{1}{m} \sum_{i=1}^{m} |x_i - y|
      - \frac{1}{2 m (m - 1)} \sum_{i \neq j} |x_i - x_j|
    ```

    Evaluated in ``O(m \log m)`` via the sorted-gap identity.  Requires at
    least two exchangeable ensemble members (`m >= 2`) and unweighted draws
    (`w = nothing`).  The `bw` argument is ignored with a warning, matching
    `:edf`.

  - `:kde` — Gaussian kernel density estimate with bandwidth `bw`.  If `bw` is
    `nothing`, Silverman's rule-of-thumb is applied (matching R's `bw.nrd`).
    The `w` argument is ignored for this method.

Lower is better.

# Arguments

  - `dat`: ensemble of `m` simulation draws.
  - `y`: scalar observation.

# Keyword Arguments

  - `method`: `:edf` (default), `:fair`, or `:kde`.
  - `w`: optional finite, non-negative weight vector (length `m`) with a positive sum; only used for `:edf` (rejected for `:fair` and ignored with a warning for `:kde`).
  - `bw`: optional bandwidth; only used for `:kde`. Passing it with `:edf` or
    `:fair` warns that it is ignored.

# Provenance

`:edf` and `:kde` are ported from `crps_sample` / `crps_edf` / `crps_kdens` in
R scoringRules (scores_sample_univ.R; mixn.cpp; Jordan, Krüger, Lerch, Allen).
`:fair` extends R scoringRules following Ferro (2014), QJRMS 140, 1917–1923,
and Krüger et al. (2021), Int. Stat. Rev. 89, 274–301.

# Examples

```jldoctest
julia> using ScoringRules

julia> dat = [-1.6, -0.9, -0.3, 0.0, 0.4, 0.7, 1.1, 1.8];

julia> crps(dat, 0.5)
0.29375

julia> crps(dat, 0.5; method = :fair)
0.21071428571428563
```

## `decompose`

    decompose(score, args...)

The score `score(args...)` split into named parts that sum to it, as a
`NamedTuple`: `sum(decompose(score, args...))` equals `score(args...)`, up
to rounding. Pass the scoring function itself as `score`, followed by the
arguments it takes.

The interval and weighted interval scores split into
`(; dispersion, overprediction, underprediction)`, the names R `scoringutils`
uses: the width of the forecast, the penalty for an observation below it (the
forecast was too high) and the penalty for an observation above it (the
forecast was too low). Methods exist for
- [`interval_score`](@ref): `decompose(interval_score, lower, upper, y, level)`;
- [`wis`](@ref): `decompose(wis, lower, upper, median, y, levels)` and
  `decompose(wis, q_levels, q_forecasts, y)`.

A score with no split here, such as [`crps`](@ref), throws a `MethodError`.

# Examples

```jldoctest
julia> using ScoringRules

julia> c = decompose(wis, [4.0, 2.0], [6.5, 8.0], 5.0, 9.0, [0.5, 0.8]);

julia> sum(c) ≈ wis([4.0, 2.0], [6.5, 8.0], 5.0, 9.0, [0.5, 0.8])
true
```

    decompose(interval_score, lower, upper, y, level)

The interval score `interval_score(lower, upper, y, level)` split into the
width of the interval and the penalties for an observation outside it.

# Arguments
As for [`interval_score(lower, upper, y, level)`](@ref interval_score).

# Returns
A `NamedTuple` `(; dispersion, overprediction, underprediction)` whose
entries sum to the interval score:
- `dispersion`      — the width `upper - lower`.
- `overprediction`  — `(2 / (1-level)) * (lower - y)` when `y < lower`, else 0:
                      the forecast was too high.
- `underprediction` — `(2 / (1-level)) * (y - upper)` when `y > upper`, else 0:
                      the forecast was too low.

The names follow R `scoringutils`. Its `interval_score` with
`weigh = FALSE` gives the same values; with the default `weigh = TRUE` it
multiplies each of them by `(1-level)/2`.

# Examples

```jldoctest
julia> using ScoringRules

julia> decompose(interval_score, -1.64, 1.64, 2.5, 0.9)
(dispersion = 3.28, overprediction = 0.0, underprediction = 17.200000000000006)
```

    decompose(wis, lower, upper, median, y, levels)
    decompose(wis, q_levels, q_forecasts, y)

The weighted interval score [`wis`](@ref) split into the weighted widths of
the intervals and the penalties for an observation outside them.

# Arguments
As for [`wis`](@ref).

# Returns
A `NamedTuple` `(; dispersion, overprediction, underprediction)` whose
entries sum to the score:
- `dispersion`      — the `decompose(interval_score, ...)` dispersions,
                      each weighted by (1-level)/2, summed and divided by
                      K + 1/2 for K intervals. The median has no width.
- `overprediction`  — the overprediction penalties weighted and divided in
                      the same way, with `max(median - y, 0)` added at
                      weight 1/2: the forecast was too high.
- `underprediction` — likewise for the underprediction penalties, with
                      `max(y - median, 0)` at weight 1/2: the forecast was
                      too low.

These are the `dispersion`, `overprediction` and `underprediction` that R
`scoringutils::wis` returns with `separate_results = TRUE`.

# Examples

```jldoctest
julia> using ScoringRules

julia> decompose(wis, [4.0, 2.0], [6.5, 8.0], 5.0, 9.0, [0.5, 0.8])
(dispersion = 0.48999999999999994, overprediction = 0.0, underprediction = 2.2)
```

## `dss`

    dss(d, y)

Dawid–Sebastiani score of the forecast distribution `d` at the observation `y`,

```math
\mathrm{DSS}(F, y) = \frac{(y - \mu_F)^2}{\sigma_F^2} + \log \sigma_F^2,
```

where ``\mu_F`` and ``\sigma_F^2`` are the mean and variance of `d`. Only the
first two moments of the forecast enter. Lower is better.

Returns `NaN` when the forecast variance is not finite and positive (for
example a Student-t with `df ≤ 2`, a GEV/GPD with `shape ≥ 1/2`, a
[`LogLaplace`](@ref) with `σ ≥ 1/2` or a log-logistic with `β ≤ 2`), matching
the `dss_*` functions in R scoringRules.

# Arguments

  - `d`: forecast distribution, from a family R scoringRules has a `dss_*`
    function for: normal, Student-t (location-scale), logistic, Laplace,
    [`LogLaplace`](@ref), exponential, gamma, beta (also on an interval),
    uniform, log-normal, log-logistic, GEV, GPD, a mixture of normals, Poisson
    and negative binomial.
  - `y`: scalar observation.

# Examples

```jldoctest
julia> using Distributions, ScoringRules

julia> dss(Normal(0, 1), 0.5)
0.25
```

    dss(dat::AbstractVector{<:Real}, y::Real; w=nothing)

Dawid–Sebastiani score of an ensemble forecast `dat` (a vector of `m`
simulation draws) at observation `y`:

```math
\mathrm{DSS} = \frac{(y - \bar{x})^2}{s^2} + \log s^2
```

where ``\bar{x}`` is the sample mean and ``s^2 = \tfrac{1}{n}\sum_i(x_i - \bar{x})^2``
is the **population** variance (R uses `mean(dat^2) - mean(dat)^2`, i.e. the
biased estimator). Optional finite, non-negative member weights `w` (length `m`) are
normalised to sum to one internally and replace the mean and variance with
their weighted versions. Lower is better.

# Arguments

  - `dat`: ensemble of `m` simulation draws.
  - `y`: scalar observation.

# Keyword Arguments

  - `w`: optional finite, non-negative member weight vector (length `m`) with a positive sum.

# Provenance

Ported from `dss_sample` / `dss_edf` in R scoringRules (scores_sample_univ.R;
Jordan, Krüger, Lerch, Allen), including the member-weight handling of
`dss_edf`.

# Examples

```jldoctest
julia> using ScoringRules

julia> dat = [-1.6, -0.9, -0.3, 0.0, 0.4, 0.7, 1.1, 1.8];

julia> dss(dat, 0.5)
0.16335148021272383
```

## `dss_moments`

    dss_moments(y, mean, var)

Dawid–Sebastiani score from a moment forecast given directly as its `mean` and
`var`iance, without constructing a distribution. Since the DSS depends on the
forecast only through its first two moments, this equals `dss(d, y)` for any `d`
with that mean and variance. This is the moment-based forecast input mode. Lower
is better.

# Arguments

  - `y`: scalar observation.
  - `mean`: forecast mean.
  - `var`: forecast variance.

# Examples

```jldoctest
julia> using ScoringRules

julia> dss_moments(0.5, 0.0, 1.0)
0.25
```

## `es`

    es(X, y; method=:edf, w=nothing)

Energy score of the ensemble forecast `X` (a `d × m` matrix, each column one
member) at the `d`-dimensional observation `y`.

Two methods are available via `method`:

  - `:edf` (default) — empirical energy score:

    ```math
    \mathrm{ES} = \sum_i w_i \|X_i - y\| - \tfrac{1}{2} \sum_{i,j} w_i w_j \|X_i - X_j\|
    ```

    Optional per-member weights `w` (length `m`) are normalised to sum to one
    internally; if `w` is `nothing`, uniform weights `1 / m` are used.

  - `:fair` — fair (finite-ensemble unbiased) energy score of Ferro (2014):

    ```math
    \mathrm{ES}_{\mathrm{fair}} =
      \frac{1}{m} \sum_{i=1}^{m} \|X_i - y\|
      - \frac{1}{2 m (m - 1)} \sum_{i \neq j} \|X_i - X_j\|
    ```

    Requires at least two exchangeable ensemble members (`m >= 2`) and
    unweighted draws (`w = nothing`).

Lower is better.

# Provenance

`:edf` is ported from `es_sample` in R scoringRules (scores_sample_multiv.R;
procs_es.cpp; Jordan, Krüger, Lerch, Allen); Gneiting et al. (2008), TEST 17,
211–235. `:fair` extends R scoringRules following Ferro (2014), QJRMS 140,
1917–1923.

# Examples

```jldoctest
julia> using ScoringRules

julia> X = [-1.2 -0.5 0.1 0.6 1.3; -0.8 0.2 -0.3 0.9 1.1];

julia> y = [0.0, 0.0];

julia> es(X, y)
0.36836622433718713

julia> es(X, y; method = :fair)
0.20637934161409788
```

## `ess_moments`

    ess_moments(y, mean, var, skew)

Error-spread score (Christensen, Moroz and Palmer 2015) from a moment forecast
given directly as its `mean`, `var`iance and `skew`ness,

```math
\mathrm{ESS}(y) = \bigl(\sigma^2 - (\mu - y)^2 - (\mu - y)\,\sigma\,\gamma\bigr)^2,
```

where ``\mu``, ``\sigma^2`` and ``\gamma`` are the forecast mean, variance
and skewness. The score assesses whether the spread and skewness of an ensemble
forecast are consistent with its error. This is the moment-based forecast input
mode. Lower is better.

# Arguments

  - `y`: scalar observation.
  - `mean`: forecast mean.
  - `var`: forecast variance; must be non-negative (a negative value throws a
    `DomainError`, where R returns `NaN` with a warning).
  - `skew`: forecast skewness.

# Examples

```jldoctest
julia> using ScoringRules

julia> ess_moments(0.5, 0.0, 1.0, 0.5)
1.0
```

## `interval_score`

    interval_score(lower, upper, y, level)

Interval score (Gneiting & Raftery 2007) for a central prediction interval at
nominal coverage `level` (e.g. `level = 0.8` for an 80 % interval), with
lower endpoint `lower`, upper endpoint `upper`, and observation `y`.

# Arguments
- `lower` — lower quantile forecast (the α₁ = (1-level)/2 quantile).
- `upper` — upper quantile forecast (the α₂ = 1 - (1-level)/2 quantile).
- `y`     — scalar observation.
- `level` — nominal coverage, `0 < level < 1`.

# Returns
A scalar `Float64` score.

The score is

    IS = (upper - lower)
           + (2 / (1-level)) * (lower - y) * 1{y < lower}
           + (2 / (1-level)) * (y - upper) * 1{y > upper}

This convention uses *coverage* (not alpha = 1 - coverage), matching
`ints_quantiles` in `scores_quantiles.R`.  Lower values indicate better
forecasts.

# Examples

```jldoctest
julia> using ScoringRules

julia> interval_score(-1.64, 1.64, 0.5, 0.9)
3.2800000000000007
```

    interval_score(dat, y; level, type=7)

Interval score estimated from an ensemble `dat`, at nominal coverage `level`.
The α₁ and α₂ quantiles are computed from `dat` with interpolation type `type`
(default 7, matching R), then `interval_score(lower, upper, y, level)` is
called.  Mirrors `ints_sample` in `scores_quantiles.R`.

# Arguments
- `dat`   — `AbstractVector` of ensemble draws.
- `y`     — scalar observation.
- `level` — nominal coverage, `0 < level < 1`.
- `type`  — quantile interpolation type (1–9); default 7.

# Returns
A scalar `Float64` score.

# Examples

```jldoctest
julia> using ScoringRules

julia> dat = [-1.6, -0.9, -0.3, 0.0, 0.4, 0.7, 1.1, 1.8];

julia> interval_score(dat, 0.5; level = 0.9)
2.910000000000001
```

## `logs`

    logs(d, y)

Logarithmic score of the forecast distribution `d` at the observation `y`,
equal to the negative log-likelihood `-logpdf(d, y)` (or `-logpmf` for discrete
`d`). Lower is better.

# Arguments

  - `d`: forecast distribution, from a family R scoringRules has a `logs_*`
    function for: normal, Student-t (location-scale), logistic and their
    truncations, Laplace, [`LogLaplace`](@ref), exponential (also shifted),
    gamma, beta (also on an interval), uniform, log-normal, log-logistic, GEV, GPD, [`TwoPieceNormal`](@ref),
    [`TwoPieceExponential`](@ref), a mixture of normals, Poisson, negative
    binomial, binomial and hypergeometric.
  - `y`: scalar observation.

# Examples

```jldoctest
julia> using Distributions, ScoringRules

julia> logs(Normal(0, 1), 0.5)
1.0439385332046727
```

    logs(dat::AbstractVector{<:Real}, y::Real; bw=nothing)

Logarithmic score of an ensemble forecast `dat` (a vector of `m` simulation
draws) at observation `y` using Gaussian kernel density estimation.

If `bw` is `nothing`, Silverman's rule-of-thumb bandwidth is used (matching
R's `bw.nrd`).  Lower is better.

# Arguments

  - `dat`: ensemble of `m` simulation draws.
  - `y`: scalar observation.

# Keyword Arguments

  - `bw`: optional bandwidth; defaults to Silverman's rule-of-thumb.

# Provenance

Ported from `logs_sample` / `lsmixnC` in R scoringRules (scores_sample_univ.R;
mixn.cpp; Jordan, Krüger, Lerch, Allen).

# Examples

```jldoctest
julia> using ScoringRules

julia> dat = [-1.6, -0.9, -0.3, 0.0, 0.4, 0.7, 1.1, 1.8];

julia> logs(dat, 0.5)
1.170691325014339
```

## `mmds`

    mmds(X, y; w=nothing)

Maximum-mean-discrepancy score (Gaussian kernel with σ = 1) of the ensemble
forecast `X` (a `d × m` matrix) at the `d`-dimensional observation `y`:

```math
\mathrm{MMDS} = \tfrac{1}{2} \sum_{i,j} w_i w_j k(X_i, X_j) - \sum_i w_i k(X_i, y),
\quad k(x,z) = \exp(-\tfrac{1}{2}\|x-z\|^2)
```

Optional per-member weights `w` (length `m`); they are normalised to sum to one
internally. If `w` is `nothing`, uniform weights are used. Lower is better.

# Provenance

Ported from `mmds_sample` in R scoringRules (scores_sample_multiv.R; procs_es.cpp;
Jordan, Krüger, Lerch, Allen). Gneiting & Raftery (2007), JASA 102, 359–378;
Gretton et al. (2012), JMLR 13, 723–773.

# Examples

```jldoctest
julia> using ScoringRules

julia> X = [-1.2 -0.5 0.1 0.6 1.3; -0.8 0.2 -0.3 0.9 1.1];

julia> y = [0.0, 0.0];

julia> mmds(X, y)
-0.34892944329697456
```

## `owcrps`

    owcrps(dat, y; a=-Inf, b=Inf, weight_func=nothing, w=nothing)

Outcome-weighted CRPS of the ensemble `dat` at observation `y`, emphasising
outcomes in the interval (a, b).

Each ensemble member xᵢ receives weight w(xᵢ) = 1{a < xᵢ < b}; the
observation gets weight w(y) = 1{a < y < b}.  The weighted EDF-CRPS
(normalised by the sum of member weights) is then multiplied by w(y).
Optional member weights `w` multiply the outcome weights, as in R.

Alternatively, supply a custom vectorised `weight_func` (takes a `Real`,
returns a non-negative `Real`); supplying `weight_func` ignores `a` and `b`.

Returns `NaN` when all combined weights are zero (no member in the region).
Lower is better.

# Arguments

  - `dat`: ensemble of simulation draws.
  - `y`: scalar observation.

# Keyword Arguments

  - `a`: lower threshold (default `-Inf`).
  - `b`: upper threshold (default `Inf`).
  - `weight_func`: custom weight function; overrides `a` and `b` when supplied.
  - `w`: optional non-negative member weights (length `m`); multiplied with the
    outcome weights.

# Provenance

Ported from `owcrps_sample` in R scoringRules (scores_sample_univ_weighted.R;
Allen 2024, JSS 110(8)).

# Examples

```jldoctest
julia> using ScoringRules

julia> dat = [-1.6, -0.9, -0.3, 0.0, 0.4, 0.7, 1.1, 1.8];

julia> owcrps(dat, 0.5; a = 0.0, b = 1.0)
0.07499999999999998
```

## `owes`

    owes(X, y; a=-Inf, b=Inf, weight_func=nothing, w=nothing)

Outcome-weighted energy score of the ensemble `X` (a `d × m` matrix) at the
`d`-dimensional observation `y`.

Each column Xᵢ of `X` receives weight w(Xᵢ) where the default weight function
is w(z) = 1{∀k: a[k] < z[k] < b[k]}.  The observation weight is w(y).  The
energy score is computed with the normalised column weights and then multiplied
by w(y).  Optional member weights `w` (length `m`) multiply the outcome
weights, as in R.

Returns `NaN` when all combined weights are zero.  A custom `weight_func`
(takes a length-`d` vector, returns a non-negative scalar) overrides `a` and
`b`.  Lower is better.

# Provenance

Ported from `owes_sample` in R scoringRules (scores_sample_multiv_weighted.R;
Allen 2024, JSS 110(8)).

# Examples

```jldoctest
julia> using ScoringRules

julia> X = [-1.2 -0.5 0.1 0.6 1.3; -0.8 0.2 -0.3 0.9 1.1];

julia> y = [0.0, 0.0];

julia> owes(X, y; a = -1.0, b = 1.0)
0.26937371549747335
```

## `owmmds`

    owmmds(X, y; a=-Inf, b=Inf, weight_func=nothing, w=nothing)

Outcome-weighted MMD score (Gaussian kernel, σ = 1) of the ensemble `X` (a
`d × m` matrix) at the `d`-dimensional observation `y`.

The MMD score is computed using the normalised per-column weights w(Xᵢ), then
multiplied by w(y).  Optional member weights `w` (length `m`) multiply the
outcome weights, as in R.  Returns `NaN` when all combined weights are zero.
See `owes` for conventions on `a`, `b`, and `weight_func`.  Lower is better.

# Provenance

Ported from `owmmds_sample` in R scoringRules (scores_sample_multiv_weighted.R;
Allen 2024, JSS 110(8)).

# Examples

```jldoctest
julia> using ScoringRules

julia> X = [-1.2 -0.5 0.1 0.6 1.3; -0.8 0.2 -0.3 0.9 1.1];

julia> y = [0.0, 0.0];

julia> owmmds(X, y; a = -1.0, b = 1.0)
-0.447330785968866
```

## `owvs`

    owvs(X, y; p=0.5, a=-Inf, b=Inf, weight_func=nothing, w=nothing, w_vs=nothing)

Outcome-weighted variogram score of order `p` of the ensemble `X` (a `d × m`
matrix) at the `d`-dimensional observation `y`.

The variogram score is computed using the normalised per-column weights w(Xᵢ),
then multiplied by w(y).  Optional member weights `w` (length `m`) multiply
the outcome weights, as in R, and `w_vs` is an optional `d × d` non-negative
symmetric pairwise weight matrix (see `vs`).  R's `owvs_sample` accepts `w_vs`
but the outcome weights make it unreachable there; here it weights the
variogram pairs as intended.  Returns `NaN` when all combined weights are
zero.  See `owes` for conventions on `a`, `b`, and `weight_func`.  Lower is
better.

# Provenance

Ported from `owvs_sample` in R scoringRules (scores_sample_multiv_weighted.R;
Allen 2024, JSS 110(8)).

# Examples

```jldoctest
julia> using ScoringRules

julia> X = [-1.2 -0.5 0.1 0.6 1.3; -0.8 0.2 -0.3 0.9 1.1];

julia> y = [0.0, 0.0];

julia> owvs(X, y; a = -1.0, b = 1.0)
0.9039191080987902
```

## `pit`

    pit(d, y; randomise = false, rng = Random.default_rng())
    pit(dat, y; randomise = false, rng = Random.default_rng())
    pit(q_levels, q_forecasts, y; randomise = false, rng = Random.default_rng())

Probability integral transform of a distribution `d`, sample `dat` or quantile
forecast at the observation `y`.

Returns the tuple `(lower, upper)`. With `randomise = true` returns a single
value drawn uniformly from that range using `rng`.

  - Distribution: for a discrete `d` the range is the CDF just below `y` to
    `cdf(d, y)`, collapsing to a point when `y` is not an atom of `d`. A censored
    continuous `d` also has atoms at its bounds.
  - Sample: the share of members below `y` and the share at or below `y`.
  - Quantile forecast: the largest level whose quantile is below `y` (0 if
    none) and the smallest level whose quantile is at least `y` (1 if none).

# Arguments

  - `d`: a univariate distribution from `Distributions.jl`.
  - `dat`: a vector of samples.
  - `q_levels`, `q_forecasts`: quantile levels in (0, 1) and the quantiles at those levels.
  - `y`: the observation.
  - `randomise`: return one value drawn uniformly from the range instead of the range itself.
  - `rng`: random number generator used when `randomise = true`.

# Examples

```jldoctest
julia> using Distributions, ScoringRules

julia> pit(Normal(0, 1), 0.0)
(0.5, 0.5)

julia> round.(pit(Poisson(2), 2); digits = 4)
(0.406, 0.6767)

julia> pit([1.0, 2.0, 2.0, 3.0], 2.0)
(0.25, 0.75)

julia> pit([0.25, 0.5, 0.75], [1.0, 2.0, 3.0], 2.5)
(0.5, 0.75)
```

## `quantile_score`

    quantile_score(q_levels, q_forecasts, y; reduce = mean)

Quantile score (pinball loss) for a vector of quantile levels and the
corresponding quantile forecasts, evaluated at observation `y`.

# Arguments
- `q_levels`    — `AbstractVector` of quantile levels α ∈ (0, 1).
- `q_forecasts` — `AbstractVector` of the corresponding quantile forecast
                  values; must have the same length as `q_levels`.
- `y`           — scalar observation.

# Keywords
- `reduce` — function applied to the per-level scores. Under the default
             `mean` the result is the mean pinball loss. Pass `identity` for
             the per-level vector, or another reduction such as `sum`.

# Returns
`reduce` applied to the per-level scores: a scalar under the default `mean`,
and a `Vector{Float64}` with one entry per element of `q_levels` under
`identity`.

The score at level α with forecast q and observation y is

    score_α = ((y < q) - α) * (q - y)

which equals `(1 - α)(q - y)` when `y < q` and `α(y - q)` when `y ≥ q`
(Koenker & Bassett 1978).  Lower values indicate better forecasts.

# Examples

```jldoctest
julia> using ScoringRules

julia> levels = [0.1, 0.5, 0.9];

julia> q = [-1.28, 0.0, 1.28];

julia> quantile_score(levels, q, 1.0)
0.252

julia> quantile_score(levels, q, 1.0; reduce = identity)
3-element Vector{Float64}:
 0.22800000000000004
 0.5
 0.027999999999999997
```

    quantile_score(dat, y; alpha, type=7)

Quantile score for a single quantile level `alpha`, where the quantile is
estimated from an ensemble `dat`.  Mirrors `qs_sample` in
`scores_quantiles.R`.

# Arguments
- `dat`  — `AbstractVector` of ensemble draws.
- `y`    — scalar observation.
- `alpha` — quantile level α ∈ (0, 1).
- `type`  — quantile interpolation type (1–9), passed to `quantile`;
            default 7 matches R's default.

# Returns
A scalar `Float64` score.

The empirical α-quantile `q̂` is computed from `dat`, and the score is

    score = ((y < q̂) - α) * (q̂ - y)

# Examples

```jldoctest
julia> using ScoringRules

julia> dat = [-1.6, -0.9, -0.3, 0.0, 0.4, 0.7, 1.1, 1.8];

julia> quantile_score(dat, 0.5; alpha = 0.9)
0.08099999999999999
```

## `rps`

    rps(p, y; tol = max(eps(eltype(p)), eps(Float64)))

Ranked Probability Score (RPS; Epstein 1969) for a categorical / ordinal
forecast.

# Arguments
- `p` — `AbstractVector` of forecast probabilities over K ≥ 2 ordered outcome
        categories.  Must be non-negative and sum to 1.
- `y` — observed outcome category as an `Integer` in `{1, …, K}`, where
        `y = 1` is the smallest and `y = K` is the largest category.
- `tol` — how far the sum of `p` may lie from 1, as in R's `rps_probs`;
        by default one `eps` of `Float64`, as in R, or the element type's own
        `eps` where that is larger, as for `Float32`.
        Negative probabilities, a sum further from 1 and fewer than two
        categories throw an `ArgumentError`, as R stops on them.

# Returns
A scalar `Float64` score.  Lower values indicate better forecasts.

The RPS is defined as

    RPS = Σ_{k=1}^{K} (P_k - 1{y ≤ k})²

where `P_k = Σ_{j=1}^{k} p_j` is the cumulative forecast probability through
category k.  This sums K Brier scores across all category boundaries,
reflecting the ordinal structure of the outcome.

The convention matches `rps_probs` in `rps.R` (Jordan, Krüger, Lerch, Allen):
outcome `y` is 1-indexed and the sum runs over all K categories (the last term
is always zero when probabilities sum to 1, but is retained for consistency
with the R source).

# Examples

```jldoctest
julia> using ScoringRules

julia> p = [0.3, 0.2, 0.5];

julia> rps(p, 2)
0.33999999999999997
```

## `twcrps`

    twcrps(dat, y; a=-Inf, b=Inf, chain_func=nothing, w=nothing)

Threshold-weighted CRPS of the ensemble `dat` (a vector of m simulation draws)
at observation `y`, emphasising outcomes in the interval (a, b).

The chaining function `v(z) = clamp(z, a, b)` is applied to both `y` and
every ensemble member; the standard EDF-based CRPS of the transformed forecast
is returned.  Alternatively, supply a custom vectorised `chain_func` (takes a
`Real`, returns a `Real`); supplying `chain_func` ignores `a` and `b`.

Lower is better.

# Arguments

  - `dat`: ensemble of simulation draws.
  - `y`: scalar observation.

# Keyword Arguments

  - `a`: lower threshold (default `-Inf`).
  - `b`: upper threshold (default `Inf`).
  - `chain_func`: custom chaining function; overrides `a` and `b` when supplied.
  - `w`: optional non-negative member weights (length `m`); normalised to sum
    to one internally.

# Provenance

Ported from `twcrps_sample` in R scoringRules (scores_sample_univ_weighted.R;
Allen 2024, JSS 110(8)).

# Examples

```jldoctest
julia> using ScoringRules

julia> dat = [-1.6, -0.9, -0.3, 0.0, 0.4, 0.7, 1.1, 1.8];

julia> twcrps(dat, 0.5; a = 0.0, b = 1.0)
0.1859375
```

## `twes`

    twes(X, y; a=-Inf, b=Inf, chain_func=nothing, w=nothing)

Threshold-weighted energy score of the ensemble `X` (a `d × m` matrix, each
column one member) at the `d`-dimensional observation `y`.

The chaining function `v(z) = clamp.(z, a, b)` (element-wise) is applied to
`y` and every column of `X`; the standard energy score of the transformed
forecast is returned.  `a` and `b` may be scalars (broadcast to all dimensions)
or length-`d` vectors.  A custom `chain_func` (takes a length-`d` vector,
returns a length-`d` vector) overrides `a` and `b`.  Optional member weights
`w` (length `m`) are normalised to sum to one internally.

Lower is better.

# Provenance

Ported from `twes_sample` in R scoringRules (scores_sample_multiv_weighted.R;
Allen 2024, JSS 110(8)).

# Examples

```jldoctest
julia> using ScoringRules

julia> X = [-1.2 -0.5 0.1 0.6 1.3; -0.8 0.2 -0.3 0.9 1.1];

julia> y = [0.0, 0.0];

julia> twes(X, y; a = -1.0, b = 1.0)
0.34905353813435014
```

## `twmmds`

    twmmds(X, y; a=-Inf, b=Inf, chain_func=nothing, w=nothing)

Threshold-weighted MMD score (Gaussian kernel, σ = 1) of the ensemble `X` (a
`d × m` matrix) at the `d`-dimensional observation `y`.

The chaining function is applied to `y` and each column of `X`; the standard
MMD score is evaluated on the transformed forecast.  Optional member weights
`w` (length `m`) are normalised to sum to one internally.  See `twes` for
conventions on `a`, `b`, and `chain_func`.  Lower is better.

# Provenance

Ported from `twmmds_sample` in R scoringRules (scores_sample_multiv_weighted.R;
Allen 2024, JSS 110(8)).

# Examples

```jldoctest
julia> using ScoringRules

julia> X = [-1.2 -0.5 0.1 0.6 1.3; -0.8 0.2 -0.3 0.9 1.1];

julia> y = [0.0, 0.0];

julia> twmmds(X, y; a = -1.0, b = 1.0)
-0.37055941021267585
```

## `twvs`

    twvs(X, y; p=0.5, a=-Inf, b=Inf, chain_func=nothing, w=nothing, w_vs=nothing)

Threshold-weighted variogram score of order `p` of the ensemble `X` (a
`d × m` matrix) at the `d`-dimensional observation `y`.

The chaining function is applied to `y` and each column of `X`; the standard
variogram score is then evaluated on the transformed forecast.  Optional
member weights `w` (length `m`) are normalised to sum to one internally, and
`w_vs` is an optional `d × d` non-negative symmetric pairwise weight matrix
(see `vs`).  R's `twvs_sample` silently ignores `w_vs` when `w` is given; here
both are honoured together.  See `twes` for the conventions on `a`, `b`, and
`chain_func`.  Lower is better.

# Provenance

Ported from `twvs_sample` in R scoringRules (scores_sample_multiv_weighted.R;
Allen 2024, JSS 110(8)).

# Examples

```jldoctest
julia> using ScoringRules

julia> X = [-1.2 -0.5 0.1 0.6 1.3; -0.8 0.2 -0.3 0.9 1.1];

julia> y = [0.0, 0.0];

julia> twvs(X, y; a = -1.0, b = 1.0)
0.4857240669844175
```

## `vs`

    vs(X, y; p=0.5, w=nothing, w_vs=nothing)

Variogram score of order `p` of the ensemble forecast `X` (a `d × m` matrix)
at the `d`-dimensional observation `y`:

```math
\mathrm{VS}_p = \sum_{k,l} w_{kl}
  \bigl(|y_k - y_l|^p - \overline{|X_{k,\cdot} - X_{l,\cdot}|^p}\bigr)^2
```

`w` is an optional per-member weight vector (length `m`, as in `es`); it is
normalised to sum to one internally. `w_vs` is an optional `d × d` non-negative
symmetric pairwise weight matrix (R's `w_vs`; defaults to all ones). When `w`
is supplied the score uses the weighted-ensemble form of the variogram kernel.
R's `vs_sample` silently ignores `w_vs` when `w` is given; here both are
honoured together. Lower is better.

# Provenance

Ported from `vs_sample` in R scoringRules (scores_sample_multiv.R; procs_es.cpp;
Jordan, Krüger, Lerch, Allen). Scheuerer & Hamill (2015), MWR 143, 1321–1334.

# Examples

```jldoctest
julia> using ScoringRules

julia> X = [-1.2 -0.5 0.1 0.6 1.3; -0.8 0.2 -0.3 0.9 1.1];

julia> y = [0.0, 0.0];

julia> vs(X, y)
0.7670685687766272
```

## `weight_function`

    weight_function(name; mu = 0.0, sigma = 1.0)

Build a smooth weight function for the outcome-weighted scores (`owcrps`,
`owes`, `owvs`, `owmmds`), the counterpart of `get_weight_func(..., weight =
TRUE)` in R scoringRules.

# Arguments

  - `name`: one of `:norm_cdf`, `:norm_surv`, `:norm_pdf`, `:logis_cdf`,
    `:logis_surv`, `:logis_pdf`.

# Keyword Arguments

  - `mu`: location of the weight, a scalar or a length-`d` vector.
  - `sigma`: scale of the weight, strictly positive, a scalar or a length-`d`
    vector.

`name` selects the shape, with `mu` and `sigma` its location and scale:

| `name`        | weight                                     |
|:--------------|:-------------------------------------------|
| `:norm_cdf`   | `Φ((z − μ)/σ)`, emphasising larger outcomes |
| `:norm_surv`  | `1 − Φ((z − μ)/σ)`, emphasising smaller ones |
| `:norm_pdf`   | `φ((z − μ)/σ)/σ`, emphasising outcomes near `μ` |
| `:logis_cdf`  | the logistic CDF                            |
| `:logis_surv` | the logistic survival function              |
| `:logis_pdf`  | the logistic density                        |

Pass length-`d` vectors for `mu` and `sigma`, of equal length, to weight a
`d`-dimensional forecast; the weight is then the product over dimensions. As in
R, a weight built with scalar `mu` and `sigma` is univariate only, and the
logistic shapes take scalar parameters only.

The paired [`chaining_function`](@ref) gives the chaining function the
threshold-weighted scores need for the same weight.

# Examples

```jldoctest
julia> using ScoringRules

julia> dat = [-1.6, -0.9, -0.3, 0.0, 0.4, 0.7, 1.1, 1.8];

julia> w = weight_function(:norm_cdf; mu = 1.0, sigma = 0.5);

julia> owcrps(dat, 0.5; weight_func = w)
0.09280520955407676
```

## `wis`

    wis(lower, upper, median, y, levels)
    wis(q_levels, q_forecasts, y)

Weighted interval score (Bracher et al. 2021) of a forecast given as a median
and ``K`` central prediction intervals, evaluated at observation `y`.

The score is

    WIS = (|y - median| / 2 + Σₖ (αₖ/2) * ISₖ) / (K + 1/2)

where `ISₖ = interval_score(lower[k], upper[k], y, levels[k])` and
`αₖ = 1 - levels[k]`. With these weights the WIS equals twice the mean
[`quantile_score`](@ref) over the ``2K + 1`` quantile levels, and approximates
the CRPS as the number of intervals grows. Lower values indicate better
forecasts.

# Arguments
- `lower`, `upper` — `AbstractVector`s of interval bounds, one entry per
                     interval.
- `median`         — scalar median forecast.
- `y`              — scalar observation.
- `levels`         — `AbstractVector` of nominal coverages, each in (0, 1), as
                     for [`interval_score`](@ref) (`0.8` for an 80 % interval).
                     Pass an empty vector to score the median alone.

In the second form the forecast is a set of quantiles, as for
[`quantile_score`](@ref):
- `q_levels`    — `AbstractVector` of quantile levels in (0, 1), in any order.
                  They must include 0.5, and every other level α must come
                  with 1 - α; the pair forms the interval at coverage 1 - 2α.
- `q_forecasts` — the quantile forecasts, one per level.

# Returns
A scalar score. [`decompose(wis, ...)`](@ref decompose) returns its split
into dispersion, overprediction and underprediction.

R `scoringutils::wis` with its defaults (`weigh = TRUE`,
`count_median_twice = FALSE`) gives the same values. The R package
`scoringRules` has no weighted interval score.

# Examples

```jldoctest
julia> using ScoringRules

julia> wis([4.0, 2.0], [6.5, 8.0], 5.0, 9.0, [0.5, 0.8])
2.69

julia> wis([0.1, 0.25, 0.5, 0.75, 0.9], [2.0, 4.0, 5.0, 6.5, 8.0], 9.0)
2.69
```
