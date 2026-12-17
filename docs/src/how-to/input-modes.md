# [Forecast input modes](@id input-modes)

ScoringRules.jl accepts four kinds of forecast input. The same scoring
function names (`crps`, `logs`, `dss`) dispatch on the type of the first
argument, so you rarely need to think about which method you are calling.

## Parametric forecasts (Distributions.jl)

Pass a distribution from
[Distributions.jl](https://github.com/JuliaStats/Distributions.jl) as the
first argument. Each family R scoringRules scores has a closed form; see
[Supported distributions](@ref supported-distributions) for which families
each score takes.

```@example modes
using ScoringRules, Distributions

crps(Normal(1.0, 2.0), 0.5)
```

```@example modes
crps(Gamma(2.0, 1.5), 3.0)
```

```@example modes
logs(LogNormal(0.0, 0.5), 1.2)
```

```@example modes
dss(TDist(5.0), 1.0)
```

Truncated and censored variants from Distributions.jl are also supported:

```@example modes
d_trunc = truncated(Normal(0.0, 1.0); lower=0.0)
crps(d_trunc, 0.7)
```

```@example modes
d_cens = Distributions.censored(Normal(0.0, 1.0); lower=0.0)
crps(d_cens, 0.7)
```

## Ensemble / sample forecasts

When a parametric form is not available, pass a vector of draws.
The CRPS is computed via the empirical distribution function (EDF) approximation by default (`method = :edf`).
An unbiased finite-ensemble variant is available via `method = :fair` (Ferro 2014; requires at least two unweighted draws), and a kernel density estimate is available via `method = :kde`.
Its bandwidth `bw` defaults to Silverman's rule of thumb; passing `bw` to `:edf` or `:fair` warns that it is ignored, matching R's behaviour for `:edf`.

```@example modes
draws = randn(1000)

crps(draws, 0.5)
```

```@example modes
crps(draws, 0.5; method = :fair)  # finite-ensemble unbiased CRPS (Ferro 2014)
```

```@example modes
crps(draws, 0.5; method = :kde)   # Gaussian KDE with Silverman bandwidth
```

```@example modes
logs(draws, 0.5)   # always uses KDE
```

```@example modes
dss(draws, 0.5)    # uses sample mean and population variance
```

### Weighted ensemble members

Importance weights can be passed to `crps` (EDF method) and `dss`:

```@example modes
w = abs.(randn(1000)) .+ 0.01   # arbitrary positive weights (normalised internally)
crps(draws, 0.5; w = w)
```

```@example modes
dss(draws, 0.5; w = w)    # weighted mean and variance
```

## Moment-based forecasts

When you know only the mean and variance of the forecast — not its full
distribution — use `dss_moments`. The Dawid–Sebastiani score depends on the
forecast through its first two moments alone, so no distribution needs to be
specified.

```@example modes
dss_moments(0.5, 1.0, 4.0)   # observation y=0.5, mean=1.0, variance=4.0
```

The error-spread score of Christensen, Moroz and Palmer (2015) also takes
moment forecasts, extending them with the skewness. It assesses whether the
spread and skewness of an ensemble forecast are consistent with its error:

```@example modes
ess_moments(0.5, 1.0, 4.0, 0.3)   # as above, with skewness 0.3
```

This is useful when forecasts arrive as published summary statistics rather
than as distributional objects.

## Quantile forecasts

For quantile-format forecasts supply vectors of quantile levels and the
corresponding quantile values:

```@example modes
levels = [0.1, 0.25, 0.5, 0.75, 0.9]
qs     = [-1.28, -0.67, 0.0, 0.67, 1.28]   # standard-normal quantiles

quantile_score(levels, qs, 0.5)   # mean pinball loss across the levels
```

This returns the mean across levels.
For the score at each level separately, pass `reduce = identity`:

```@example modes
quantile_score(levels, qs, 0.5; reduce = identity)
```

For a single quantile level from an ensemble:

```@example modes
quantile_score(draws, 0.5; alpha = 0.9)   # 90th-percentile score
```

Prediction intervals can be scored with `interval_score`:

```@example modes
# 90% prediction interval for N(0,1): approximately (−1.645, 1.645)
interval_score(-1.645, 1.645, 0.5, 0.9)
```

```@example modes
interval_score(draws, 0.5; level = 0.9)   # same, estimated from the ensemble
```

A forecast given as a median and several central intervals, or as a set of quantiles that pair up around the median, can be scored with the weighted interval score `wis`:

```@example modes
wis([0.05, 0.25, 0.5, 0.75, 0.95], [-1.645, -0.674, 0.0, 0.674, 1.645], 0.5)
```

`decompose(interval_score, ...)` and `decompose(wis, ...)` split these scores into dispersion, overprediction and underprediction.

## Multivariate ensembles

For a `d`-dimensional ensemble of `m` members, represent the forecast as a
`d × m` matrix (each column is one member) and the observation as a length-`d`
vector:

```@example modes
d, m = 3, 200
X = randn(d, m)   # 3-dimensional, 200-member ensemble
y = [0.1, -0.2, 0.5]

es(X, y)    # energy score
```

```@example modes
es(X, y; method = :fair)  # fair (unbiased) energy score
```

```@example modes
vs(X, y)    # variogram score (default order p = 0.5)
```

```@example modes
mmds(X, y)  # MMD score (Gaussian kernel, σ = 1)
```

See [Scoring rules reference](@ref scoring-rules-reference) for the weighted
variants of these scores.
