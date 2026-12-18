# Generic definitions of the three univariate scores.
#
# Each score covers the forecast families R scoringRules scores, and no
# others. `logs` and `dss` need only the log-density and the first two
# moments: one method each serves every family on R's list; `crps` has one
# closed-form method per family, in `crps/`.
#
# All three follow the negative orientation used throughout the package: a
# *lower* score indicates a better forecast. Broadcast over vectors of
# forecasts and observations with the usual dot syntax, e.g. `crps.(ds, ys)`.

# Forecast families R scoringRules has a `logs_*` function for.
const _TDistLocScale = Distributions.LocationScale{<:Real, Continuous, <:TDist}
const _NormalMixture = MixtureModel{Univariate, Continuous, <:Normal}
const _BetaLocScale = Distributions.LocationScale{<:Real, Continuous, <:Beta}
const _ExpLocScale = Distributions.LocationScale{<:Real, Continuous, <:Exponential}
const _LogsForecast = Union{
    Normal, Truncated{<:Normal}, TDist, _TDistLocScale, Truncated{<:TDist},
    Truncated{<:_TDistLocScale}, Logistic, Truncated{<:Logistic}, Laplace,
    LogLaplace, Exponential, Gamma, Beta, _BetaLocScale, Uniform, LogNormal,
    LogLogistic, GeneralizedExtremeValue, GeneralizedPareto, TwoPieceNormal,
    TwoPieceExponential, _NormalMixture, Poisson, NegativeBinomial, Binomial,
    Hypergeometric,
}

# Forecast families R scoringRules has a `dss_*` function for.
const _DssForecast = Union{
    Normal, TDist, _TDistLocScale, Logistic, Laplace, LogLaplace, Exponential,
    Gamma, Beta, _BetaLocScale, Uniform, LogNormal, LogLogistic,
    GeneralizedExtremeValue,
    GeneralizedPareto, _NormalMixture, Poisson, NegativeBinomial,
}

"""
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
"""
logs(d::_LogsForecast, y::Real) = -logpdf(d, y)

# R's shifted exponential (`logs_exp2`, `crps_expM`) increases from its
# location; a negative scale would make it decrease, which R has no form for.
function _check_exp_scale(d::_ExpLocScale)
    d.σ > 0 || throw(ArgumentError("R scoringRules has no exponential with a negative scale"))
    return d
end

logs(d::_ExpLocScale, y::Real) = -logpdf(_check_exp_scale(d), y)

"""
    dss(d, y)

Dawid–Sebastiani score of the forecast distribution `d` at the observation `y`,

```math
\\mathrm{DSS}(F, y) = \\frac{(y - \\mu_F)^2}{\\sigma_F^2} + \\log \\sigma_F^2,
```

where ``\\mu_F`` and ``\\sigma_F^2`` are the mean and variance of `d`. Only the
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
"""
function dss(d::_DssForecast, y::Real)
    v = _forecast_var(d)
    # A nonexistent variance means the DSS is undefined; return NaN, as the
    # dss_* functions in R scoringRules do.
    (isfinite(v) && v > 0) || return NaN
    m = _forecast_mean(d)
    return (y - m)^2 / v + log(v)
end

# Forecast variance for `dss`, evaluating to `Inf`/`NaN` where the variance
# does not exist. `Distributions.var` already follows this convention for most
# families; `LogLogistic` instead throws, so its heavy-tailed case (infinite
# second moment for shape β ≤ 2) is guarded here.
_forecast_var(d::UnivariateDistribution) = var(d)
_forecast_var(d::LogLogistic) = d.β > 2 ? var(d) : oftype(float(d.β), Inf)

# Forecast mean for `dss`, called only once the variance is known to be usable.
_forecast_mean(d::UnivariateDistribution) = mean(d)

# GEV moments near the Gumbel limit. `mean` and `var` of a GEV are
# `μ + σ(Γ(1−ξ) − 1)/ξ` and `σ²(Γ(1−2ξ) − Γ(1−ξ)²)/ξ²`, whose numerators are
# O(ξ) and O(ξ²): evaluated as written they cancel as ξ → 0, so that at
# ξ = 10⁻⁸ the variance comes out as 2.22 against the true 1.645. Differences
# of `loggamma` do not help, as `loggamma(1−ξ)` is itself O(ξ) with an
# absolute rather than relative error.
#
# Both moments are instead built from the Maclaurin series
#
#   log Γ(1−ξ) = γξ + Σ_{k≥2} ζ(k) ξ^k / k,
#
# which converges for |ξ| < 1 with exact coefficients. Dividing the leading ξ
# (mean) or ξ² (variance) out of the series term by term removes the
# cancellation, and the Gumbel limit falls out at ξ = 0 without a branch. Above
# `_GEV_SERIES_ATOL` the gamma forms lose at most two digits and are used as
# they are. Every term is summed rather than stopping once one drops below
# round-off: at ξ = 0 the later terms are zero in value but carry the higher
# derivatives in ξ. At |ξ| ≤ 0.1 the 30 terms leave a truncation error near
# 10⁻³⁰ in the mean series and, as its coefficients grow like 2^k, near 10⁻²²
# in the variance series: both far below Float64 round-off.
#
# The coefficients of both series below, ζ(k)/k and ζ(k)(2^k − 2)/k for
# k = 2 … 31, are fixed tables rather than computed in the loop, which also
# keeps `exp2` of the loop index out of reverse-mode AD (Mooncake rejects it).
const _LGAMMA1M_COEFS = ntuple(j -> zeta(j + 1) / (j + 1), 30)
const _LGAMMA_GAP_COEFS = ntuple(j -> zeta(j + 1) * (2.0^(j + 1) - 2) / (j + 1), 30)
const _EULER_GAMMA = -digamma(1.0)
const _GEV_SERIES_ATOL = 0.1

# The series runs in the shape's own float type, seen through any AD wrapper,
# so a Float32 forecast keeps Float32 moments. Its Float64 coefficients and 30
# terms cap it at Float64 accuracy, so a wider type such as BigFloat keeps the
# gamma forms. Its extra digits absorb their cancellation only while ξ² stays
# well above its `eps`: a 256-bit BigFloat loses the variance below |ξ| ≈ 1e-38,
# as on the plain `var` path. The sums run in at least Float32 and are
# converted back, as the later variance coefficients exceed floatmax(Float16).
_gev_series_type(ξ::Real) = typeof(float(primal(ξ)))
_gev_sum_type(ξ::Real) = promote_type(_gev_series_type(ξ), Float32)
function _gev_use_series(ξ::Real)
    return abs(ξ) <= _GEV_SERIES_ATOL &&
        precision(_gev_series_type(ξ)) <= precision(Float64)
end

# `expm1(q)/q = Σ_{n≥0} qⁿ/(n+1)!`, continued to 1 at q = 0. On the series path
# |q| stays below about 0.07, where twelve terms of the Taylor series leave an
# error below 10⁻¹⁹, so the polynomial is used throughout that range. Both
# alternatives fail under automatic differentiation: a branch on `q == 0`
# divides 0/0 for a dual with zero value and nonzero partial, and
# `expm1(q)/q` itself differentiates by cancellation for small q.
const _EXPM1_OVER_COEFS = ntuple(n -> 1 / factorial(n), 12)   # 1/1! … 1/12!
@inline function _expm1_over(q::Real)
    abs(q) <= 0.1 || return expm1(q) / q
    S = _gev_series_type(q)
    return evalpoly(q, map(S, _EXPM1_OVER_COEFS))
end

# `log Γ(1−ξ) / ξ  =  γ + Σ_{k≥2} ζ(k) ξ^{k−1} / k`.
function _lgamma1m_over(ξ::Real)
    W = _gev_sum_type(ξ)
    acc = W(_EULER_GAMMA) + zero(float(ξ))
    pw = float(ξ)
    for c in _LGAMMA1M_COEFS
        acc += W(c) * pw
        pw *= ξ
    end
    return oftype(float(ξ), acc)
end

# `(log Γ(1−2ξ) − 2 log Γ(1−ξ)) / ξ²  =  Σ_{k≥2} ζ(k)(2^k − 2) ξ^{k−2} / k`.
# The γξ terms cancel exactly, so the sum starts at k = 2.
function _lgamma_gap_over(ξ::Real)
    W = _gev_sum_type(ξ)
    acc = zero(W) + zero(float(ξ))
    pw = one(float(ξ))
    for c in _LGAMMA_GAP_COEFS
        acc += W(c) * pw
        pw *= ξ
    end
    return oftype(float(ξ), acc)
end

# `Γ(1−ξ) − 1 = expm1(ξ · log Γ(1−ξ)/ξ)`, so the mean is
# `μ + σ m expm1(ξm)/(ξm)` with `m = log Γ(1−ξ)/ξ`.
function _forecast_mean(d::GeneralizedExtremeValue)
    ξ = d.ξ
    _gev_use_series(ξ) || return mean(d)
    m = _lgamma1m_over(ξ)
    return d.μ + d.σ * m * _expm1_over(ξ * m)
end

# `Γ(1−2ξ) − Γ(1−ξ)² = Γ(1−ξ)² expm1(ξ² v)` with
# `v = (log Γ(1−2ξ) − 2 log Γ(1−ξ))/ξ²`.
function _forecast_var(d::GeneralizedExtremeValue)
    ξ = d.ξ
    _gev_use_series(ξ) || return var(d)
    v = _lgamma_gap_over(ξ)
    return d.σ^2 * gamma(1 - ξ)^2 * v * _expm1_over(ξ^2 * v)
end

"""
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
"""
dss_moments(y::Real, mean::Real, var::Real) = (y - mean)^2 / var + log(var)

"""
    ess_moments(y, mean, var, skew)

Error-spread score (Christensen, Moroz and Palmer 2015) from a moment forecast
given directly as its `mean`, `var`iance and `skew`ness,

```math
\\mathrm{ESS}(y) = \\bigl(\\sigma^2 - (\\mu - y)^2 - (\\mu - y)\\,\\sigma\\,\\gamma\\bigr)^2,
```

where ``\\mu``, ``\\sigma^2`` and ``\\gamma`` are the forecast mean, variance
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
"""
function ess_moments(y::Real, mean::Real, var::Real, skew::Real)
    e = mean - y
    return (var - e^2 - e * sqrt(var) * skew)^2
end

function crps end

# Documented under a signature rather than the bare function: a docstring on
# the bare function would be the only one an `@docs crps` entry renders,
# hiding the method docstrings for the normal mixture and the ensemble.
"""
    crps(d, y)

Continuous ranked probability score of the forecast distribution `d` at the
observation `y`,

```math
\\mathrm{CRPS}(F, y) = \\int_{-\\infty}^{\\infty} \\bigl(F(x) - \\mathbf{1}\\{x \\ge y\\}\\bigr)^2 \\, dx .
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
"""
crps(d, y)
