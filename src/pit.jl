# Czado, C., Gneiting, T. and Held, L. (2009): Predictive model assessment for
#   count data, Biometrics 65, 1254–1261.

export pit

function _pit_result(lower, upper, randomise::Bool, rng::AbstractRNG)
    randomise || return (lower, upper)
    return lower + (upper - lower) * rand(rng)
end

"""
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
"""
function pit(
        d::ContinuousUnivariateDistribution, y::Real;
        randomise::Bool = false, rng::AbstractRNG = Random.default_rng()
    )
    p = cdf(d, y)
    return _pit_result(p, p, randomise, rng)
end

# A censored continuous distribution has atoms at its bounds.
function pit(
        d::Censored{<:Any, Continuous}, y::Real;
        randomise::Bool = false, rng::AbstractRNG = Random.default_rng()
    )
    upper = cdf(d, y)
    lower = upper
    if y == d.lower
        lower = zero(upper)
    elseif y == d.upper
        lower = cdf(d.uncensored, y)
    end
    return _pit_result(lower, upper, randomise, rng)
end

function pit(
        d::DiscreteUnivariateDistribution, y::Real;
        randomise::Bool = false, rng::AbstractRNG = Random.default_rng()
    )
    upper = cdf(d, y)
    # Subtracting the PMF works for atoms that are not integers and does not
    # depend on how `cdf` treats arguments just below an atom.
    lower = max(upper - pdf(d, y), zero(upper))
    return _pit_result(lower, upper, randomise, rng)
end

function pit(
        dat::AbstractVector, y::Real;
        randomise::Bool = false, rng::AbstractRNG = Random.default_rng()
    )
    _check_nonempty(dat)
    _check_finite_sample(dat, y)
    n = length(dat)
    lower = count(<(y), dat) / n
    upper = count(<=(y), dat) / n
    return _pit_result(lower, upper, randomise, rng)
end

function pit(
        q_levels::AbstractVector, q_forecasts::AbstractVector, y::Real;
        randomise::Bool = false, rng::AbstractRNG = Random.default_rng()
    )
    length(q_levels) == length(q_forecasts) ||
        throw(DimensionMismatch("q_levels and q_forecasts must have the same length"))
    isempty(q_levels) && throw(ArgumentError("q_levels must not be empty"))
    all(a -> 0 < a < 1, q_levels) ||
        throw(ArgumentError("all quantile levels must lie strictly in (0, 1)"))
    _check_finite_sample(q_forecasts, y)
    lower = maximum(
        (a for (a, x) in zip(q_levels, q_forecasts) if x < y); init = 0.0
    )
    upper = minimum(
        (a for (a, x) in zip(q_levels, q_forecasts) if x >= y); init = 1.0
    )
    return _pit_result(lower, upper, randomise, rng)
end
