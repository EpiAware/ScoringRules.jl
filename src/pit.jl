# Probability integral transform of a single forecast and observation.
#
# Czado, C., Gneiting, T. and Held, L. (2009): Predictive model assessment for
#   count data, Biometrics 65, 1254–1261.
#   https://doi.org/10.1111/j.1541-0420.2009.01191.x

export pit

# The PIT is a range [lower, upper]; `randomise` draws uniformly from it, which
# is the randomised PIT of Czado et al. (2009).
function _pit_result(lower, upper, randomise::Bool, rng::AbstractRNG)
    randomise || return (lower, upper)
    return lower + (upper - lower) * rand(rng)
end

"""
    pit(d, y; randomise = false, rng = Random.default_rng())
    pit(dat, y; randomise = false, rng = Random.default_rng())
    pit(q_levels, q_forecasts, y; randomise = false, rng = Random.default_rng())

Probability integral transform of the forecast at the observation `y`, for a
`Distributions.jl` distribution `d` (continuous or discrete), a sample `dat`
or a quantile forecast.

Returns the tuple `(lower, upper)`. For a continuous distribution both are
`cdf(d, y)`. Otherwise the PIT is not a single value, and the range runs from
the forecast CDF just below `y` to its value at `y`; the nonrandomised PIT of
Czado, Gneiting and Held (2009) treats it as uniform on that range. With
`randomise = true` a single value is drawn uniformly from the range, using
`rng`, and returned instead.

  - Distribution: for a discrete `d` the range is `cdf(d, y - 1)` to
    `cdf(d, y)`, collapsing to a point when `y` is not an integer.
  - Sample: the share of members below `y` and the share at or below `y`.
  - Quantile forecast: the largest level whose quantile is below `y` (0 if
    none) and the smallest level whose quantile is at least `y` (1 if none).
    The range is wider than a point whenever `y` falls between quantiles.

# Examples

```jldoctest
julia> using Distributions, ScoringRules

julia> pit(Normal(0, 1), 0.0)
(0.5, 0.5)

julia> pit(Poisson(2), 2)
(0.4060058497098381, 0.6766764161830635)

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

function pit(
        d::DiscreteUnivariateDistribution, y::Real;
        randomise::Bool = false, rng::AbstractRNG = Random.default_rng()
    )
    upper = cdf(d, y)
    lower = isinteger(y) ? cdf(d, y - 1) : upper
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
