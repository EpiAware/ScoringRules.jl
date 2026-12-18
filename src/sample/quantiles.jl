# Quantile score and interval score for ensemble and quantile forecasts.
# Ported from R scoringRules `scores_quantiles.R`
# (Jordan, Krüger, Lerch, Allen). GPL-2.0-or-later.
#
# References
# ----------
# Koenker, R. and Bassett, G. (1978): Regression quantiles, Econometrica 46,
#   33–50. https://doi.org/10.2307/1913643
#
# Gneiting, T. and Raftery, A. E. (2007): Strictly proper scoring rules,
#   prediction and estimation, Journal of the American Statistical Association
#   102, 359–378. https://doi.org/10.1198/016214506000001437
#
# Bracher, J., Ray, E. L., Gneiting, T. and Reich, N. G. (2021): Evaluating
#   epidemic forecasts in an interval format, PLOS Computational Biology 17,
#   e1008618. https://doi.org/10.1371/journal.pcbi.1008618

export quantile_score, interval_score, wis, decompose

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

"""
    _quantile_hf(x, p, qtype)

Sample `p`-quantile of `x` using the Hyndman & Fan (1996) definition `qtype`
(1–9), matching R's `quantile(x, p, type = qtype)`. `Statistics.quantile`
only implements type 7, so this helper is needed to honour the `type`
keyword of the ensemble-based scores.
"""
function _quantile_hf(x::AbstractVector, p::Real, qtype::Int)
    1 <= qtype <= 9 ||
        throw(ArgumentError("quantile type must be an integer 1–9, got $qtype"))
    n = length(x)
    xs = sort!(_plain_vector(x))
    # R's stats::quantile guards against `n * p` landing just below an integer
    # through floating-point error: the index uses a multiplicative fuzz
    # `floor(nppm * (1 + fuzz))`, with fuzz = 4 eps except for type 7, which
    # uses no fuzz at all.
    fuzz = qtype == 7 ? 0.0 : 4 * eps(Float64)
    if qtype <= 3
        nppm = qtype == 3 ? n * p - 0.5 : n * p
        j = floor(Int, nppm * (1 + fuzz))
        h = if qtype == 1
            nppm > j ? 1.0 : 0.0
        elseif qtype == 2
            ((nppm > j) + 1) / 2
        else # qtype == 3
            ((nppm != j) || isodd(j)) ? 1.0 : 0.0
        end
    else
        a, b = qtype == 4 ? (0.0, 1.0) :
            qtype == 5 ? (0.5, 0.5) :
            qtype == 6 ? (0.0, 0.0) :
            qtype == 7 ? (1.0, 1.0) :
            qtype == 8 ? (1 / 3, 1 / 3) : (3 / 8, 3 / 8)
        nppm = a + p * (n + 1 - a - b)
        j = floor(Int, nppm * (1 + fuzz))
        h = nppm - j
        # R snaps interpolation weights within fuzz of 0 to exactly 0, and
        # falls back to the order statistic `j` whenever h is not in (0, 1).
        abs(h) < fuzz && (h = 0.0)
        h = clamp(h, 0.0, 1.0)
    end
    lo = clamp(j, 1, n)
    hi = clamp(j + 1, 1, n)
    return (1 - h) * xs[lo] + h * xs[hi]
end

"""
    _qs_quantile(y, x, alpha)

Pinball loss at a single quantile level `alpha` with quantile forecast `x` and
observation `y`.  Directly mirrors `qs_quantiles` in `scores_quantiles.R`:

    score = ((y < x) - alpha) * (x - y)

Equivalently:
  - if y < x:  (1 - alpha) * (x - y)   [over-forecast]
  - if y >= x: alpha * (y - x)          [under-forecast]

This is the negatively-oriented (lower = better) formulation of the check
function / pinball loss.
"""
@inline function _qs_quantile(y::Real, x::Real, alpha::Real)
    # Floating point before the subtraction: an unsigned or wide-integer
    # difference wraps in its own type.
    yf, xf = float(y), float(x)
    return (Float64(yf < xf) - alpha) * (xf - yf)
end

"""
    _ints_quantile(y, x_lower, x_upper, target_coverage)

Interval score at a single lower/upper quantile pair and nominal coverage
`target_coverage` (e.g. 0.8 for an 80 % prediction interval).  Directly
mirrors `ints_quantiles` in `scores_quantiles.R`:

    alpha1 = 0.5 * (1 - target_coverage)
    alpha2 = 0.5 * (1 + target_coverage)
    score  = (2 / (1 - target_coverage)) * (qs(y, x_lower, alpha1) +
                                             qs(y, x_upper, alpha2))

Expanded this gives:
    (x_upper - x_lower)
      + (2/(1-level)) * (x_lower - y) * 1{y < x_lower}
      + (2/(1-level)) * (y - x_upper) * 1{y > x_upper}

The convention follows *nominal coverage* (not alpha = 1 - coverage).
"""
@inline function _ints_quantile(
        y::Real, x_lower::Real, x_upper::Real,
        target_coverage::Real
    )
    alpha1 = 0.5 * (1 - target_coverage)
    alpha2 = 0.5 * (1 + target_coverage)
    scale = 2 / (1 - target_coverage)
    return scale * (
        _qs_quantile(y, x_lower, alpha1) +
            _qs_quantile(y, x_upper, alpha2)
    )
end

# ---------------------------------------------------------------------------
# Public API — quantile-based entry points
# ---------------------------------------------------------------------------

"""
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
"""
function quantile_score(
        q_levels::AbstractVector, q_forecasts::AbstractVector,
        y::Real; reduce = mean
    )
    length(q_levels) == length(q_forecasts) ||
        throw(
        DimensionMismatch(
            "q_levels and q_forecasts must have the same length"
        )
    )
    isempty(q_levels) && throw(ArgumentError("q_levels must not be empty"))
    all(a -> 0 < a < 1, q_levels) ||
        throw(ArgumentError("all quantile levels must lie strictly in (0, 1)"))
    per_level = [
        _qs_quantile(y, q_forecasts[i], q_levels[i])
            for i in eachindex(q_levels)
    ]
    return reduce(per_level)
end

# ---------------------------------------------------------------------------
# Public API — ensemble (sample) entry points
# ---------------------------------------------------------------------------

"""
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
"""
function quantile_score(
        dat::AbstractVector, y::Real;
        alpha::Real, type::Int = 7
    )
    _check_nonempty(dat)
    _check_finite_sample(dat, y)
    0 < alpha < 1 || throw(ArgumentError("alpha must lie strictly in (0, 1), got $alpha"))
    q_hat = _quantile_hf(dat, alpha, type)
    return _qs_quantile(y, q_hat, alpha)
end

# ---------------------------------------------------------------------------
# Public API — interval score, quantile-based entry point
# ---------------------------------------------------------------------------

"""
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
"""
function interval_score(lower::Real, upper::Real, y::Real, level::Real)
    _check_interval(lower, upper, level)
    return _ints_quantile(y, lower, upper, level)
end

"""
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
"""
function interval_score(
        dat::AbstractVector, y::Real;
        level::Real, type::Int = 7
    )
    _check_nonempty(dat)
    _check_finite_sample(dat, y)
    0 < level < 1 || throw(ArgumentError("level must lie strictly in (0, 1), got $level"))
    alpha1 = 0.5 * (1 - level)
    alpha2 = 1 - alpha1
    lower = _quantile_hf(dat, alpha1, type)
    upper = _quantile_hf(dat, alpha2, type)
    return _ints_quantile(y, lower, upper, level)
end

# ---------------------------------------------------------------------------
# Public API — interval score components and weighted interval score
# ---------------------------------------------------------------------------

function _check_interval(lower::Real, upper::Real, level::Real)
    0 < level < 1 || throw(ArgumentError("level must lie strictly in (0, 1), got $level"))
    lower <= upper ||
        throw(ArgumentError("lower must not exceed upper, got lower=$lower, upper=$upper"))
    return nothing
end

function decompose end

# The contract is documented under a signature with no method behind it. A
# docstring on the bare function would be the only one an `@docs decompose`
# entry renders, hiding the per-method docstrings below.
"""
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
"""
decompose(score::Function)

"""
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
"""
function decompose(
        ::typeof(interval_score), lower::Real, upper::Real, y::Real, level::Real
    )
    _check_interval(lower, upper, level)
    lf, uf, yf = float(lower), float(upper), float(y)
    scale = 2 / (1 - level)
    return (;
        dispersion = uf - lf,
        overprediction = scale * max(lf - yf, zero(lf)),
        underprediction = scale * max(yf - uf, zero(uf)),
    )
end

function _check_wis_intervals(
        lower::AbstractVector, upper::AbstractVector,
        levels::AbstractVector
    )
    length(lower) == length(upper) == length(levels) ||
        throw(DimensionMismatch("lower, upper and levels must have the same length"))
    for (l, u, level) in zip(lower, upper, levels)
        _check_interval(l, u, level)
    end
    return nothing
end

# Bracher et al. (2021), eq. 3, with weights (1-level)/2 on each interval and
# 1/2 on the median. Multiplying the interval score's penalty factor
# 2/(1-level) by its weight (1-level)/2 leaves 1, so each penalty enters as the
# plain distance of the observation beyond the bound.
function _wis_split(lower, upper, median::Real, y::Real, levels)
    yf, mf = float(y), float(median)
    overprediction = max(mf - yf, zero(mf)) / 2
    underprediction = max(yf - mf, zero(mf)) / 2
    dispersion = zero(overprediction)
    for (l, u, level) in zip(lower, upper, levels)
        lf, uf = float(l), float(u)
        dispersion += (1 - level) / 2 * (uf - lf)
        overprediction += max(lf - yf, zero(lf))
        underprediction += max(yf - uf, zero(uf))
    end
    denom = length(levels) + 1 / 2
    return (;
        dispersion = dispersion / denom,
        overprediction = overprediction / denom,
        underprediction = underprediction / denom,
    )
end

# Levels within this distance of summing to one are taken as a symmetric
# pair, so that levels written as decimals such as 0.025 and 0.975 pair up.
const _LEVEL_PAIR_TOL = 1.0e-10

# Splits quantile levels and forecasts into the median and the central
# intervals, ordered from the widest interval to the narrowest.
function _quantiles_to_intervals(q_levels::AbstractVector, q_forecasts::AbstractVector)
    length(q_levels) == length(q_forecasts) ||
        throw(DimensionMismatch("q_levels and q_forecasts must have the same length"))
    isempty(q_levels) && throw(ArgumentError("q_levels must not be empty"))
    all(a -> 0 < a < 1, q_levels) ||
        throw(ArgumentError("all quantile levels must lie strictly in (0, 1)"))
    allunique(q_levels) || throw(ArgumentError("quantile levels must not repeat"))
    levels = collect(q_levels)
    forecasts = collect(q_forecasts)
    imed = findfirst(==(0.5), levels)
    isnothing(imed) &&
        throw(ArgumentError("the quantile levels must include the median level 0.5"))
    others = deleteat!(collect(eachindex(levels)), imed)
    unpaired = [
        levels[i] for i in others
            if !any(j -> abs(levels[i] + levels[j] - 1) <= _LEVEL_PAIR_TOL, others)
    ]
    isempty(unpaired) || throw(
        ArgumentError(
            "quantile levels must form symmetric central intervals; " *
                "these levels have no partner at 1 - level: $unpaired"
        )
    )
    order = sortperm(levels[others])
    lo_idx = others[order[1:(end ÷ 2)]]
    hi_idx = others[reverse(order)[1:(end ÷ 2)]]
    # A level can lie within the tolerance of more than one partner, so every
    # level having a partner does not mean the sorted levels pair up; an odd
    # count of non-median levels cannot pair up at all.
    one_to_one = iseven(length(others)) && all(
        abs(levels[l] + levels[h] - 1) <= _LEVEL_PAIR_TOL for (l, h) in zip(lo_idx, hi_idx)
    )
    one_to_one ||
        throw(ArgumentError("quantile levels must pair up one-to-one around 0.5"))
    lower = forecasts[lo_idx]
    upper = forecasts[hi_idx]
    coverage = [1 - 2 * levels[i] for i in lo_idx]
    return lower, upper, forecasts[imed], coverage
end

"""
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
"""
function wis(
        lower::AbstractVector, upper::AbstractVector, median::Real, y::Real,
        levels::AbstractVector
    )
    return sum(decompose(wis, lower, upper, median, y, levels))
end

function wis(q_levels::AbstractVector, q_forecasts::AbstractVector, y::Real)
    return sum(decompose(wis, q_levels, q_forecasts, y))
end

"""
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
"""
function decompose(
        ::typeof(wis), lower::AbstractVector, upper::AbstractVector, median::Real, y::Real,
        levels::AbstractVector
    )
    _check_wis_intervals(lower, upper, levels)
    return _wis_split(lower, upper, median, y, levels)
end

function decompose(
        ::typeof(wis), q_levels::AbstractVector, q_forecasts::AbstractVector, y::Real
    )
    lower, upper, median, levels = _quantiles_to_intervals(q_levels, q_forecasts)
    _check_wis_intervals(lower, upper, levels)
    return _wis_split(lower, upper, median, y, levels)
end
