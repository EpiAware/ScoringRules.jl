# Weighted ensemble scoring rules: threshold-weighted and outcome-weighted
# versions of CRPS, energy score, variogram score, and MMD score.
#
# Ported from R scoringRules v1.1.3 (scores_sample_univ_weighted.R and
# scores_sample_multiv_weighted.R; Jordan, Krüger, Lerch, Allen) under GPL-2.0-or-later.
#
# Reference
# ---------
# Allen, S. (2024): "Weighted scoringRules: Emphasising Particular Outcomes when
#   Evaluating Probabilistic Forecasts." Journal of Statistical Software 110(8).
#   doi:10.18637/jss.v110.i08

export twcrps, owcrps, twes, owes, twvs, owvs, twmmds, owmmds

# ---------------------------------------------------------------------------
# Chaining / weight-function convention for [a, b] intervals
# ---------------------------------------------------------------------------
#
# Univariate case
# ---------------
# Given an interval [a, b] ⊆ [-∞, ∞], the default functions are:
#
#   Chain function (for twcrps):  v(z) = min(max(z, a), b)   (= clamp(z, a, b))
#   Weight function (for owcrps): w(z) = 1{ a < z < b }       (strict inequalities)
#
# These match R's `twcrps_sample` (`pmin(pmax(x, a), b)`) and
# `owcrps_sample` (`as.numeric(x > a & x < b)`).
#
# Multivariate case
# -----------------
# Given vectors a, b ∈ ℝ^d (scalars are broadcast to length d):
#
#   Chain function: v(z) = clamp.(z, a, b)   (element-wise clamp)
#   Weight function: w(z) = 1{ ∀k: a[k] < z[k] < b[k] }   (all-dimensions)
#
# These match R's `pmin(pmax(x, a), b)` and `all(x > a & x < b)`.

# ---------------------------------------------------------------------------
# Univariate threshold-weighted CRPS  (twcrps_sample in R)
# ---------------------------------------------------------------------------

"""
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
"""
function twcrps(
        dat::AbstractVector, y::Real;
        a::Real = -Inf, b::Real = Inf,
        chain_func = nothing, w = nothing
    )
    _check_nonempty(dat)
    dat = _as_float(dat)
    y = float(y)
    if chain_func === nothing
        a < b || throw(ArgumentError("a must be strictly less than b, got a=$a, b=$b"))
        v = z -> clamp(z, a, b)
    else
        v = chain_func
    end
    v_y = v(y)
    v_dat = v.(dat)
    # R checks the chained values, so an infinite member the default chaining
    # clamps into (a, b) is scored, and NaN is not.
    _check_finite_sample(v_dat, v_y)
    if w === nothing
        return _crps_edf_unweighted(v_y, v_dat)
    end
    # Member weights are attached to the transformed members, matching R's
    # `crps_sample(v_y, v_dat, w = w)`.
    return _crps_edf_weighted(v_y, v_dat, _member_weights(length(dat), w))
end

# ---------------------------------------------------------------------------
# Univariate outcome-weighted CRPS  (owcrps_sample in R)
# ---------------------------------------------------------------------------

"""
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
"""
function owcrps(
        dat::AbstractVector, y::Real;
        a::Real = -Inf, b::Real = Inf,
        weight_func = nothing, w = nothing
    )
    _check_nonempty(dat)
    _check_finite_sample(dat, y)
    dat = _as_float(dat)
    y = float(y)
    if weight_func === nothing
        a < b || throw(ArgumentError("a must be strictly less than b, got a=$a, b=$b"))
        w_func = z -> Float64(a < z < b)
    else
        w_func = weight_func
    end
    w_y = w_func(y)
    # Combined member × outcome weights, kept un-normalised: _crps_edf_weighted
    # normalises internally, and leaving them un-normalised lets an all-zero
    # combination reach the NaN return below rather than becoming a NaN vector
    # (normalising an all-zero member-weight vector divides by zero).
    if w === nothing
        # A scalar, so the combined weights below keep the ensemble's axes.
        w_mem = 1.0
    else
        length(w) == length(dat) || throw(
            DimensionMismatch(
                "length of w ($(length(w))) must equal the number of ensemble members ($(length(dat)))"
            )
        )
        any(<(0), w) && throw(ArgumentError("member weights w must be non-negative"))
        w_mem = w
    end
    w_dat = w_mem .* w_func.(dat)
    # No member has positive weight (empty region or all-zero member weights):
    # the conditional forecast distribution is undefined, so return NaN, matching
    # R's owcrps_sample and the multivariate ow* scores.
    all(iszero, w_dat) && return NaN
    return _crps_edf_weighted(y, dat, w_dat) * w_y
end

# ---------------------------------------------------------------------------
# Internal helper: apply a multivariate chaining / weight function
# ---------------------------------------------------------------------------

# Clamp each component of a vector z to the corresponding [a_i, b_i] interval.
function _mv_chain_default(z::AbstractVector, a::AbstractVector, b::AbstractVector)
    return clamp.(z, a, b)
end

# Returns 1.0 if every component of z is strictly inside (a_i, b_i), else 0.0.
function _mv_weight_default(z::AbstractVector, a::AbstractVector, b::AbstractVector)
    return Float64(all(a .< z .< b))
end

# Broadcast a scalar bound to length d, or validate an existing vector.
function _broadcast_bound(v, d::Int, name::String)
    if v isa Real
        return fill(Float64(v), d)
    else
        length(v) == d || throw(
            DimensionMismatch(
                "bound $name has length $(length(v)) but y has length $d"
            )
        )
        return Float64.(v)
    end
end

# Combined normalised weights for the outcome-weighted multivariate scores:
# member weights times per-column outcome weights wf(Xᵢ), rescaled to sum to
# one. Returns `nothing` when every combined weight is zero (the caller then
# returns NaN, as R does).
function _ow_weights(X::AbstractMatrix, wf, w)
    wm = _w_helper(X, w)
    cw = wm .* [wf(col) for col in eachcol(X)]
    sw = sum(cw)
    return sw == 0 ? nothing : cw ./ sw
end

# ---------------------------------------------------------------------------
# Multivariate threshold-weighted energy score  (twes_sample in R)
# ---------------------------------------------------------------------------

"""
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
"""
function twes(
        X::AbstractMatrix, y::AbstractVector;
        a = -Inf, b = Inf, chain_func = nothing, w = nothing
    )
    _check_multiv(X, y)
    d = length(y)
    if chain_func === nothing
        av = _broadcast_bound(a, d, "a")
        bv = _broadcast_bound(b, d, "b")
        all(av .<= bv) && any(av .< bv) ||
            throw(ArgumentError("each a[i] must be ≤ b[i] with at least one strict"))
        v = z -> _mv_chain_default(z, av, bv)
    else
        v = chain_func
    end
    v_y = v(y)
    v_dat = stack(v, eachcol(X))
    _check_chained(v_dat, v_y)
    wv = _w_helper(v_dat, w)
    return _esC_xy(v_y, v_dat, wv) - 0.5 * _esC_xx(v_dat, wv)
end

# The distance loops index the chained observation over the rows of the
# chained ensemble under `@inbounds`, so a chaining function that keeps a
# different number of coordinates for each, or returns offset axes, must throw.
function _check_chained(v_dat::AbstractMatrix, v_y::AbstractVector)
    size(v_dat, 1) == length(v_y) || throw(
        DimensionMismatch(
            "chain_func returned length $(length(v_y)) for y but " *
                "$(size(v_dat, 1)) for the members of X"
        )
    )
    (_one_based(v_dat) && _one_based(v_y)) ||
        throw(ArgumentError("chain_func must return vectors with one-based axes"))
    return nothing
end

# ---------------------------------------------------------------------------
# Multivariate outcome-weighted energy score  (owes_sample in R)
# ---------------------------------------------------------------------------

"""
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
"""
function owes(
        X::AbstractMatrix, y::AbstractVector;
        a = -Inf, b = Inf, weight_func = nothing, w = nothing
    )
    _check_multiv(X, y)
    d = length(y)
    if weight_func === nothing
        av = _broadcast_bound(a, d, "a")
        bv = _broadcast_bound(b, d, "b")
        all(av .<= bv) && any(av .< bv) ||
            throw(ArgumentError("each a[i] must be ≤ b[i] with at least one strict"))
        wf = z -> _mv_weight_default(z, av, bv)
    else
        wf = weight_func
    end
    w_y = wf(y)
    wv = _ow_weights(X, wf, w)
    wv === nothing && return NaN
    return (_esC_xy(y, X, wv) - 0.5 * _esC_xx(X, wv)) * w_y
end

# ---------------------------------------------------------------------------
# Multivariate threshold-weighted variogram score  (twvs_sample in R)
# ---------------------------------------------------------------------------

"""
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
"""
function twvs(
        X::AbstractMatrix, y::AbstractVector;
        p::Real = 0.5, a = -Inf, b = Inf, chain_func = nothing, w = nothing,
        w_vs = nothing
    )
    _check_multiv(X, y)
    _check_vs_order(p)
    d = length(y)
    if chain_func === nothing
        av = _broadcast_bound(a, d, "a")
        bv = _broadcast_bound(b, d, "b")
        all(av .<= bv) && any(av .< bv) ||
            throw(ArgumentError("each a[i] must be ≤ b[i] with at least one strict"))
        v = z -> _mv_chain_default(z, av, bv)
    else
        v = chain_func
    end
    v_y = v(y)
    v_dat = stack(v, eachcol(X))
    return vs(v_dat, v_y; p = p, w = w, w_vs = w_vs)
end

# ---------------------------------------------------------------------------
# Multivariate outcome-weighted variogram score  (owvs_sample in R)
# ---------------------------------------------------------------------------

"""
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
"""
function owvs(
        X::AbstractMatrix, y::AbstractVector;
        p::Real = 0.5, a = -Inf, b = Inf, weight_func = nothing, w = nothing,
        w_vs = nothing
    )
    _check_multiv(X, y)
    _check_vs_order(p)
    d = length(y)
    w_vs === nothing || _check_w_vs(w_vs, d)
    if weight_func === nothing
        av = _broadcast_bound(a, d, "a")
        bv = _broadcast_bound(b, d, "b")
        all(av .<= bv) && any(av .< bv) ||
            throw(ArgumentError("each a[i] must be ≤ b[i] with at least one strict"))
        wf = z -> _mv_weight_default(z, av, bv)
    else
        wf = weight_func
    end
    w_y = wf(y)
    wv = _ow_weights(X, wf, w)
    wv === nothing && return NaN
    wvs = w_vs === nothing ? ones(d, d) : w_vs
    return _vsC_w(y, X, wvs, wv, p) * w_y
end

# ---------------------------------------------------------------------------
# Multivariate threshold-weighted MMD score  (twmmds_sample in R)
# ---------------------------------------------------------------------------

"""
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
"""
function twmmds(
        X::AbstractMatrix, y::AbstractVector;
        a = -Inf, b = Inf, chain_func = nothing, w = nothing
    )
    _check_multiv(X, y)
    d = length(y)
    if chain_func === nothing
        av = _broadcast_bound(a, d, "a")
        bv = _broadcast_bound(b, d, "b")
        all(av .<= bv) && any(av .< bv) ||
            throw(ArgumentError("each a[i] must be ≤ b[i] with at least one strict"))
        v = z -> _mv_chain_default(z, av, bv)
    else
        v = chain_func
    end
    v_y = v(y)
    v_dat = stack(v, eachcol(X))
    _check_chained(v_dat, v_y)
    wv = _w_helper(v_dat, w)
    return 0.5 * _mmdsC_xx(v_dat, wv) - _mmdsC_xy(v_y, v_dat, wv)
end

# ---------------------------------------------------------------------------
# Multivariate outcome-weighted MMD score  (owmmds_sample in R)
# ---------------------------------------------------------------------------

"""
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
"""
function owmmds(
        X::AbstractMatrix, y::AbstractVector;
        a = -Inf, b = Inf, weight_func = nothing, w = nothing
    )
    _check_multiv(X, y)
    d = length(y)
    if weight_func === nothing
        av = _broadcast_bound(a, d, "a")
        bv = _broadcast_bound(b, d, "b")
        all(av .<= bv) && any(av .< bv) ||
            throw(ArgumentError("each a[i] must be ≤ b[i] with at least one strict"))
        wf = z -> _mv_weight_default(z, av, bv)
    else
        wf = weight_func
    end
    w_y = wf(y)
    wv = _ow_weights(X, wf, w)
    wv === nothing && return NaN
    return (0.5 * _mmdsC_xx(X, wv) - _mmdsC_xy(y, X, wv)) * w_y
end
