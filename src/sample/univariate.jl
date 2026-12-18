# Univariate ensemble (sample-based) scoring rules: CRPS, LogS, DSS, and the
# censored/conditional likelihood scores.
# Ported from R scoringRules v1.1.3 (scores_sample_univ.R; mixn.cpp;
# Jordan, Krüger, Lerch, Allen) under GPL-2.0-or-later.
#
# CRPS, LogS and DSS are exposed via the existing generics `crps`, `logs` and
# `dss` (all exported from the parent module); `clogs` is exported here.
#
# References
# ----------
# Ferro (2014): Fair scores for ensemble forecasts. Quarterly Journal of the
#   Royal Meteorological Society 140, 1917–1923. doi:10.1002/qj.2270
# Krueger, Lerch, Thorarinsdottir & Gneiting (2021): Predictive inference
#   based on Markov chain Monte Carlo output. International Statistical Review
#   89, 274–301. doi:10.1111/insr.12405
# Laio & Tamea (2007): Verification tools for probabilistic forecasts of
#   continuous hydrological variables. Hydrology and Earth System Sciences 11,
#   1267–1277.
# Diks, Panchenko & van Dijk (2011): Likelihood-based scoring rules for
#   comparing density forecasts in tails. Journal of Econometrics 163,
#   215–230. doi:10.1016/j.jeconom.2011.04.001

export clogs

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

# `_auxcrps` and `_crps_mixnorm` (the Gaussian-mixture CRPS, from mixn.cpp) are
# defined in crps/mixture.jl, which loads before this file. The kernel-density
# CRPS below reuses `_crps_mixnorm`: a Gaussian KDE is an equally-weighted normal
# mixture with common bandwidth as the standard deviation.

# Validate a member-weight vector against its ensemble. R errors on missing,
# infinite and negative weights too; the positive-sum requirement is stricter
# than R, which returns NaN for an all-zero weight vector.
function _check_member_weights(dat::AbstractVector, w::AbstractVector)
    axes(dat) == axes(w) || throw(
        DimensionMismatch(
            "dat and w must have the same axes"
        )
    )
    all(x -> isfinite(x) && x >= 0, w) ||
        throw(ArgumentError("weights w must be finite and non-negative"))
    sum(w) > 0 || throw(ArgumentError("weights w must have a positive sum"))
    return nothing
end

# The ensemble's values in a one-based `Vector`. An ensemble is a set of values,
# so one with offset axes scores as the plain vector of the same values; the
# helpers that take a member's rank or a mixture component from its index, or
# that call `Statistics.quantile` (which rejects offset axes), work on this copy.
_plain_vector(x::AbstractVector) = copyto!(Vector{eltype(x)}(undef, length(x)), x)

# Silverman's rule-of-thumb bandwidth, matching R's `bw.nrd`.
# bw.nrd(x) = 1.06 * min(sd(x), IQR(x)/1.34) * n^(-1/5)
# R's var() uses the (n − 1) denominator and quantile() uses type 7 (linear
# interpolation), which is also StatsBase's default — so `std` and `quantile`
# from Statistics/StatsBase match R directly.
function _bw_nrd(x::AbstractVector)
    n = length(x)
    n < 2 && error("need at least 2 data points for bandwidth estimation")
    s = std(x)                                   # n-1 denominator
    xs = _plain_vector(x)
    q25, q75 = quantile(xs, 0.25), quantile(xs, 0.75)
    h = (q75 - q25) / 1.34
    return 1.06 * min(s, h) * n^(-0.2)
end

# ---------------------------------------------------------------------------
# crps — EDF method (weighted empirical distribution)
# Translates `crps_edf` from scores_sample_univ.R.
# ---------------------------------------------------------------------------

# Unweighted path.
function _crps_edf_unweighted(y::Real, dat::AbstractVector)
    n = length(dat)
    c1n = 1.0 / n
    x = sort!(_plain_vector(dat))
    s = 0.0
    @inbounds for i in eachindex(x)
        a = (i - 0.5) * c1n       # (i − 0.5) / n, i.e. seq(0.5/n, 1−0.5/n)
        s += ((y < x[i]) - a) * (x[i] - y)
    end
    return 2 * c1n * s
end

# Weighted path.
# Weights are normalised so that Σw = 1 (or equivalently divided by P = Σw).
function _crps_edf_weighted(y::Real, dat::AbstractVector, w::AbstractVector)
    _check_member_weights(dat, w)

    ord = sortperm(dat)
    x = dat[ord]
    ww = float.(w[ord])
    p = cumsum(ww)
    P = p[end]

    s = 0.0
    @inbounds for i in eachindex(x)
        a = (p[i] - 0.5 * ww[i]) / P   # mid-point cumulative weight
        s += ww[i] * ((y < x[i]) - a) * (x[i] - y)
    end
    return 2 / P * s
end

# ---------------------------------------------------------------------------
# crps — fair method (unbiased finite-ensemble estimator)
# Ferro (2014); Krueger, Lerch, Thorarinsdottir & Gneiting (2021).
# ---------------------------------------------------------------------------

# Unweighted O(m log m) sorted-gap form:
#   (1/m) Σ_i |x_{(i)} − y| − (1 / (m(m − 1))) Σ_{k=1}^{m−1} k (m − k) (x_{(k+1)} − x_{(k)}).
# Accumulating non-negative adjacent gaps avoids catastrophic cancellation under
# large common shifts, and scaling each term by (k/m) * ((m−k)/(m−1)) avoids
# integer-product overflow at large m.
function _crps_fair_unweighted(y::Real, dat::AbstractVector)
    m = length(dat)
    m >= 2 || throw(
        ArgumentError("method = :fair requires at least 2 ensemble members, got $m")
    )
    x = sort!(_plain_vector(dat))
    T = float(promote_type(eltype(x), typeof(y)))
    err = zero(T)
    @inbounds for i in 1:m
        err += abs(x[i] - y)
    end
    inv_m = one(T) / m
    inv_mm1 = one(T) / (m - 1)
    spread = zero(T)
    @inbounds for k in 1:(m - 1)
        spread += (k * inv_m) * ((m - k) * inv_mm1) * (x[k + 1] - x[k])
    end
    return err * inv_m - spread
end

# ---------------------------------------------------------------------------
# crps — KDE method (Gaussian kernel)
# Translates `crps_kdens` / `crpsmixnC` from scores_sample_univ.R and mixn.cpp.
# ---------------------------------------------------------------------------

function _crps_kde(y::Real, dat::AbstractVector, bw::Union{Real, Nothing})
    bw_val = bw === nothing ? _bw_nrd(dat) : Float64(bw)
    n = length(dat)
    ww = fill(1.0 / n, n)
    sw = fill(bw_val, n)
    return _crps_mixnorm(y, _plain_vector(dat), sw, ww)
end

# ---------------------------------------------------------------------------
# Public methods on AbstractVector (ensemble forecasts)
# ---------------------------------------------------------------------------

# R's sample scores reject an ensemble with no members; an empty mean or sum
# would otherwise give NaN, or an error from deep inside the computation.
function _check_nonempty(dat::AbstractVector)
    isempty(dat) && throw(ArgumentError("the ensemble `dat` must not be empty"))
    return nothing
end

# Scores are computed in floating point whatever the ensemble's element type.
# A difference or square of unsigned or wide integers wraps in its own type:
# `crps(UInt32[0, 2], UInt32(5))` would come back as -4.29e9 rather than 3.5.
# The conversion allocates only for the element types that would be wrong.
_as_float(dat::AbstractVector{<:AbstractFloat}) = dat
_as_float(dat::AbstractVector) = float.(dat)

# R's univariate sample scores stop on a missing or infinite value in the
# observation or the ensemble ("Input with missing values", "Input with
# infinite values"). Its multivariate scores have no such check.
function _check_finite_sample(dat::AbstractVector, y::Real)
    isfinite(y) || throw(ArgumentError("the observation y must be finite, got $y"))
    all(isfinite, dat) ||
        throw(ArgumentError("the ensemble `dat` must not contain Inf or NaN"))
    return nothing
end

# R stops on a negative, infinite or missing kernel bandwidth; zero is allowed.
# A zero bandwidth makes the kernel density estimate the ensemble itself, point
# masses at the members, where the kernel formula would divide zero by zero.
# The log scores then follow R: the density is infinite at a member and zero
# elsewhere, and the window mass in `clogs` is the share of members in
# `(a, b]`, from R's right-continuous step CDF.
function _check_bw(bw)
    bw === nothing || (isfinite(bw) && bw >= 0) ||
        throw(ArgumentError("the bandwidth bw must be finite and non-negative, got $bw"))
    return nothing
end

"""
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
    \\mathrm{CRPS}_{\\mathrm{fair}} =
      \\frac{1}{m} \\sum_{i=1}^{m} |x_i - y|
      - \\frac{1}{2 m (m - 1)} \\sum_{i \\neq j} |x_i - x_j|
    ```

    Evaluated in ``O(m \\log m)`` via the sorted-gap identity.  Requires at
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
"""
function crps(
        dat::AbstractVector{<:Real}, y::Real;
        method::Symbol = :edf, w = nothing, bw = nothing
    )
    _check_nonempty(dat)
    _check_finite_sample(dat, y)
    dat = _as_float(dat)
    y = float(y)
    if method === :edf
        bw === nothing ||
            @warn "the `bw` argument is ignored for method = :edf" maxlog = 1
        if w === nothing
            return _crps_edf_unweighted(y, dat)
        else
            return _crps_edf_weighted(y, dat, w)
        end
    elseif method === :fair
        w === nothing || throw(
            ArgumentError("member weights `w` are not supported for method = :fair")
        )
        bw === nothing ||
            @warn "the `bw` argument is ignored for method = :fair" maxlog = 1
        return _crps_fair_unweighted(y, dat)
    elseif method === :kde
        w === nothing ||
            @warn "the `w` argument is ignored for method = :kde" maxlog = 1
        _check_bw(bw)
        return _crps_kde(y, dat, bw)
    else
        throw(ArgumentError("method must be :edf, :fair, or :kde, got :$method"))
    end
end

"""
    logs(dat::AbstractVector{<:Real}, y::Real; method=:kde, bw=nothing, offset=0)

Logarithmic score of an ensemble forecast `dat` (a vector of `m` simulation
draws) at observation `y`.  Lower is better.

With `method = :kde` (the default) the density is a Gaussian kernel density
estimate.  If `bw` is `nothing`, Silverman's rule-of-thumb bandwidth is used
(matching R's `bw.nrd`).

With `method = :pmf` the forecast is the empirical probability mass function
of a discrete ensemble: the score is `-log(p + offset)`, where `p` is the share
of members equal to `y`.  An observation matched by no member scores `Inf`
unless `offset > 0`.  The `bw` argument is ignored with a warning.

# Arguments

  - `dat`: ensemble of `m` simulation draws.
  - `y`: scalar observation.

# Keyword Arguments

  - `method`: `:kde` or `:pmf`.
  - `bw`: optional bandwidth for `:kde`; defaults to Silverman's rule-of-thumb.
  - `offset`: non-negative amount added to the empirical probability for
    `:pmf`.

# Provenance

Ported from `logs_sample` / `lsmixnC` in R scoringRules (scores_sample_univ.R;
mixn.cpp; Jordan, Krüger, Lerch, Allen).

# Examples

```jldoctest
julia> using ScoringRules

julia> dat = [-1.6, -0.9, -0.3, 0.0, 0.4, 0.7, 1.1, 1.8];

julia> logs(dat, 0.5)
1.170691325014339

julia> logs([0, 1, 1, 2], 1; method = :pmf)
0.6931471805599453
```
"""
function logs(
        dat::AbstractVector{<:Real}, y::Real;
        method::Symbol = :kde, bw = nothing, offset::Real = 0
    )
    _check_nonempty(dat)
    _check_finite_sample(dat, y)
    if method === :pmf
        bw === nothing ||
            @warn "the `bw` argument is ignored for method = :pmf" maxlog = 1
        offset >= 0 ||
            throw(ArgumentError("offset must be non-negative, got $offset"))
        return -log(count(==(y), dat) / length(dat) + offset)
    elseif method !== :kde
        throw(ArgumentError("method must be :kde or :pmf, got :$method"))
    end
    dat = _as_float(dat)
    y = float(y)
    _check_bw(bw)
    bw_val = bw === nothing ? _bw_nrd(dat) : Float64(bw)
    bw_val == 0 && return any(==(y), dat) ? -Inf : Inf
    # KDE density at y: the mean of φ_{bw}(y − datᵢ); log score = −log density
    den = 0.0
    @inbounds for x in dat
        den += _norm_pdf((y - x) / bw_val) / bw_val
    end
    return -log(den / length(dat))
end

"""
    clogs(dat::AbstractVector{<:Real}, y::Real; a=-Inf, b=Inf, bw=nothing, cens=true)

Censored likelihood score (`cens = true`, the default) or conditional
likelihood score (`cens = false`) of an ensemble forecast `dat` at observation
`y`, emphasising the window `(a, b)` (Diks, Panchenko & van Dijk 2011).

Both scores are based on the Gaussian kernel density estimate ``\\hat{f}`` of
the ensemble, with its probability mass in the window
``P = \\hat{F}(b) - \\hat{F}(a)`` and the indicator
``w(y) = \\mathbf{1}\\{a < y < b\\}`` (strict inequalities):

  - censored: ``-\\log \\hat{f}(y)`` when `y` is inside the window and
    ``-\\log(1 - P)`` otherwise, so outcomes outside the window enter only
    through their total probability.
  - conditional: ``-\\log\\bigl(\\hat{f}(y) / P\\bigr)`` when `y` is inside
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
"""
function clogs(
        dat::AbstractVector{<:Real}, y::Real;
        a::Real = -Inf, b::Real = Inf, bw = nothing, cens::Bool = true
    )
    _check_nonempty(dat)
    _check_finite_sample(dat, y)
    dat = _as_float(dat)
    y = float(y)
    _check_bw(bw)
    a < b || throw(ArgumentError("a must be strictly less than b, got a=$a, b=$b"))
    bw_val = bw === nothing ? _bw_nrd(dat) : Float64(bw)
    n = length(dat)
    # KDE mass in the window, P = F̂(b) − F̂(a), and KDE density at y; the KDE
    # is an equally weighted normal mixture with the bandwidth as common sd.
    if bw_val == 0
        mass = count(x -> a < x <= b, dat) / n
        den = any(==(y), dat) ? Inf : 0.0
    else
        mass = 0.0
        den = 0.0
        @inbounds for x in dat
            mass += _norm_cdf((b - x) / bw_val) - _norm_cdf((a - x) / bw_val)
            den += _norm_pdf((y - x) / bw_val) / bw_val
        end
        mass /= n
        den /= n
    end
    inside = a < y < b
    ls = -log(den)
    # R forms the score as w(y)·ls + log(P^w(y)), less log(P^w(y)) again when
    # censored. An infinite ls outside the window then gives 0·Inf, and a
    # censored score inside an empty window log(0) − log(0): NaN either way.
    if inside
        cens && iszero(mass) && return NaN
        return cens ? ls : log(mass) + ls
    else
        isfinite(ls) || return NaN
        return cens ? -log1p(-mass) : 0.0
    end
end

"""
    dss(dat::AbstractVector{<:Real}, y::Real; w=nothing)

Dawid–Sebastiani score of an ensemble forecast `dat` (a vector of `m`
simulation draws) at observation `y`:

```math
\\mathrm{DSS} = \\frac{(y - \\bar{x})^2}{s^2} + \\log s^2
```

where ``\\bar{x}`` is the sample mean and ``s^2 = \\tfrac{1}{n}\\sum_i(x_i - \\bar{x})^2``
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
"""
function dss(dat::AbstractVector{<:Real}, y::Real; w = nothing)
    _check_nonempty(dat)
    _check_finite_sample(dat, y)
    dat = _as_float(dat)
    y = float(y)
    if w === nothing
        m = mean(dat)
        # Population variance: mean(dat.^2) - mean(dat).^2  (matches R dss_edf)
        v = mean(x^2 for x in dat) - m^2
    else
        _check_member_weights(dat, w)
        W = swx = swx2 = 0.0
        @inbounds for i in eachindex(dat)
            W += w[i]
            swx += w[i] * dat[i]
            swx2 += w[i] * dat[i]^2
        end
        m = swx / W
        v = swx2 / W - m^2
    end
    return (y - m)^2 / v + log(v)
end
