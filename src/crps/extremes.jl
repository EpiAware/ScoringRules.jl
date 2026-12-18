# CRPS for the generalised extreme value (GEV) and generalised Pareto (GPD)
# distributions. Ported from R scoringRules `scores_gev.R` and `scores_gpd.R`
# (Jordan, Krüger, Lerch, Allen; GPL-2.0-or-later).
#
# Parameter conventions follow Distributions.jl:
#   GeneralizedExtremeValue(μ, σ, ξ)  — location μ, scale σ, shape ξ
#   GeneralizedPareto(μ, σ, ξ)        — location μ, scale σ, shape ξ
#
# Dependencies (in the module): SpecialFunctions gamma, digamma, expinti;
#   EpiAwareADTools cdf_ad_safe (the Gamma CDF, dual-safe in shape and x).

# `log1p(ξz)/ξ`, the exponent of the generalised Pareto survival function,
# continued to its limit `z` at ξ = 0 through the series
# `z − ξz²/2 + ξ²z³/3 − …`.
#
# `log1p` rather than `log(1 + ξz)`: the latter loses the whole of `ξz` to
# rounding for a small shape, and dividing by `ξ` then multiplies that error by
# 1/ξ (relative error 2·10⁻⁴ at ξ = 10⁻¹²). The series rather than a branch on
# `ξ == 0`: equality is false for a dual with a zero value and a nonzero
# partial, so under automatic differentiation the branch is not taken and
# `exp(-0/0)` makes both the value and the gradient `NaN`. The series is right
# in both, and its truncation error at the cutoff is below 10⁻¹⁷ relative.
@inline function _log1p_over(ξ::Real, z::Real)
    u = ξ * z
    abs(u) < 1.0e-4 && return z * (1 - u / 2 + u^2 / 3 - u^3 / 4)
    return log1p(u) / ξ
end

# ---------------------------------------------------------------------------
# GEV
# ---------------------------------------------------------------------------

# d/dξ of the standardised GEV CRPS at ξ = 0, for the observation `y`.
# Mapping the GEV to a Gumbel variable S through x = (e^{ξS} − 1)/ξ turns the
# CRPS integral into one over the Gumbel cdf, whose ξ-derivative at 0 reduces to
# `∫_y^∞ s² g(s) ds − E[(S + ln 2)²]/2` with g the Gumbel density. With u = e^{-y}
# the integral is `∫_0^u ln²t e^{-t} dt = e^{-u} Σ_m u^m/m! [(ln u − H_m)² + H2_m]`,
# with H_m and H2_m the harmonic sums of 1/j and 1/j². Every term is positive,
# so there is no cancellation. Beyond u = 60 the sum is E[S²] to rounding.
function _gev_gumbel_shape_slope(y::Real)
    T = float(typeof(y))
    ln2 = log(T(2))
    γ = -digamma(one(T))
    ES2 = γ^2 + T(π)^2 / 6
    K = (ES2 + 2 * γ * ln2 + ln2^2) / 2
    u = exp(-y)
    u > 60 && return ES2 - K
    lnu = -y
    term = u * exp(-u)           # e^{-u} u^m / m! at m = 1
    H = one(T)
    H2 = one(T)
    total = term * ((lnu - H)^2 + H2)
    m = 1
    while m < u || term > eps(T) * total
        m += 1
        term *= u / m
        H += 1 / T(m)
        H2 += 1 / T(m)^2
        total += term * ((lnu - H)^2 + H2)
    end
    return total - K
end

"""
CRPS of a GEV(location, scale, shape) forecast at observation `y`,
in closed form (Friederichs & Thorarinsdottir 2012). Shape must be < 1.

The Gumbel limit (|shape| below `_SHAPE_ATOL`) is handled analytically via
the exponential integral Ei, plus the first-order term in the shape.
"""
function _crps_gev(y::Real, shape::Real, location::Real = 0.0, scale::Real = 1.0)
    scale < 0 && return oftype(float(y), NaN)
    shape >= 1 && return oftype(float(y), NaN)
    y_std = (y - location) / scale   # standardised observation

    # With shape below 1 the mean is finite, so an observation infinitely many
    # scales away scores its distance from the forecast, which is then all of
    # the score. Testing `y_std` covers an infinite `y` and an overflowing
    # ratio alike; the Gumbel form would meet either as `-Inf + Inf`. Built
    # from the parameters so that a NaN among them still gives NaN.
    isinf(y_std) && return abs(y - location) + 0 * scale * shape

    out = if abs(shape) < _SHAPE_ATOL && y_std > 30
        # Gumbel limit far above the location, where `exp(-y_std)` would
        # underflow: Ei(-t) = γ_E + log t - t + O(t²) gives
        # out = y_std - γ_E - log 2 + 2·exp(-y_std), exact to 1e-28 relative.
        y_std + digamma(one(float(y_std))) - log(oftype(float(y_std), 2)) +
            2 * exp(-y_std) + shape * _gev_gumbel_shape_slope(y_std)
    elseif abs(shape) < _SHAPE_ATOL
        # Gumbel limit: use exponential integral Ei
        # out = -y_std + γ_E - log 2 - 2·Ei(-exp(-y_std))
        # where γ_E = -digamma(1)
        -y_std - digamma(one(float(y_std))) - log(oftype(float(y_std), 2)) -
            2 * expinti(-exp(-y_std)) + shape * _gev_gumbel_shape_slope(y_std)
    else
        # General case
        x_inner = 1 + shape * y_std
        # When x_inner ≤ 0 the R code sets it to 0 before computing the
        # fractional power; Julia's 0^p replicates this correctly:
        #   shape > 0 → exponent -1/shape < 0 → 0^(neg) = Inf
        #   shape < 0 → exponent -1/shape > 0 → 0^(pos) = 0
        x = (x_inner <= 0 ? zero(float(y_std)) : x_inner)^(-1 / shape)
        c1 = 2 * exp(-x) - 1
        g = gamma(1 - shape)
        # pgamma(x, 1-shape) = P(1-shape, x) = cdf(Gamma(1-shape, 1), x), via
        # cdf_ad_safe: a direct gamma_inc call is not Dual-safe in its shape
        # argument (1-shape), which depends on `shape` here (#11).
        p = cdf_ad_safe(Gamma(1 - shape, 1.0), x)
        (y_std + 1 / shape) * c1 + g / shape * (2 * p - 2^shape)
    end
    return scale * out
end

crps(d::GeneralizedExtremeValue, y::Real) = _crps_gev(y, d.ξ, d.μ, d.σ)

# ---------------------------------------------------------------------------
# GPD
# ---------------------------------------------------------------------------

"""
CRPS of a GPD(location, scale, shape) forecast at observation `y`,
in closed form (Friederichs & Thorarinsdottir 2012). Shape must be < 1.

The exponential limit is exact at `shape == 0`, and `log1p` carries the general
expression continuously into it, so no threshold is needed between them. Shapes
close to 1, where `2/(1-ξ)·(1-x^{1-ξ})` cancels, lose accuracy, as in R.

`mass` is an optional point mass at the location (lower boundary); it is
retained for internal use but not exposed through the Distributions dispatch.
"""
function _crps_gpd(
        y::Real, shape::Real,
        location::Real = 0.0, scale::Real = 1.0,
        mass::Real = 0.0
    )
    scale < 0 && return oftype(float(y), NaN)
    shape >= 1 && return oftype(float(y), NaN)
    (mass < 0 || mass > 1) && return oftype(float(y), NaN)
    z = (y - location) / scale   # standardised observation

    # As for the GEV. At shape zero the exponent would otherwise form `0 * Inf`.
    isinf(z) && return abs(y - location) + 0 * scale * shape * mass

    # Survival function of the standardised GPD, (1 + ξz)^(−1/ξ).
    x = if 1 + shape * z <= 0
        # Match R, which clips 1 + shape·z at 0 before the fractional power:
        # that gives 0^(-1/shape) = Inf below the support for shape > 0 (and
        # the clip from above then makes it 1) and 0 above it for shape < 0.
        shape > 0 ? one(float(z)) : zero(float(z))
    else
        exp(-_log1p_over(shape, z))
    end
    # x represents the survival function value; clip from above at 1
    x = min(x, one(x))

    a = 1 - mass
    b = 1 - shape

    return abs(y - location) - scale * a * (2 / b * (1 - x^b) - a / (2 - shape))
end

crps(d::GeneralizedPareto, y::Real) = _crps_gpd(y, d.ξ, d.μ, d.σ)
