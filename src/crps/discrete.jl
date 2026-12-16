# Closed-form CRPS for four discrete families: Poisson, NegativeBinomial,
# Binomial, and Hypergeometric.
#
# Ported from R scoringRules v1.1.3 (GPL-2):
#   scores_pois.R, scores_nbinom.R, scores_binom.R, scores_hyper.R
# by Alexander I. Jordan, Fabian Krüger, Sebastian Lerch and Sam Allen.
#
# Module-level imports required (in addition to those already in ScoringRules.jl):
#   using SpecialFunctions: besselix     (for Poisson)
#   using HypergeometricFunctions: _₂F₁ (for NegativeBinomial; already imported)
#   using LinearAlgebra: eigen, SymTridiagonal (its quadrature rule)

# ── Poisson ────────────────────────────────────────────────────────────────
# Formula from Jordan et al. (2019), translating crps_pois in scores_pois.R.
# R's `besselI(x, nu, expon.scaled = TRUE)` is `besselix(nu, x)`.

# Large-argument expansion exp(-x) I_ν(x) ≈ (2πx)^(-1/2) Σₖ cₖ with c₀ = 1 and
# cₖ = cₖ₋₁ ((2k-1)² - 4ν²) / (8kx).
const _BESSEL_ASYMPTOTIC_MIN = 1.0e6

function _besselix_asymptotic(nu::Integer, x::Real)
    term = one(float(x))
    total = term
    for k in 1:10
        term *= ((2k - 1)^2 - 4nu^2) / (8k * x)
        total += term
    end
    return total / sqrt(2 * pi * x)
end

# Poisson mass by Loader's saddle-point form, without the cancellation in `logpdf`.
function _poispdf_large(k::Real, lambda::Real)
    d = k - lambda
    if abs(d) < 0.1 * (k + lambda)
        v = d / (k + lambda)
        s = d * v
        ej = 2k * v
        v2 = v^2
        for j in 1:200
            ej *= v2
            s1 = s + ej / (2j + 1)
            s1 == s && break
            s = s1
        end
    else
        s = k * log(k / lambda) + lambda - k
    end
    stirlerr = 1 / (12k) - 1 / (360 * float(k)^3)
    return exp(-stirlerr - s) / sqrt(2 * pi * k)
end

"""
CRPS of a `Poisson(λ)` forecast, in closed form.

The Poisson CDF is `F(y) = P(Y ≤ ⌊y⌋) = Q(⌊y⌋+1, λ) = ccdf(Gamma(⌊y⌋+1, 1), λ)`,
and `0` for `y < 0` (empty support — matching R's `crps_pois`). Routed through
`ccdf_ad_safe` so `λ` stays differentiable: the stock `cdf(::Poisson)` reaches
`gamma_inc`, which has no method for a Dual shape argument (#11). `ccdf_ad_safe`
returns `Q` directly rather than `1 - P`, keeping the far upper tail accurate.
"""
function _crps_pois(y::Real, lambda::Real)
    # As in R: NaN propagates, and an infinite observation is infinitely far
    # from a forecast with a finite mean. Both are built from `y` and `λ` so
    # that a dual number keeps NaN partials, or the slope of `|y - λ|`.
    isnan(y) && return (y + lambda) * oftype(float(y), NaN)
    isinf(y) && return abs(y - lambda)
    T = typeof(float(y) * float(lambda))
    k = floor(y + 1)
    poiscdf = k <= 0 ? oftype(float(lambda), 0) : ccdf_ad_safe(Gamma(k, 1.0), lambda)
    c1 = (y - lambda) * (2 * poiscdf - 1)
    x = 2 * lambda
    n = floor(y)
    pmf = if n < 0 || (x < _BESSEL_ASYMPTOTIC_MIN && n >= 9.0e18)
        zero(T)
    elseif x < _BESSEL_ASYMPTOTIC_MIN || n < 1000
        pdf(Poisson(lambda), Int(n))
    else
        _poispdf_large(n, lambda)
    end
    bessel(nu) = x < _BESSEL_ASYMPTOTIC_MIN ? besselix(nu, x) : _besselix_asymptotic(nu, x)
    c2 = 2 * pmf - (bessel(0) + bessel(1))
    return c1 + lambda * c2
end

crps(d::Poisson, y::Real) = _crps_pois(y, d.λ)

# ── Negative binomial ──────────────────────────────────────────────────────
# Formula from Jordan et al. (2019), translating crps_nbinom in scores_nbinom.R.
#
# Parameter mapping:
#   R `pnbinom(y, size, prob)` ↔ Distributions `NegativeBinomial(size, prob)`
#   where `prob` is the probability of SUCCESS on each Bernoulli trial.
#   Distributions.NegativeBinomial(r, p): r = size (number of successes),
#   p = prob (success probability); mean = r*(1-p)/p.
#
# The hypergeometric factor is `₂F₁(size+1, ½; 2; −4·c2)`, from `_f21_nbinom`.

# `₂F₁(a, ½; 2; −Z)` for `Z ≥ 0`.
#
# `HypergeometricFunctions` is within 5e-14 of the two sums below for
# `a < 9`, for `a < 16` with `Z ≥ 2`, and wherever `a·Z < 6`. That covers
# sizes below 8, sizes below 15 with a `prob` below about 0.73, and a `prob`
# near one. Past that it loses digits fast. Relative to a 160-bit reference,
# its error in the factor reaches about 2e-10 near `a = 16, Z = 0.72` among
# `a < 16`; along `a·Z = 20` it is 1.4e-6 at `a = 30`, 1.6e-9 at `a = 100`
# and 2.7e-10 at `a = 1000`; it is 1.5e2 at `a = 61, Z = 0.56`, and NaN from
# `a ≈ 100` at the `Z ≈ 31` of a `prob = 0.3` forecast. There the factor is
# taken by one of two sums whose terms are all positive. The closed form needs it to full
# relative accuracy: it subtracts terms of the size of the variance to leave
# a score of the size of the standard deviation. Below `a = 16` the sums are
# used only for `Z < 2`, where the series loses its digits; at larger `Z` they
# would be no more accurate and take thousands of terms.
function _f21_nbinom(a::Real, Z::Real)
    (a >= 9 && a * Z >= 6 && (a >= 16 || Z < 2)) || return _₂F₁(a, 0.5, 2.0, -Z)
    return a * log1p(Z) >= 36 ? _f21_nbinom_laguerre(a, Z) : _f21_nbinom_pfaff(a, Z)
end

# Gauss–Laguerre rule for the weight `v^{-1/2} e^{-v}` on `(0, ∞)`, by
# Golub–Welsch. Twenty nodes put the factor within 2e-15 of a 128-bit
# reference wherever `_f21_nbinom` uses it.
function _gauss_laguerre_half(n::Integer)
    alpha = -0.5
    jacobi = SymTridiagonal(
        [2k + alpha + 1 for k in 0:(n - 1)], [sqrt(k * (k + alpha)) for k in 1:(n - 1)]
    )
    nodes, vectors = eigen(jacobi)
    return nodes, sqrt(π) .* vectors[1, :] .^ 2
end
const _LAGUERRE_HALF = _gauss_laguerre_half(20)

# From the Euler integral
#
#   ₂F₁(a, ½; 2; −Z) = (2/π) ∫₀¹ t^{−1/2} (1−t)^{1/2} (1 + Zt)^{−a} dt,
#
# substituting `v = a·log1p(Zt)` turns `(1 + Zt)^{−a}` into `e^{−v}` and the
# `t^{−1/2}` endpoint into `v^{−1/2}`:
#
#   ₂F₁ = 2 / (π √(aZ)) ∫₀^V v^{−1/2} e^{−v} h(v/a) dv,
#   h(u) = √(u / expm1(u)) · e^u · √(1 − expm1(u)/Z),   V = a·log1p(Z).
#
# `h` is smooth on the scale of `a`, and the integrand is zero past `V`, where
# its square-root edge is weighted by `e^{−V}`. From `V = 36` that edge is
# below `eps` and the rule above integrates the rest exactly to rounding,
# whatever the size: the cost is twenty evaluations of `h`.
function _f21_nbinom_laguerre(a::Real, Z::Real)
    nodes, weights = _LAGUERRE_HALF
    s = zero(float(a) * float(Z))
    for i in eachindex(nodes)
        u = nodes[i] / a
        e = expm1(u)
        e < Z || continue
        s += weights[i] * sqrt(u / e) * exp(u) * sqrt(1 - e / Z)
    end
    # `√a·√Z` rather than `√(aZ)`, since `a·Z` overflows for a `prob` below
    # about 1.5e-154·√a while `Z` itself is still finite.
    return 2 * s / (π * sqrt(a) * sqrt(Z))
end

# Pfaff's transformation, `₂F₁(a, ½; 2; −Z) = (1+Z)^{−a} ₂F₁(a, 3/2; 2; w)`
# with `w = Z/(1+Z)`, whose series has positive terms. It needs about
# `a·Z + 37(1+Z)` of them, a few hundred where `_f21_nbinom` uses it
# (`Z < 8.5` from `a ≥ 16` and `a·log1p(Z) < 36`, or `Z < 2`).
function _f21_nbinom_pfaff(a::Real, Z::Real)
    w = Z / (1 + Z)
    t = one(float(a) * float(Z))
    s = t
    k = 0
    while true
        t *= (a + k) * (k + 1.5) / ((k + 2) * (k + 1)) * w
        s1 = s + t
        s1 == s && break
        s = s1
        k += 1
    end
    return s * exp(-a * log1p(Z))
end

"""
CRPS of a `NegativeBinomial(size, prob)` forecast, in closed form.
"""
function _crps_nbinom(y::Real, size::Real, prob::Real)
    c1 = y * (2 * cdf(NegativeBinomial(size, prob), y) - 1)
    c2 = (1 - prob) / prob^2
    # pnbinom(y-1, size+1, prob) is the CDF of NB(size+1, prob) at y-1
    c3 = (
        prob * (2 * cdf(NegativeBinomial(size + 1, prob), y - 1) - 1)
            +
            _f21_nbinom(size + 1, 4 * c2)
    )
    return c1 - size * c2 * c3
end

crps(d::NegativeBinomial, y::Real) = _crps_nbinom(y, d.r, d.p)

# ── Binomial ───────────────────────────────────────────────────────────────
# Finite sum over the full support {0, …, n}, translating crps_binom in
# scores_binom.R.  The formula `2 * Σ w*(𝟙{y < x} - a)*(x - y)` with
# `a = F(x) - 0.5*w` is the energy-score representation for a finite
# discrete distribution.
"""
CRPS of a `Binomial(n, p)` forecast, via finite sum over the support.
"""
function _crps_binom(y::Real, size::Integer, prob::Real)
    s = 0.0
    for x in 0:size
        w = pdf(Binomial(size, prob), x)
        a = cdf(Binomial(size, prob), x) - 0.5 * w
        s += w * ((y < x ? 1.0 : 0.0) - a) * (x - y)
    end
    return 2 * s
end

crps(d::Binomial, y::Real) = _crps_binom(y, d.n, d.p)

# ── Hypergeometric ─────────────────────────────────────────────────────────
# Finite sum over the support {max(0, k-n), …, min(k, m)}, translating
# crps_hyper in scores_hyper.R.
#
# Parameter mapping:
#   R `phyper(y, m, n, k)`:       m = #white balls, n = #black balls, k = #draws
#   Distributions `Hypergeometric(s, f, n)`: s = successes (white),
#                                             f = failures  (black), n = draws
#   so: s ↔ m,  f ↔ n,  n(draws) ↔ k.
#
# Function signature preserves the R convention (m, n, k) for clarity.
"""
CRPS of a `Hypergeometric(m, n, k)` forecast, via finite sum over the support.
Here `m` = number of white balls, `n` = number of black balls, `k` = draws
(matching R's `phyper` / `crps_hyper` convention).
"""
function _crps_hyper(y::Real, m::Integer, n::Integer, k::Integer)
    # Distributions.Hypergeometric(s, f, n_draws): s=white, f=black, n_draws=k
    d = Hypergeometric(m, n, k)
    xlo = max(0, k - n)
    xhi = min(k, m)
    s = 0.0
    for x in xlo:xhi
        w = pdf(d, x)
        a = cdf(d, x) - 0.5 * w
        s += w * ((y < x ? 1.0 : 0.0) - a) * (x - y)
    end
    return 2 * s
end

# Distributions.Hypergeometric(s, f, n): s=successes(white), f=failures(black), n=draws
crps(d::Hypergeometric, y::Real) = _crps_hyper(y, d.ns, d.nf, d.n)
