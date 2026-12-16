# Closed-form CRPS for four discrete families: Poisson, NegativeBinomial,
# Binomial, and Hypergeometric.
#
# Ported from R scoringRules v1.1.3 (GPL-2):
#   scores_pois.R, scores_nbinom.R, scores_binom.R, scores_hyper.R
# by Alexander I. Jordan, Fabian Krüger, Sebastian Lerch and Sam Allen.
#
# Module-level imports required (in addition to those already in ScoringRules.jl):
#   using SpecialFunctions: besselix       (for Poisson)
#   using EpiAwareADTools: cdf_ad_safe, ccdf_ad_safe, primal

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
# Fixed 64-point Gauss-Legendre nodes/weights on [0, 1] for the positive Euler
# integral of `_₂F₁(a, 1/2; 2; z)` at `z <= 0`, avoiding `HypergeometricFunctions`
# integer checks (`Int(Dual)`) and large-`a` cancellation.
function _gauss_legendre_unit(n::Int)
    x = Vector{Float64}(undef, n)
    w = Vector{Float64}(undef, n)
    m = (n + 1) ÷ 2
    for i in 1:m
        z = cos(pi * (i - 0.25) / (n + 0.5))
        pp = 0.0
        for _ in 1:20
            p1, p2 = 1.0, 0.0
            for j in 1:n
                p3 = p2
                p2 = p1
                p1 = ((2 * j - 1) * z * p2 - (j - 1) * p3) / j
            end
            pp = n * (z * p1 - p2) / (z^2 - 1)
            dz = p1 / pp
            z -= dz
            abs(dz) < 1.0e-15 && break
        end
        x[i] = 0.5 * (1 - z)
        x[n + 1 - i] = 0.5 * (1 + z)
        wi = 1.0 / ((1 - z^2) * pp^2)
        w[i] = wi
        w[n + 1 - i] = wi
    end
    return Tuple(x), Tuple(w)
end

const _GL_NODES_64, _GL_WEIGHTS_64 = _gauss_legendre_unit(64)

# AD-safe `₂F₁(a, 1/2; 2; z)` for `a > 1`, `z <= 0`. Uses the Maclaurin series
# only where `|z| <= 0.25 && |a * z| <= 1` (strictly decreasing positive/
# alternating terms with `0.25^60 < 1e-36` across all `a > 1`); otherwise
# evaluates the positive Euler integral under `t = sinh(α * s) / sqrt(-z)`
# (`1 - z * t^2 = cosh^2(...)`) over the active support `[0, min(α, v_cap)]`.
function _nbinom_2f1(a::Real, z::Real)
    T = float(promote_type(typeof(a), typeof(z)))
    ap = primal(a)
    zp = primal(z)
    if abs(zp) <= 0.25 && abs(ap * zp) <= 1.0
        s = one(T)
        term = one(T)
        half = T(0.5)
        two = T(2)
        for n in 0:60
            term *= (a + n) * (half + n) * z / ((two + n) * (n + 1))
            s += term
        end
        return s
    end
    rnz = sqrt(-z)
    alpha = asinh(rnz)
    # Use the cancellation-free identity `1 - (sinh(v)/sinh(alpha))^2 =
    # (sinh(alpha - v)/rnz) * (cosh(v) + coth(alpha)*sinh(v))` so `v` near
    # `alpha` never rounds `1 - t^2` to `0.0f0` in `Float32` AD.
    coth_alpha = sqrt(one(T) + inv(-z))
    # Truncate smoothly where `cosh(v)^(1 - 2a) < 1e-20` when `a` is large;
    # keep `(1 - u^2)` mapping whenever integrating all the way to `alpha`.
    v_cap = acosh(exp(46.0 / max(1.0, 2 * Float64(ap) - 1)))
    alphap = asinh(sqrt(float(max(zero(zp), -zp))))
    acc = zero(T)
    if v_cap < Float64(alphap)
        vmax = T(v_cap)
        for i in 1:64
            v = vmax * T(_GL_NODES_64[i])
            dv = alpha - v
            root_factor = sqrt((sinh(dv) / rnz) * (cosh(v) + coth_alpha * sinh(v)))
            acc += T(_GL_WEIGHTS_64[i]) * root_factor * exp((1 - 2 * a) * log1p(2 * sinh(v / 2)^2))
        end
        return (T(4) / T(pi)) * (vmax / rnz) * acc
    end
    for i in 1:64
        u = T(_GL_NODES_64[i])
        dv = alpha * u^2
        v = alpha - dv
        root_factor = sqrt((sinh(dv) / rnz) * (cosh(v) + coth_alpha * sinh(v)))
        acc += T(_GL_WEIGHTS_64[i]) * root_factor *
            exp((1 - 2 * a) * log1p(2 * sinh(v / 2)^2)) * (2 * u)
    end
    return (T(4) / T(pi)) * (alpha / rnz) * acc
end

"""
CRPS of a `NegativeBinomial(size, prob)` forecast, in closed form.

Both incomplete-beta CDF evaluations route through `EpiAwareADTools.cdf_ad_safe`
and the hypergeometric term uses `_nbinom_2f1` so `size` and `prob` differentiate
cleanly across all supported AD backends.
"""
function _crps_nbinom(y::Real, size::Real, prob::Real)
    T = float(promote_type(typeof(y), typeof(size), typeof(prob)))
    isnan(y) && return (y + size + prob) * convert(T, NaN)
    isinf(y) && return abs(y - size * (1 - prob) / prob)
    k = floor(primal(y))
    cdf1 = k < 0 ? zero(T) : convert(T, cdf_ad_safe(Beta(size, k + 1), prob))
    cdf2 = k < 1 ? zero(T) : convert(T, cdf_ad_safe(Beta(size + 1, k), prob))
    c1 = y * (2 * cdf1 - 1)
    c2 = (1 - prob) / prob^2
    c3 = prob * (2 * cdf2 - 1) + _nbinom_2f1(size + 1, -4 * c2)
    return c1 - size * c2 * c3
end

crps(d::NegativeBinomial, y::Real) = _crps_nbinom(y, d.r, d.p)

# ── Binomial ───────────────────────────────────────────────────────────────
# Finite sum over the full support {0, …, n}, translating crps_binom in
# scores_binom.R.  The formula `2 * Σ w*(𝟙{y < x} - a)*(x - y)` with
# `a = F(x) - 0.5*w` accumulates the CDF in one O(n) pass.
"""
CRPS of a `Binomial(n, p)` forecast, via finite sum over the support.
"""
function _crps_binom(y::Real, size::Integer, prob::Real)
    T = float(promote_type(typeof(y), typeof(prob)))
    isnan(y) && return (y + prob) * convert(T, NaN)
    isinf(y) && return abs(y - size * prob)
    s = zero(T)
    F = zero(T)
    d = Binomial(size, prob; check_args = false)
    for x in 0:size
        w = convert(T, pdf(d, x))
        F += w
        a = F - w / 2
        s += w * ((y < x ? one(T) : zero(T)) - a) * (x - y)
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
    T = float(typeof(y))
    isnan(y) && return y * convert(T, NaN)
    isinf(y) && return abs(y - T(k * m) / (m + n))
    # Distributions.Hypergeometric(s, f, n_draws): s=white, f=black, n_draws=k
    d = Hypergeometric(m, n, k)
    xlo = max(0, k - n)
    xhi = min(k, m)
    s = zero(T)
    F = zero(T)
    for x in xlo:xhi
        w = convert(T, pdf(d, x))
        F += w
        a = F - w / 2
        s += w * ((y < x ? one(T) : zero(T)) - a) * (x - y)
    end
    return 2 * s
end

# Distributions.Hypergeometric(s, f, n): s=successes(white), f=failures(black), n=draws
crps(d::Hypergeometric, y::Real) = _crps_hyper(y, d.ns, d.nf, d.n)
