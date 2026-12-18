@testitem "extreme value family scores match R scoringRules" tags = [:crps] setup = [References] begin
    using ScoringRules
    using Distributions

    atol = 1.0e-9
    # GEV Gumbel limit (shape≈0) uses quadrature in R so allow slightly looser tolerance
    rtol_gev = 1.0e-6
    rtol = 1.0e-8

    @testset "GEV" begin
        c, n = References.load("gev")
        for i in 1:n
            shape = c["shape"][i]
            loc = c["location"][i]
            sc = c["scale"][i]
            y = c["y"][i]
            ref_crps = c["crps"][i]
            ref_logs = c["logs"][i]
            ref_dss = c["dss"][i]
            # Skip rows where R produced NaN (y outside support for bounded GEV)
            isnan(ref_crps) && continue
            d = GeneralizedExtremeValue(loc, sc, shape)
            @test crps(d, y) ≈ ref_crps atol = atol rtol = rtol_gev
            (isnan(ref_logs) || isinf(ref_logs)) && continue
            @test logs(d, y) ≈ ref_logs atol = atol rtol = rtol
            (isnan(ref_dss) || isinf(ref_dss)) && continue
            @test dss(d, y) ≈ ref_dss atol = atol rtol = rtol
        end
    end

    @testset "GPD" begin
        c, n = References.load("gpd")
        for i in 1:n
            shape = c["shape"][i]
            loc = c["location"][i]
            sc = c["scale"][i]
            y = c["y"][i]
            ref_crps = c["crps"][i]
            ref_logs = c["logs"][i]
            ref_dss = c["dss"][i]
            isnan(ref_crps) && continue
            d = GeneralizedPareto(loc, sc, shape)
            @test crps(d, y) ≈ ref_crps atol = atol rtol = rtol
            (isnan(ref_logs) || isinf(ref_logs)) && continue
            @test logs(d, y) ≈ ref_logs atol = atol rtol = rtol
            (isnan(ref_dss) || isinf(ref_dss)) && continue
            @test dss(d, y) ≈ ref_dss atol = atol rtol = rtol
        end
    end
end

@testitem "GEV CRPS is accurate through the Gumbel limit" tags = [:crps] begin
    using ScoringRules
    using Distributions

    # Reference: the Gumbel CRPS, which the general closed form must approach
    # as the shape goes to zero. Values from 256-bit quadrature of the Gumbel
    # CDF. The general form cancels two terms of size 1/ξ, so the switch to
    # the Gumbel limit has to sit where both errors stay below 1e-7.
    gumbel_ref = Dict(
        0.0 => 0.322836353132628,
        1.5 => 0.652188420933944,
        -1.0 => 0.921533423488204,
        -0.1 => 0.3529361345114997,
    )
    for (y, ref) in gumbel_ref
        @test crps(GeneralizedExtremeValue(0.0, 1.0, 0.0), y) ≈ ref rtol = 1.0e-12
        for ξ in (1.0e-12, 1.0e-10, 1.0e-8, 1.0e-7, -1.0e-10, -1.0e-8)
            @test crps(GeneralizedExtremeValue(0.0, 1.0, ξ), y) ≈ ref rtol = 1.0e-7 atol = abs(ξ)
        end
    end

    # Just above the switch the general form must be in use: the Gumbel limit
    # is out by about ξ/2 there. References from the closed form at 256 bits,
    # checked against quadrature of the GEV CDF.
    general_ref = Dict(
        (3.0e-7, 0.0) => 0.322836399046942,
        (3.0e-7, -0.1) => 0.35293618046248826,
        (-3.0e-7, 0.0) => 0.322836307218332,
        (-3.0e-7, -0.1) => 0.35293608856052905,
        (1.0e-6, 0.0) => 0.32283650618041027,
        (1.0e-6, -0.1) => 0.3529362876815308,
        (-1.0e-6, 0.0) => 0.3228362000850438,
        (-1.0e-6, -0.1) => 0.3529359813416666,
        (1.0e-5, 0.0) => 0.3228378836193563,
        (1.0e-5, -0.1) => 0.3529376662207171,
        (-1.0e-5, 0.0) => 0.3228348226656915,
        (-1.0e-5, -0.1) => 0.3529346028220752,
    )
    for ((ξ, y), ref) in general_ref
        @test crps(GeneralizedExtremeValue(0.0, 1.0, ξ), y) ≈ ref rtol = 1.0e-7
    end
end

@testitem "GPD CRPS is accurate and differentiable near shape 0" tags = [:crps] begin
    using ScoringRules
    using Distributions
    using ForwardDiff: derivative

    # At shape 0 the generalised Pareto is the exponential. The tolerance
    # tracks the genuine O(shape) gap between the two, so a numerical error
    # larger than that gap still fails.
    for y in (0.5, 3.0)
        ref = crps(Exponential(1.0), y)
        @test crps(GeneralizedPareto(0.0, 1.0, 0.0), y) ≈ ref rtol = 1.0e-14
        for ξ in (1.0e-12, 1.0e-10, 1.0e-8, -1.0e-12, -1.0e-8)
            @test crps(GeneralizedPareto(0.0, 1.0, ξ), y) ≈ ref rtol =
                max(1.0e-13, 10 * abs(ξ))
        end
    end

    # The derivative in the shape must be continuous through 0. Branching on a
    # threshold, or on `ξ == 0` (false for a dual with a zero value and a
    # nonzero partial), loses the O(ξ) term the derivative is made of.
    # The reference is a 256-bit central difference in the shape, so a
    # threshold branch fails here wherever it sits.
    let g0 = derivative(x -> crps(GeneralizedPareto(0.0, 1.0, x), 0.5), 0.0)
        @test isfinite(g0)
        @test g0 ≈ 0.22122464406605863 rtol = 1.0e-9
        @test g0 ≈ derivative(x -> crps(GeneralizedPareto(0.0, 1.0, x), 0.5), 1.0e-12) rtol = 1.0e-9
    end
    for y in (0.3, 2.0, 7.0)
        @test isfinite(derivative(x -> crps(GeneralizedPareto(0.0, 1.0, x), y), 0.0))
    end
end

@testitem "an infinite observation scores Inf under every extreme-value shape" tags = [:crps] begin
    using ScoringRules
    using Distributions

    # Wherever these scores are defined (shape below 1) the forecast has a
    # finite mean, so an observation at infinity is infinitely far from it.
    # The shape-zero limits would otherwise form `-Inf + Inf` or `0 * Inf`.
    for ξ in (0.0, 1.0e-12, 1.0e-9, 0.2, -0.3), y in (Inf, -Inf)
        @test crps(GeneralizedExtremeValue(0.5, 2.0, ξ), y) == Inf
        @test crps(GeneralizedPareto(0.5, 2.0, ξ), y) == Inf
    end
    # Far above the location the Gumbel form tends to y - γ_E - log 2; it must
    # not underflow to Inf on the way.
    for ξ in (0.0, 1.0e-8, -1.0e-8, 1.0e-7), y in (745.0, 1000.0, 1.0e5)
        @test crps(GeneralizedExtremeValue(0.0, 1.0, ξ), y) ≈
            y - Base.MathConstants.eulergamma - log(2) rtol = 1.0e-12 atol = 2 * abs(ξ)
    end
    @test crps(GeneralizedExtremeValue(0.0, 0.01, 1.0e-8), 10.0) ≈
        10.0 - 0.01 * (Base.MathConstants.eulergamma + log(2)) rtol = 1.0e-12 atol = 2.0e-10
    # A finite observation so many scales away that the standardised value
    # overflows scores its distance from the location.
    for y in (1.0e300, -1.0e300)
        @test crps(GeneralizedPareto(0.0, 1.0e-10, 0.0), y) == abs(y)
        @test crps(GeneralizedExtremeValue(0.0, 1.0e-10, 0.0), y) == abs(y)
    end
    # A NaN parameter still gives NaN, as in R, rather than a valid-looking Inf.
    for y in (Inf, -Inf)
        @test isnan(crps(GeneralizedExtremeValue(NaN, 2.0, 0.2), y))
        @test isnan(crps(GeneralizedExtremeValue(0.5, 2.0, NaN), y))
        @test isnan(crps(GeneralizedPareto(NaN, 2.0, 0.2), y))
        @test isnan(crps(GeneralizedPareto(0.5, 2.0, NaN), y))
    end
end

@testitem "GEV dss moments stay accurate near the Gumbel limit" tags = [:crps] begin
    using ScoringRules
    using Distributions
    using ForwardDiff
    using SpecialFunctions: gamma

    # The GEV mean and variance are differences of gamma functions divided by
    # ξ and ξ², which cancel in Float64 as ξ → 0. Reference: the same closed
    # forms evaluated in 512-bit BigFloat, where the cancellation costs at most
    # a few dozen of ~150 digits.
    function gev_moments_big(μ, σ, ξ)
        setprecision(BigFloat, 512) do
            μb, σb, ξb = big(μ), big(σ), big(ξ)
            iszero(ξb) && return (
                μb + σb * Base.MathConstants.eulergamma, σb^2 * big(π)^2 / 6,
            )
            g1, g2 = gamma(1 - ξb), gamma(1 - 2ξb)
            return (μb + σb * (g1 - 1) / ξb, σb^2 * (g2 - g1^2) / ξb^2)
        end
    end

    ξs = [0.0]
    for e in -12:-2, s in (1, -1), c in (1.0, 3.7)
        push!(ξs, s * c * 10.0^e)
    end
    # Either side of the cutoff where the series hands over to the gamma forms.
    append!(ξs, (0.099, 0.1, 0.101, 0.2, -0.099, -0.1, -0.101, -0.2))

    for (μ, σ) in ((0.0, 1.0), (0.5, 2.0)), ξ in ξs, y in (1.3, -0.4)
        d = GeneralizedExtremeValue(μ, σ, ξ)
        mb, vb = gev_moments_big(μ, σ, ξ)
        m, v = Float64(mb), Float64(vb)
        @test ScoringRules._forecast_mean(d) ≈ m rtol = 1.0e-13
        @test ScoringRules._forecast_var(d) ≈ v rtol = 1.0e-13
        @test dss(d, y) ≈ Float64((y - mb)^2 / vb + log(vb)) rtol = 1.0e-12
    end

    # The Gumbel limit, mean μ + σγ and variance σ²π²/6: at ξ = 1e-8 the
    # cancelling gamma forms put the variance at 2.22 instead of 1.645.
    γ = 0.5772156649015329
    for (μ, σ) in ((0.0, 1.0), (0.5, 2.0))
        v = σ^2 * π^2 / 6
        ref = (1.3 - (μ + σ * γ))^2 / v + log(v)
        @test dss(GeneralizedExtremeValue(μ, σ, 0.0), 1.3) ≈ ref rtol = 1.0e-12
        for ξ in (1.0e-12, 1.0e-9, 1.0e-8, 1.0e-7, -1.0e-9)
            @test dss(GeneralizedExtremeValue(μ, σ, ξ), 1.3) ≈ ref rtol = 1.0e-6
        end
    end

    # Reference: dss_gev in R scoringRules 1.1.3, away from the limit.
    @test dss(GeneralizedExtremeValue(0.0, 1.0, 0.2), 0.3) ≈ 1.28839631495693 rtol = 1.0e-8
    @test isnan(dss(GeneralizedExtremeValue(0.0, 1.0, 0.5), 0.3))

    # Derivatives in the shape at ξ = 0, against the Taylor coefficients of the
    # moments there: d mean/dξ = σ(γ² + π²/6)/2 and d var/dξ = σ²(γπ²/3 + 2ζ(3)).
    ζ3 = 1.2020569031595942
    σ = 2.0
    dm = ForwardDiff.derivative(ξ -> ScoringRules._forecast_mean(GeneralizedExtremeValue(0.5, σ, ξ)), 0.0)
    dv = ForwardDiff.derivative(ξ -> ScoringRules._forecast_var(GeneralizedExtremeValue(0.5, σ, ξ)), 0.0)
    @test dm ≈ σ * (γ^2 + π^2 / 6) / 2 rtol = 1.0e-12
    @test dv ≈ σ^2 * (γ * π^2 / 3 + 2ζ3) rtol = 1.0e-12
    g = ForwardDiff.gradient(p -> dss(GeneralizedExtremeValue(p[1], p[2], p[3]), 1.3), [0.5, σ, 0.0])
    @test all(isfinite, g)

    # Second derivative of the mean in the shape, at and next to ξ = 0, against
    # the Taylor coefficient: Γ(1−ξ) = exp(γξ + ζ(2)ξ²/2 + ζ(3)ξ³/3 + …), so
    # d² mean/dξ² at 0 is 2σ(γ³/6 + γζ(2)/2 + ζ(3)/3).
    d2m_ref = 2σ * (γ^3 / 6 + γ * (π^2 / 6) / 2 + ζ3 / 3)
    d2m(ξ0) = ForwardDiff.derivative(
        x -> ForwardDiff.derivative(
            ξ -> ScoringRules._forecast_mean(GeneralizedExtremeValue(0.5, σ, ξ)), x
        ),
        ξ0,
    )
    @test d2m(0.0) ≈ d2m_ref rtol = 1.0e-12
    @test d2m(1.0e-300) ≈ d2m_ref rtol = 1.0e-12
    @test d2m(1.0e-17) ≈ d2m_ref rtol = 1.0e-12

    # Derivatives in the shape stay accurate away from ξ = 0 too, in Float32 as
    # in Float64: `expm1(q)/q` would differentiate by cancellation there.
    for ξ in (1.8e-5, 1.0e-4, 2.6e-3, -0.05)
        for f in (ScoringRules._forecast_mean, ScoringRules._forecast_var)
            d1(T) = ForwardDiff.derivative(x -> f(GeneralizedExtremeValue(T(0.5), T(2), x)), T(ξ))
            d2(T) = ForwardDiff.derivative(
                y -> ForwardDiff.derivative(x -> f(GeneralizedExtremeValue(T(0.5), T(2), x)), y), T(ξ),
            )
            @test d1(Float32) ≈ d1(Float64) rtol = 1.0e-5
            @test d2(Float32) ≈ d2(Float64) rtol = 1.0e-3
        end
    end

    # A Float32 forecast keeps Float32 moments, on either side of the cutoff.
    for ξ in (0.01f0, -0.05f0, 0.3f0)
        d32 = GeneralizedExtremeValue(0.0f0, 1.0f0, ξ)
        @test dss(d32, 1.3f0) isa Float32
        @test dss(d32, 1.3f0) ≈ dss(GeneralizedExtremeValue(0.0, 1.0, Float64(ξ)), 1.3) rtol = 1.0e-5
    end

    # A Float16 forecast is too narrow for the variance series, whose later
    # coefficients exceed floatmax(Float16): it is summed in Float32 and
    # rounded back, so the score stays finite and Float16 on either side of the
    # cutoff, under ForwardDiff too.
    for ξ in (Float16(0), Float16(0.01), Float16(-0.05), Float16(0.2))
        d16 = GeneralizedExtremeValue(Float16(0), Float16(1), ξ)
        @test dss(d16, Float16(1.3)) isa Float16
        @test isfinite(dss(d16, Float16(1.3)))
        @test dss(d16, Float16(1.3)) ≈ dss(GeneralizedExtremeValue(0.0, 1.0, Float64(ξ)), 1.3) rtol = 1.0e-2
        g16 = ForwardDiff.gradient(p -> dss(GeneralizedExtremeValue(p...), Float16(1.3)), Float16[0, 1, ξ])
        g64 = ForwardDiff.gradient(p -> dss(GeneralizedExtremeValue(p...), 1.3), [0.0, 1.0, Float64(ξ)])
        @test g16 ≈ g64 rtol = 2.0e-2
    end

    # A BigFloat forecast keeps its own precision: against the 512-bit closed
    # forms, well past what a Float64 series could reach.
    setprecision(BigFloat, 256) do
        for ξ in (big"0.05", big"-0.1", big"1e-3")
            dbig = GeneralizedExtremeValue(big"0.5", big"2.0", ξ)
            mb, vb = setprecision(BigFloat, 512) do
                g1, g2 = gamma(1 - big(ξ)), gamma(1 - 2big(ξ))
                (big"0.5" + 2 * (g1 - 1) / big(ξ), 4 * (g2 - g1^2) / big(ξ)^2)
            end
            @test ScoringRules._forecast_mean(dbig) ≈ mb rtol = 1.0e-60
            @test ScoringRules._forecast_var(dbig) ≈ vb rtol = 1.0e-60
        end
    end
end

@testitem "GEV CRPS has the right shape derivative in the Gumbel branch" tags = [:crps] begin
    using ScoringRules
    using Distributions
    using ForwardDiff: derivative

    f(y, ξ) = crps(GeneralizedExtremeValue(0.0, 1.0, ξ), y)
    function slope(y)
        cd(h) = (f(y, h) - f(y, -h)) / (2h)
        return (4 * cd(1.0e-3) - cd(2.0e-3)) / 3
    end
    for y in (-20.0, -4.5, -3.5, -2.0, -0.5, 0.0, 0.7, 3.0, 10.0, 40.0), ξ in (0.0, 1.0e-9, -1.0e-9, 1.0e-7)
        @test derivative(s -> f(y, s), ξ) ≈ slope(y) atol = 1.0e-5
    end
    for y in (-2.0, 0.0, 1.5), ξ in (1.0e-7, -1.0e-7)
        @test f(y, ξ) ≈ f(y, 0.0) + ξ * slope(y) atol = 1.0e-10
    end
    # Very large y: the slope tends to -K and must stay finite.
    γ = Base.MathConstants.eulergamma
    K = ((γ^2 + π^2 / 6) + 2 * γ * log(2) + log(2)^2) / 2
    for ξ in (0.0, 1.0e-9)
        @test isfinite(f(1.0e200, ξ))
        @test derivative(s -> f(1.0e200, s), ξ) ≈ -K rtol = 1.0e-8
    end
end
