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
    )
    for (y, ref) in gumbel_ref
        @test crps(GeneralizedExtremeValue(0.0, 1.0, 0.0), y) ≈ ref rtol = 1.0e-12
        for ξ in (1.0e-12, 1.0e-10, 1.0e-8, 1.0e-7, -1.0e-10, -1.0e-8)
            @test crps(GeneralizedExtremeValue(0.0, 1.0, ξ), y) ≈ ref rtol = 1.0e-7
        end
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
    let g0 = derivative(x -> crps(GeneralizedPareto(0.0, 1.0, x), 0.5), 0.0)
        @test isfinite(g0)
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
end
