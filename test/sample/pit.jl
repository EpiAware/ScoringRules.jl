@testitem "pit of distributions" begin
    using Distributions, Random, ScoringRules

    p = cdf(Normal(1, 2), 0.5)
    @test pit(Normal(1, 2), 0.5) == (p, p)
    lo, hi = pit(Poisson(3), 2)
    @test lo ≈ cdf(Poisson(3), 1)
    @test hi ≈ cdf(Poisson(3), 2)
    @test hi - lo ≈ pdf(Poisson(3), 2)
    @test pit(Poisson(3), 0) == (0.0, cdf(Poisson(3), 0))
    # Away from an atom the PMF is zero: no range.
    @test pit(Poisson(3), 2.5) == (cdf(Poisson(3), 2.5), cdf(Poisson(3), 2.5))
    # Atoms need not be integers.
    dnp = DiscreteNonParametric([0.5, 1.5, 2.5], [0.2, 0.3, 0.5])
    @test all(pit(dnp, 1.5) .≈ (0.2, 0.5))
    lo, hi = pit(Binomial(10, 0.3), 4)
    @test hi - lo ≈ pdf(Binomial(10, 0.3), 4)

    # Censored distributions have atoms at their bounds.
    c = censored(Normal(), -1.0, 1.0)
    @test all(pit(c, 1.0) .≈ (cdf(Normal(), 1.0), 1.0))
    @test all(pit(c, -1.0) .≈ (0.0, cdf(Normal(), -1.0)))
    @test pit(c, 0.0) == (cdf(c, 0.0), cdf(c, 0.0))
    @test all(pit(censored(Normal(); upper = 1.0), 1.0) .≈ (cdf(Normal(), 1.0), 1.0))

    rng = Xoshiro(1)
    lo, hi = pit(Poisson(3), 2)
    draws = [pit(Poisson(3), 2; randomise = true, rng) for _ in 1:200]
    @test all(lo .<= draws .<= hi)
    @test length(unique(draws)) > 100
    @test pit(Normal(), 0.3; randomise = true, rng) == cdf(Normal(), 0.3)
    @test pit(Poisson(3), 2; randomise = true, rng = Xoshiro(2)) ==
        pit(Poisson(3), 2; randomise = true, rng = Xoshiro(2))
end

@testitem "pit of samples" begin
    using Random, ScoringRules

    @test pit([1.0, 2.0, 2.0, 3.0], 2.0) == (0.25, 0.75)
    @test pit([1.0, 2.0, 3.0, 4.0], 2.5) == (0.5, 0.5)
    @test pit([1, 2, 3], 0) == (0.0, 0.0)
    @test pit([1, 2, 3], 4) == (1.0, 1.0)
    for s in 1:20
        v = pit([1.0, 2.0, 2.0, 3.0], 2.0; randomise = true, rng = Xoshiro(s))
        @test 0.25 <= v <= 0.75
    end
    @test_throws ArgumentError pit(Float64[], 1.0)
    @test_throws ArgumentError pit([1.0, NaN], 1.0)
    @test_throws ArgumentError pit([1.0, 2.0], NaN)
end

@testitem "pit of quantile forecasts" begin
    using Random, ScoringRules

    levels = [0.25, 0.5, 0.75]
    q = [1.0, 2.0, 3.0]
    @test pit(levels, q, 2.5) == (0.5, 0.75)
    @test pit(levels, q, 2.0) == (0.25, 0.5)
    @test pit(levels, q, 0.0) == (0.0, 0.25)
    @test pit(levels, q, 4.0) == (0.75, 1.0)
    # Tied quantiles at the observation
    @test pit(levels, [1.0, 2.0, 2.0], 2.0) == (0.25, 0.5)
    v = pit(levels, q, 2.5; randomise = true, rng = Xoshiro(1))
    @test 0.5 <= v <= 0.75
    @test_throws DimensionMismatch pit(levels, [1.0, 2.0], 1.0)
    @test_throws ArgumentError pit([0.0, 0.5], [1.0, 2.0], 1.0)
    @test_throws ArgumentError pit(Float64[], Float64[], 1.0)
end
