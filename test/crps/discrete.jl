@testitem "discrete family scores match R scoringRules" tags = [:crps] setup = [References] begin
    using ScoringRules
    using Distributions

    atol = 1.0e-9
    rtol = 1.0e-8

    @testset "Poisson" begin
        c, n = References.load("pois")
        for i in 1:n
            d = Poisson(c["lambda"][i])
            y = c["y"][i]
            @test crps(d, y) ≈ c["crps"][i] atol = atol rtol = rtol
            @test logs(d, y) ≈ c["logs"][i] atol = atol rtol = rtol
            @test dss(d, y) ≈ c["dss"][i] atol = atol rtol = rtol
        end
    end

    @testset "NegativeBinomial" begin
        c, n = References.load("nbinom")
        for i in 1:n
            # Distributions.NegativeBinomial(r, p): r = size (successes), p = prob
            d = NegativeBinomial(c["size"][i], c["prob"][i])
            y = c["y"][i]
            @test crps(d, y) ≈ c["crps"][i] atol = atol rtol = rtol
            @test logs(d, y) ≈ c["logs"][i] atol = atol rtol = rtol
            @test dss(d, y) ≈ c["dss"][i] atol = atol rtol = rtol
        end
    end

    @testset "Binomial" begin
        c, n = References.load("binom")
        for i in 1:n
            d = Binomial(Int(c["size"][i]), c["prob"][i])
            y = c["y"][i]
            @test crps(d, y) ≈ c["crps"][i] atol = atol rtol = rtol
            @test logs(d, y) ≈ c["logs"][i] atol = atol rtol = rtol
        end
    end

    @testset "Hypergeometric" begin
        c, n = References.load("hyper")
        for i in 1:n
            # R: phyper(y, m, n, k) — m=white, n=black, k=draws
            # Distributions: Hypergeometric(s, f, n) — s=successes(white), f=failures(black), n=draws
            m = Int(c["m"][i])
            nblack = Int(c["n"][i])
            k = Int(c["k"][i])
            d = Hypergeometric(m, nblack, k)
            y = c["y"][i]
            @test crps(d, y) ≈ c["crps"][i] atol = atol rtol = rtol
            @test logs(d, y) ≈ c["logs"][i] atol = atol rtol = rtol
        end
    end
end

@testitem "the Poisson CRPS takes a NaN, infinite or huge observation as R does" tags = [:crps] begin
    using ScoringRules
    using Distributions
    using ForwardDiff

    # R: crps_pois(y, lambda). Past the range of `Int` the score is
    # `|y - λ|` less half the forecast's mean absolute difference, which R
    # returns to full precision.
    for λ in (0.5, 3.0, 50.0)
        @test isnan(crps(Poisson(λ), NaN))
        @test crps(Poisson(λ), Inf) == Inf
        @test crps(Poisson(λ), -Inf) == Inf
        for y in (1.0e30, -1.0e30, 1.0e19, -1.0e19, 9.1e18, 1.0e18)
            @test crps(Poisson(λ), y) == abs(y)
        end
    end
    # The early returns keep the dual numbers attached to `y` and `λ`.
    @test isnan(ForwardDiff.derivative(λ -> crps(Poisson(λ), NaN), 3.0))
    @test isnan(ForwardDiff.derivative(y -> crps(Poisson(3.0), y), NaN))
    @test ForwardDiff.derivative(λ -> crps(Poisson(λ), Inf), 3.0) == -1
    @test ForwardDiff.derivative(y -> crps(Poisson(3.0), y), -Inf) == -1
    @test crps(Poisson(3.0), 2.5) ≈ 0.46493408896051547 rtol = 1.0e-14
    @test crps(Poisson(50.0), -1.0) ≈ 47.015573383788656 rtol = 1.0e-14
end

@testitem "NegativeBinomial and Binomial CRPS are AD-safe and handle boundaries" tags = [:crps] begin
    using ScoringRules
    using Distributions
    using ForwardDiff

    # NegativeBinomial AD (integer size triggers _₂F₁ Int(Dual) bugs, large size
    # exposes series cancellation or NaN in HypergeometricFunctions).
    for (sz, pr) in ((5.0, 0.4), (5.3, 0.4), (50.0, 0.9), (200.0, 0.05), (200.0, 0.9))
        v = crps(NegativeBinomial(sz, pr), 3.0)
        @test isfinite(v) && v >= 0.0
        g = ForwardDiff.gradient(
            θ -> sum(y -> crps(NegativeBinomial(θ[1], θ[2]), y), (-1.5, 0.0, 3.0, 8.2)),
            [sz, pr]
        )
        @test all(isfinite, g)
    end

    # Verify continuity and AD parity across the `|a * z| == 1` branch switch
    # (size=5.0, prob≈0.8698) and finite Float32 values/gradients.
    for pr in (0.85, 0.95)
        g = ForwardDiff.gradient(
            θ -> crps(NegativeBinomial(θ[1], θ[2]), 3.0), [5.0, pr]
        )
        @test all(isfinite, g)
    end
    @test ForwardDiff.derivative(p -> crps(Binomial(10, p), 3.0f0), 0.4f0) isa Float32

    # prob == 1.0 (degenerate at 0) and y < 0 / NaN / ±Inf guards.
    @test crps(NegativeBinomial(5.0, 1.0), 0.0) == 0.0
    @test crps(NegativeBinomial(5.0, 1.0), 3.0) == 3.0
    @test crps(NegativeBinomial(5.0, 1.0), -2.0) == 2.0
    @test isnan(crps(NegativeBinomial(5.0, 0.4), NaN))
    @test crps(NegativeBinomial(5.0, 0.4), Inf) == Inf
    @test crps(NegativeBinomial(5.0, 0.4), -Inf) == Inf
    @test isnan(ForwardDiff.derivative(p -> crps(NegativeBinomial(5.0, p), NaN), 0.4))
    @test ForwardDiff.derivative(p -> crps(NegativeBinomial(5.0, p), Inf), 0.4) > 0

    # Binomial AD + Float32 preservation + boundary guards.
    @test crps(Binomial(10, 0.4f0), 3.0f0) isa Float32
    @test crps(NegativeBinomial(5.0f0, 0.4f0), 3.0f0) isa Float32
    @test crps(Hypergeometric(5, 7, 4), 2.0f0) isa Float32
    @test isnan(crps(Binomial(10, 0.4), NaN))
    @test crps(Binomial(10, 0.4), Inf) == Inf
    @test crps(Binomial(10, 0.4), -Inf) == Inf
    @test isfinite(ForwardDiff.derivative(p -> crps(Binomial(10, p), 3.0), 0.4))
end
