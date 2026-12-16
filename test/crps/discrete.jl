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

@testitem "Poisson CRPS at large means" tags = [:crps] begin
    using ScoringRules
    using Distributions

    # CRPS = ∫ (F(x) - 1{x ≥ y})² dx, with F constant on each [k, k + 1).
    function crps_by_summation(λ, y)
        d = Poisson(λ)
        σ = sqrt(λ)
        lo = max(0, floor(Int, λ - 14σ))
        hi = ceil(Int, λ + 14σ)
        return sum(k -> (cdf(d, k) - (k >= y ? 1.0 : 0.0))^2, lo:hi)
    end

    @testset "agrees with direct summation across the switch to the expansion" begin
        for (λ, y) in (
                (4.9e5, 4.9e5), (5.1e5, 5.08e5), (2.0e6, 2.0e6),
                (1.0e7, 1.0003e7), (1.0e8, 1.0e8),
            )
            @test crps(Poisson(λ), y) ≈ crps_by_summation(λ, y) rtol = 1.0e-8
        end
    end

    @testset "approaches the normal limit past the Amos range" begin
        for λ in (6.0e8, 1.0e9, 1.0e12, 1.0e15)
            σ = sqrt(λ)
            @test crps(Poisson(λ), λ) ≈ σ * (sqrt(2) - 1) / sqrt(π) rtol = 1.0e-4
        end
    end

    @testset "is differentiable in the mean" begin
        using ForwardDiff
        λ = 1.0e7
        g = ForwardDiff.derivative(m -> crps(Poisson(m), λ), λ)
        h = 30.0
        fd = (crps(Poisson(λ + h), λ) - crps(Poisson(λ - h), λ)) / 2h
        @test g ≈ fd rtol = 1.0e-3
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

    # Verify small-size accuracy (|z| near 1 even when |a * z| <= 1) and
    # AD parity across both Maclaurin switches (`|z| <= 0.25` around prob ≈
    # 0.944 for size=0.5, and `|a * z| <= 1` around prob ≈ 0.961 for size=5.0)
    # against central finite differences.
    for (sz, pr) in ((0.01, 0.835), (0.5, 0.94), (0.5, 0.95), (5.0, 0.94), (5.0, 0.97))
        θ0 = [sz, pr]
        f_nb(θ) = crps(NegativeBinomial(θ[1], θ[2]), 3.0)
        g = ForwardDiff.gradient(f_nb, θ0)
        @test all(isfinite, g)
        h = 1.0e-6
        fd1 = (f_nb([sz + h, pr]) - f_nb([sz - h, pr])) / (2 * h)
        fd2 = (f_nb([sz, pr + h]) - f_nb([sz, pr - h])) / (2 * h)
        @test g[1] ≈ fd1 rtol = 1.0e-5
        @test g[2] ≈ fd2 rtol = 1.0e-5
    end
    # Verify Maclaurin-vs-Euler continuity right at both boundaries
    # (`z = -0.25` and `a * z = -1.0`) and high-overdispersion value parity
    # against direct truncated-support summation.
    @test ScoringRules._nbinom_2f1(1.5, -0.25) ≈
        ScoringRules._nbinom_2f1(1.5, -0.25 - 1.0e-10) rtol = 1.0e-9
    @test ScoringRules._nbinom_2f1(6.0, -1.0 / 6.0) ≈
        ScoringRules._nbinom_2f1(6.0, -1.0 / 6.0 - 1.0e-10) rtol = 1.0e-9
    d_small = NegativeBinomial(0.01, 0.835)
    s_direct = let s = 0.0, F = 0.0
        for x in 0:200
            w = pdf(d_small, x)
            F += w
            a = F - w / 2
            s += w * ((3.0 < x ? 1.0 : 0.0) - a) * (x - 3.0)
        end
        s
    end
    @test crps(d_small, 3.0) ≈ 2 * s_direct rtol = 1.0e-12
    for θ32 in (Float32[0.5, 0.6006], Float32[5.0, 0.4])
        g32 = ForwardDiff.gradient(θ -> crps(NegativeBinomial(θ[1], θ[2]), 3.0f0), θ32)
        @test eltype(g32) === Float32
        @test all(isfinite, g32)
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

@testitem "Gauss-Legendre rule on the unit interval is exact for polynomials" tags = [:crps] begin
    using ScoringRules

    # The module-level rule is built at precompile time, so call the builder
    # directly to exercise it for both even and odd node counts.
    for n in (5, 8, 64)
        x, w = ScoringRules._gauss_legendre_unit(n)
        @test length(x) == n
        @test length(w) == n
        @test all(0 .< x .< 1)
        @test issorted(x)
        @test sum(w) ≈ 1 rtol = 1.0e-13
        # An n-point rule integrates polynomials up to degree 2n - 1 exactly.
        for k in 0:(2n - 1)
            @test sum(w .* x .^ k) ≈ 1 / (k + 1) rtol = 1.0e-10
        end
    end
    @test ScoringRules._gauss_legendre_unit(64) ==
        (ScoringRules._GL_NODES_64, ScoringRules._GL_WEIGHTS_64)
end

@testitem "NegativeBinomial CRPS stays accurate at very large size" tags = [:crps] begin
    using ScoringRules
    using Distributions

    # `log(cosh(v))` cancelled for the small `v` that large sizes use.
    # Compare Float32 against the Float64 result.
    for sz in (1.0e5, 1.0e6, 1.0e7), pr in (0.5, 0.99)
        ref = crps(NegativeBinomial(sz, pr), sz * (1 - pr) / pr)
        f32 = crps(NegativeBinomial(Float32(sz), Float32(pr)), Float32(sz * (1 - pr) / pr))
        @test isfinite(ref)
        @test f32 ≈ ref rtol = 1.0e-2
    end
end
