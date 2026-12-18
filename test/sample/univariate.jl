@testitem "sample univariate scores match R scoringRules" setup = [References] begin
    using ScoringRules
    using ScoringRules: _bw_nrd

    atol = 1.0e-9
    rtol = 1.0e-7

    # Load a fixed ensemble or weight vector (stored as a 1-row CSV of m columns).
    function load_ens_file(name::AbstractString)
        c, _ = References.load(name)
        # Columns are named m1, m2, ... ; collect values in order.
        n_mem = length(c)
        dat = [c["m$j"][1] for j in 1:n_mem]
        return dat
    end

    ensembles = [load_ens_file("ens_univ_$i") for i in 1:4]

    c, n = References.load("sample_univ_scores")

    @testset "crps EDF" begin
        for i in 1:n
            eid = Int(c["ens_id"][i])
            dat = ensembles[eid]
            y = c["y"][i]
            ref = c["crps"][i]
            @test crps(dat, y; method = :edf) ≈ ref atol = atol rtol = rtol
        end
    end

    @testset "crps KDE" begin
        for i in 1:n
            eid = Int(c["ens_id"][i])
            dat = ensembles[eid]
            y = c["y"][i]
            ref = c["crps_kde"][i]
            # KDE bandwidth matching R's bw.nrd may introduce rounding differences.
            @test crps(dat, y; method = :kde) ≈ ref atol = atol rtol = 1.0e-6
        end
    end

    @testset "logs (KDE)" begin
        for i in 1:n
            eid = Int(c["ens_id"][i])
            dat = ensembles[eid]
            y = c["y"][i]
            ref = c["logs"][i]
            @test logs(dat, y) ≈ ref atol = atol rtol = 1.0e-6
        end
    end

    @testset "dss" begin
        for i in 1:n
            eid = Int(c["ens_id"][i])
            dat = ensembles[eid]
            y = c["y"][i]
            ref = c["dss"][i]
            @test dss(dat, y) ≈ ref atol = atol rtol = rtol
        end
    end

    # Member-weighted scores, from R's crps_sample(w=) and dss_sample(w=).
    weights = [load_ens_file("ens_univ_w_$i") for i in 1:4]
    cw, nw = References.load("sample_univ_weighted_members")

    @testset "member weights" begin
        for i in 1:nw
            eid = Int(cw["ens_id"][i])
            dat = ensembles[eid]
            w = weights[eid]
            y = cw["y"][i]
            @test crps(dat, y; w = w) ≈ cw["crps_w"][i] atol = atol rtol = rtol
            @test dss(dat, y; w = w) ≈ cw["dss_w"][i] atol = atol rtol = rtol
        end
    end

    @testset "member weight edge cases" begin
        dat = ensembles[1]
        y = 0.3
        uniform = fill(2.5, length(dat))
        # Uniform weights reproduce the unweighted scores (any common scale).
        @test dss(dat, y; w = uniform) ≈ dss(dat, y)
        # Rescaling weights leaves the scores unchanged.
        w = weights[1]
        @test dss(dat, y; w = 10 .* w) ≈ dss(dat, y; w = w)
        # Invalid weights throw.
        @test_throws DimensionMismatch dss(dat, y; w = w[1:3])
        @test_throws ArgumentError dss(dat, y; w = -w)
        # As in R's logs_sample, the sample log score takes no member weights.
        @test_throws MethodError logs(dat, y; w = w)
        # Non-finite weights and an all-zero weight vector throw too, so a
        # degenerate w cannot leak NaN into an aggregated score.
        for bad in ([NaN; w[2:end]], [Inf; w[2:end]], zero(w))
            @test_throws ArgumentError dss(dat, y; w = bad)
            @test_throws ArgumentError crps(dat, y; w = bad)
        end
    end
end

@testitem "sample censored/conditional likelihood score matches R scoringRules" setup = [References] begin
    using ScoringRules

    # Load the fixed ensembles (each stored as a 1-row CSV of m columns).
    function load_ens(m::Int)
        c, _ = References.load("ens_clogs_$m")
        return [c["m$j"][1] for j in 1:length(c)]
    end

    ensembles = Dict(m => load_ens(m) for m in (5, 30, 500))

    c, n = References.load("sample_clogs")
    for i in 1:n
        dat = ensembles[Int(c["n"][i])]
        y = c["y"][i]
        a = c["a"][i]
        b = c["b"][i]
        # NaN in the bw column marks R's default (bw.nrd) bandwidth.
        bw = isnan(c["bw"][i]) ? nothing : c["bw"][i]
        @test clogs(dat, y; a, b, bw, cens = true) ≈ c["clogs_cens"][i] atol = 1.0e-9 rtol = 1.0e-6
        @test clogs(dat, y; a, b, bw, cens = false) ≈ c["clogs_cond"][i] atol = 1.0e-9 rtol = 1.0e-6
    end
end

@testitem "clogs edge cases" begin
    using ScoringRules

    dat = [-1.2, -0.3, 0.1, 0.8, 1.5]

    # Unbounded window: both variants reduce to the plain KDE log score.
    @test clogs(dat, 0.4) ≈ logs(dat, 0.4) atol = 1.0e-12
    @test clogs(dat, 0.4; cens = false) ≈ logs(dat, 0.4) atol = 1.0e-12

    # Observation outside the window: conditional score is exactly zero,
    # censored score is the log probability of falling outside.
    @test clogs(dat, 3.0; a = -1.0, b = 1.0, cens = false) == 0.0
    @test clogs(dat, 3.0; a = -1.0, b = 1.0, cens = true) > 0.0

    # Bounds use strict inequalities: y on a bound counts as outside.
    @test clogs(dat, 1.0; a = -1.0, b = 1.0, cens = false) == 0.0

    # Degenerate window is rejected.
    @test_throws ArgumentError clogs(dat, 0.0; a = 1.0, b = 1.0)
    @test_throws ArgumentError clogs(dat, 0.0; a = 2.0, b = 1.0)
end

@testitem "crps warns when bw is passed to the EDF method" tags = [:sample] begin
    using ScoringRules

    # R's crps_sample says "Parameter 'bw' is ignored for edf method." and
    # scores as if it had not been given: crps_sample(0.3, c(0.1, 0.5, 0.9),
    # method = "edf", bw = 0.2) is 0.1555556.
    dat = [0.1, 0.5, 0.9]
    s = @test_logs (:warn, r"`bw` argument is ignored for method = :edf") crps(dat, 0.3; bw = 0.2)
    @test s == crps(dat, 0.3)
    @test s ≈ 0.15555555555555556 rtol = 1.0e-12
    @test_logs crps(dat, 0.3)
    @test_logs crps(dat, 0.3; method = :kde, bw = 0.2)
end

@testitem "univariate ensemble scores do not depend on the ensemble's axes" tags = [:sample] begin
    using ScoringRules
    using OffsetArrays

    # An ensemble is a set of values, so one with offset axes scores as the
    # plain vector of the same values. The reference values are from R
    # scoringRules 1.1.3 on that plain vector.
    v = [3.0, 1.0, 2.0, 5.0, -0.5]
    wv = [0.5, 1.0, 2.0, 0.3, 1.2]
    y = 1.5
    ref = [
        (d -> crps(d, y), 0.5599999999999999),
        (d -> crps(d, y; method = :fair), 0.3),
        (d -> crps(d, y; method = :kde), 0.58429898366794),
        (d -> crps(d, y; method = :kde, bw = 0.7), 0.5442546989606725),
        (d -> logs(d, y), 1.7603703121893499),
        (d -> clogs(d, y; a = 0, b = 2.5), 1.7603703121893499),
        (d -> clogs(d, y; a = 0, b = 2.5, cens = false), 0.8488535276288279),
        (d -> dss(d, y), 1.3401226341760044),
    ]
    for ax in (0:4, -3:1, 2:6)
        o = OffsetArray(v, ax)
        for (f, r) in ref
            @test f(v) ≈ r rtol = 1.0e-12
            @test f(o) ≈ f(v) rtol = 1.0e-12
        end
        # Member weights follow their members when both share the axes.
        ow = OffsetArray(wv, ax)
        @test crps(o, y; w = ow) ≈ crps(v, y; w = wv) rtol = 1.0e-12
        @test dss(o, y; w = ow) ≈ dss(v, y; w = wv) rtol = 1.0e-12
        # Weights on other axes than the ensemble's cannot be matched to
        # members.
        @test_throws DimensionMismatch crps(v, y; w = ow)
        @test_throws DimensionMismatch crps(o, y; w = wv)
        @test_throws DimensionMismatch dss(v, y; w = ow)
    end

    # R: crps_sample(1.5, c(3, 1, 2)).
    @test crps(OffsetArray([3.0, 1.0, 2.0], 0:2), 1.5) ≈ 0.3888888888888888 rtol = 1.0e-12
end

@testitem "univariate sample scores do not wrap integer ensembles" tags = [:sample] begin
    using ScoringRules

    # R stores counts as doubles; here an unsigned or narrow integer
    # difference or square would wrap in its own type. R gives 3.5 for
    # crps_sample(5, c(0, 2)).
    @test crps(UInt32[0, 2], UInt32(5)) ≈ 3.5 rtol = 1.0e-12

    # Members and observation near the limits of each type, scored against
    # the same values as Float64 (whose scores are checked against R above).
    for T in (UInt8, UInt32, UInt64, Int8, Int32)
        dat = T[typemin(T) + 2, typemax(T) - 10, typemax(T) - 3, typemax(T) ÷ 2, 1, 0, 7]
        y = typemax(T) - T(5)
        datf, yf = Float64.(dat), Float64(y)
        w = 1:length(dat)
        @testset "$T" begin
            @test crps(dat, y) ≈ crps(datf, yf) rtol = 1.0e-12
            @test crps(dat, y; w = w) ≈ crps(datf, yf; w = w) rtol = 1.0e-12
            @test crps(dat, y; method = :kde) ≈ crps(datf, yf; method = :kde) rtol = 1.0e-12
            @test logs(dat, y) ≈ logs(datf, yf) rtol = 1.0e-12
            for cens in (true, false)
                @test clogs(dat, y; a = 1, b = 2.0e9, cens = cens) ≈
                    clogs(datf, yf; a = 1, b = 2.0e9, cens = cens) rtol = 1.0e-12
            end
            @test dss(dat, y) ≈ dss(datf, yf) rtol = 1.0e-12
            @test dss(dat, y; w = w) ≈ dss(datf, yf; w = w) rtol = 1.0e-12
        end
    end
end

@testitem "crps fair method" tags = [:sample] begin
    using ScoringRules
    using Distributions: Normal
    using ForwardDiff: gradient
    using Random: MersenneTwister

    function crps_fair_bruteforce(dat::AbstractVector, y::Real)
        m = length(dat)
        term1 = sum(x -> abs(x - y), dat) / m
        pair_sum = zero(float(promote_type(eltype(dat), typeof(y))))
        for i in 1:m, j in 1:m
            i == j && continue
            pair_sum += abs(dat[i] - dat[j])
        end
        return term1 - pair_sum / (2 * m * (m - 1))
    end

    @testset "matches O(m^2) pairwise definition" begin
        rng = MersenneTwister(20260401)
        cases = [
            ([1.0, 3.0], 2.0),
            ([3.0, 1.0], 0.0),
            ([-2.5, 0.5, 4.0], 1.0),
            ([2.0, 2.0, 2.0, 2.0], 1.5),
            ([1.0, 1.0, 3.0, 3.0, 5.0], 2.5),
            ([1.0, 1.0, 3.0, 3.0, 5.0], 3.0),
            (randn(rng, 20), 0.3),
            (randn(rng, 100), -0.7),
        ]
        for (dat, y) in cases
            got = crps(dat, y; method = :fair)
            ref = crps_fair_bruteforce(dat, y)
            @test got ≈ ref atol = 1.0e-12 rtol = 1.0e-12
        end
    end

    @testset "algebraic relation to EDF" begin
        rng = MersenneTwister(20260402)
        for m in (2, 5, 25)
            dat = randn(rng, m)
            y = 0.4
            s_edf = crps(dat, y; method = :edf)
            s_fair = crps(dat, y; method = :fair)
            mae = sum(x -> abs(x - y), dat) / m
            @test s_edf - s_fair ≈ (mae - s_edf) / (m - 1) atol = 1.0e-12 rtol = 1.0e-12
            @test s_fair < s_edf
        end
        # Constant ensemble has zero spread, so fair and EDF agree exactly.
        const_dat = fill(2.5, 6)
        @test crps(const_dat, 1.0; method = :fair) == crps(const_dat, 1.0; method = :edf)
    end

    @testset "shift invariance and numeric types" begin
        dat = [-1.6, -0.9, -0.3, 0.0, 0.4, 0.7, 1.1, 1.8]
        y = 0.5
        base = crps(dat, y; method = :fair)
        # Gap form avoids catastrophic cancellation under large common shifts.
        shift = 1.0e9
        @test crps(dat .+ shift, y + shift; method = :fair) ≈ base atol = 1.0e-6 rtol = 1.0e-6
        # Float32 precision is preserved.
        s32 = crps(Float32.(dat), Float32(y); method = :fair)
        @test s32 isa Float32
        @test s32 ≈ base rtol = 1.0e-6
        # Integer ensembles work cleanly.
        @test crps([1, 2, 4, 7], 3; method = :fair) ≈
            crps([1.0, 2.0, 4.0, 7.0], 3.0; method = :fair) atol = 1.0e-12
    end

    @testset "unbiasedness for small ensembles" begin
        rng = MersenneTwister(20260403)
        dist = Normal(1.5, 2.0)
        y = 2.0
        truth = crps(dist, y)
        m = 5
        n_rep = 20_000
        fair_vals = Vector{Float64}(undef, n_rep)
        edf_vals = Vector{Float64}(undef, n_rep)
        for r in 1:n_rep
            draws = 1.5 .+ 2.0 .* randn(rng, m)
            fair_vals[r] = crps(draws, y; method = :fair)
            edf_vals[r] = crps(draws, y; method = :edf)
        end
        mean_fair = sum(fair_vals) / n_rep
        se_fair = sqrt(sum(v -> abs2(v - mean_fair), fair_vals) / (n_rep - 1) / n_rep)
        mean_edf = sum(edf_vals) / n_rep
        se_edf = sqrt(sum(v -> abs2(v - mean_edf), edf_vals) / (n_rep - 1) / n_rep)
        @test abs(mean_fair - truth) < 3 * se_fair
        @test mean_edf - truth > 10 * se_edf
    end

    @testset "input validation and bw warning" begin
        dat = [0.1, 0.5, 0.9]
        s = @test_logs (:warn, r"`bw` argument is ignored for method = :fair") crps(
            dat, 0.3; method = :fair, bw = 0.2
        )
        @test s == crps(dat, 0.3; method = :fair)
        @test_logs crps(dat, 0.3; method = :fair)
        @test_throws ArgumentError crps(Float64[], 0.3; method = :fair)
        @test_throws ArgumentError crps([0.5], 0.3; method = :fair)
        @test_throws ArgumentError crps(dat, 0.3; method = :fair, w = [1.0, 1.0, 1.0])
        @test_throws ArgumentError crps(dat, 0.3; method = :unknown)
    end

    @testset "ForwardDiff gradients" begin
        dat = [-1.2, -0.3, 0.4, 1.1, 2.0]
        y = 0.0
        f = x -> crps(x, y; method = :fair)
        g = gradient(f, dat)
        h = 1.0e-6
        fd = [
            (f(dat .+ h .* (1:5 .== i)) - f(dat .- h .* (1:5 .== i))) / (2 * h)
                for i in 1:5
        ]
        @test all(isfinite, g)
        @test g ≈ fd atol = 1.0e-6 rtol = 1.0e-6
    end
end

@testitem "logs :pmf" begin
    using ScoringRules

    dat = [0, 1, 1, 2, 2, 2, 3, 5]
    # Share of members equal to the observation.
    @test logs(dat, 2; method = :pmf) ≈ -log(3 / 8)
    @test logs(dat, 1.0; method = :pmf) ≈ -log(2 / 8)
    # Unlike the kernel score, mass is not spread to unobserved counts.
    @test logs(dat, 4; method = :pmf) == Inf
    @test logs(dat, 4; method = :pmf, offset = 0.01) ≈ -log(0.01)
    @test logs(dat, 2; method = :pmf, offset = 0.01) ≈ -log(3 / 8 + 0.01)
    @test logs(dat, 2) ≈ logs(dat, 2; method = :kde)
    @test_throws ArgumentError logs(dat, 2; method = :pmf, offset = -0.1)
    @test_throws ArgumentError logs(dat, 2; method = :foo)
    @test_throws ArgumentError logs(Int[], 2; method = :pmf)
    s = @test_logs (:warn, r"`bw` argument is ignored for method = :pmf") logs(dat, 2; method = :pmf, bw = 0.5)
    @test s ≈ -log(3 / 8)
end
