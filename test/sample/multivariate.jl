@testitem "sample multivariate scores match R scoringRules" setup = [References] begin
    using ScoringRules
    atol = 1.0e-9
    rtol = 1.0e-7

    # Load a d×m ensemble from a CSV where each row is a dimension and each
    # column is a member (R stores the matrix row-major, d rows × m cols).
    function load_mv_ens(id::Int)
        c, nrows = References.load("ens_mv_$id")
        # Columns are m1, m2, ...; rows correspond to dimensions.
        m = length(c)
        d = nrows
        X = Matrix{Float64}(undef, d, m)
        for j in 1:m
            X[:, j] = c["m$j"]
        end
        return X
    end

    ensembles = [load_mv_ens(i) for i in 1:2]

    # Observations used in the R script.
    ys_mv = [
        [0.0, 0.0, 0.0],
        [1.0, -1.0, 0.5],
        [-2.0, 2.0, -1.0],
    ]

    c, n = References.load("sample_mv_scores")

    @testset "energy score" begin
        for i in 1:n
            eid = Int(c["ens_id"][i])
            yid = Int(c["y_id"][i])
            X = ensembles[eid]
            y = ys_mv[yid]
            ref = c["es"][i]
            # es does not depend on p_vs; only check once per (ens, y) combo.
            c["p_vs"][i] == 0.5 || continue
            @test es(X, y) ≈ ref atol = atol rtol = rtol
        end
    end

    @testset "variogram score" begin
        for i in 1:n
            eid = Int(c["ens_id"][i])
            yid = Int(c["y_id"][i])
            X = ensembles[eid]
            y = ys_mv[yid]
            p = c["p_vs"][i]
            ref = c["vs"][i]
            @test vs(X, y; p = p) ≈ ref atol = atol rtol = rtol
        end
    end

    @testset "MMD score" begin
        for i in 1:n
            eid = Int(c["ens_id"][i])
            yid = Int(c["y_id"][i])
            X = ensembles[eid]
            y = ys_mv[yid]
            ref = c["mmds"][i]
            # mmds does not depend on p_vs; check once per (ens, y) combo.
            c["p_vs"][i] == 0.5 || continue
            @test mmds(X, y) ≈ ref atol = atol rtol = rtol
        end
    end
end

@testitem "member-weighted multivariate scores match R scoringRules" setup = [References] begin
    using ScoringRules
    atol = 1.0e-9
    rtol = 1.0e-7

    function load_mv_ens(id::Int)
        c, nrows = References.load("ens_mv_$id")
        m = length(c)
        d = nrows
        X = Matrix{Float64}(undef, d, m)
        for j in 1:m
            X[:, j] = c["m$j"]
        end
        return X
    end

    ensembles = [load_mv_ens(i) for i in 1:2]

    ys_mv = [
        [0.0, 0.0, 0.0],
        [1.0, -1.0, 0.5],
        [-2.0, 2.0, -1.0],
    ]

    # Deterministic member-weight vectors, mirroring generate_references.R.
    function member_w(m::Int, w_id::Int)
        w_id == 1 && return fill(2.0, m)
        w_id == 2 && return collect(1.0:m)
        return vcat(zeros(5), collect(1.0:(m - 5)))
    end

    # Pairwise weight matrix for the variogram score (matches wvs_mv in R).
    d = 3
    wvs = [1 / (1 + abs(k - l)) for k in 1:d, l in 1:d]

    c, n = References.load("member_w_mv")

    @testset "es / vs / mmds with member weights" begin
        for i in 1:n
            X = ensembles[Int(c["ens_id"][i])]
            y = ys_mv[Int(c["y_id"][i])]
            wv = member_w(size(X, 2), Int(c["w_id"][i]))
            p = c["p_vs"][i]
            @test es(X, y; w = wv) ≈ c["es"][i] atol = atol rtol = rtol
            @test vs(X, y; p = p, w = wv) ≈ c["vs"][i] atol = atol rtol = rtol
            @test mmds(X, y; w = wv) ≈ c["mmds"][i] atol = atol rtol = rtol
        end
    end

    @testset "vs with pairwise weight matrix" begin
        for i in 1:n
            X = ensembles[Int(c["ens_id"][i])]
            y = ys_mv[Int(c["y_id"][i])]
            wv = member_w(size(X, 2), Int(c["w_id"][i]))
            p = c["p_vs"][i]
            @test vs(X, y; p = p, w_vs = wvs) ≈ c["vs_wvs"][i] atol = atol rtol = rtol
            @test vs(X, y; p = p, w = wv, w_vs = wvs) ≈ c["vs_w_wvs"][i] atol = atol rtol = rtol
        end
    end

    @testset "argument validation" begin
        X = ensembles[1]
        y = ys_mv[1]
        m = size(X, 2)
        # The pairwise matrix now travels under w_vs; a matrix passed as the
        # member-weight argument w is rejected.
        @test_throws DimensionMismatch vs(X, y; w = ones(3, 3))
        @test_throws ArgumentError vs(X, y; w_vs = [1.0 2.0 3.0; 0.0 1.0 0.0; 0.0 0.0 1.0])
        @test_throws DimensionMismatch vs(X, y; w_vs = ones(2, 2))
        @test_throws ArgumentError vs(X, y; w = fill(-1.0, m))
        @test_throws DimensionMismatch mmds(X, y; w = ones(m + 1))
        @test_throws ArgumentError mmds(X, y; w = fill(-1.0, m))
    end
end

@testitem "energy score gradients stay finite where members coincide" tags = [:sample] begin
    using ScoringRules
    using ForwardDiff: derivative, gradient

    # Ties are ordinary: an integer ensemble has them, and the default clamp
    # in `twes` sends every member past the bound to the same point. The
    # distance between two tied members has a kink there, and the subgradient
    # is zero; the score must not turn it into NaN.
    cd(f, x; h = 1.0e-6) = (f(x + h) - f(x - h)) / (2h)
    y = [0.5, 1.0]
    tied = [1.0 1.0 3.0; 2.0 2.0 0.0]
    at_obs = [0.5 1.0 3.0; 1.0 2.0 0.0]
    clamped = [0.2 5.0 6.0 -0.3; 0.1 7.0 8.0 0.4]
    wf = weight_function(:norm_cdf; mu = [0.0, 0.0], sigma = [2.0, 2.0])
    # A central difference averages the slopes either side of a kink, which
    # is the zero subgradient, so it is an independent reference both where
    # tied members move together and where a member crosses the observation.
    cases = [
        s -> es(tied .+ s, y),
        s -> es(tied .* (1 + s), y),
        s -> es(at_obs .+ s, y),
        s -> es(tied .+ s, y; w = [0.2, 0.5, 0.3]),
        s -> twes(clamped .+ s, y; b = 1.0),
        s -> owes(tied .+ s, y; weight_func = wf),
    ]
    for f in cases
        g = derivative(f, 0.0)
        @test isfinite(g)
        @test g ≈ cd(f, 0.0) atol = 1.0e-6
    end

    # Two members at x = (1, 2) and y = 0: the tied pair contributes its zero
    # subgradient, leaving the derivative of mean_i ‖x_i‖, x_i / (2‖x_i‖).
    g = gradient(x -> es(reshape(x, 2, 2), [0.0, 0.0]), [1.0, 2.0, 1.0, 2.0])
    @test g ≈ [1.0, 2.0, 1.0, 2.0] ./ (2 * sqrt(5.0))

    # The MMD kernel is smooth at a tie and needs no special case.
    gm = gradient(x -> mmds(reshape(x, 2, 2), [0.0, 0.0]), [1.0, 2.0, 1.0, 2.0])
    @test all(isfinite, gm)
    @test gm ≈ [1.0, 2.0, 1.0, 2.0] .* exp(-2.5) ./ 2
end

@testitem "energy and MMD scores propagate a missing value" tags = [:sample] begin
    using ScoringRules

    # R's es_sample and mmds_sample return NA for an NA member or observation.
    Xm = Union{Missing, Float64}[1.0 missing; 2.0 3.0]
    X = [1.0 0.5; 2.0 3.0]
    ym = Union{Missing, Float64}[0.0, missing]
    for f in (es, mmds)
        @test ismissing(f(Xm, [0.0, 0.0]))
        @test ismissing(f(X, ym))
    end
    @test ismissing(twes(Xm, [0.0, 0.0]; a = -Inf, b = Inf))
    # A Union element type with no missing value scores as the plain matrix.
    @test es(Union{Missing, Float64}[1.0 0.5; 2.0 3.0], [0.0, 0.0]) ≈ es(X, [0.0, 0.0])
end

@testitem "fair energy score" tags = [:sample] begin
    using ScoringRules
    using Distributions: Normal
    using ForwardDiff: gradient
    using Random: MersenneTwister

    euclid(a, b) = sqrt(sum(abs2, a .- b))

    function es_fair_bruteforce(X::AbstractMatrix, y::AbstractVector)
        m = size(X, 2)
        term1 = sum(i -> euclid(view(X, :, i), y), 1:m) / m
        pair_sum = 0.0
        for i in 1:m, j in 1:m
            i == j && continue
            pair_sum += euclid(view(X, :, i), view(X, :, j))
        end
        return term1 - pair_sum / (2 * m * (m - 1))
    end

    @testset "matches O(m^2) pairwise definition" begin
        rng = MersenneTwister(20260404)
        for d in (1, 2, 4), m in (2, 3, 5, 20)
            X = randn(rng, d, m)
            y = randn(rng, d)
            @test es(X, y; method = :fair) ≈ es_fair_bruteforce(X, y) atol = 1.0e-12 rtol = 1.0e-12
        end
        # Tied columns and constant ensemble.
        X_tied = [1.0 1.0 3.0; 2.0 2.0 0.0]
        y2 = [0.5, 1.0]
        @test es(X_tied, y2; method = :fair) ≈ es_fair_bruteforce(X_tied, y2) atol = 1.0e-12
        X_const = repeat([1.0, -2.0], 1, 4)
        @test es(X_const, y2; method = :fair) ≈ es(X_const, y2; method = :edf) atol = 1.0e-12
    end

    @testset "1D equivalence with fair crps" begin
        rng = MersenneTwister(20260405)
        for m in (2, 5, 25)
            dat = randn(rng, m)
            y = 0.25
            @test es(permutedims(dat), [y]; method = :fair) ≈
                crps(dat, y; method = :fair) atol = 1.0e-12 rtol = 1.0e-12
        end
    end

    @testset "algebraic relation to EDF" begin
        rng = MersenneTwister(20260406)
        for m in (2, 5, 15)
            X = randn(rng, 3, m)
            y = [0.1, -0.2, 0.3]
            s_edf = es(X, y; method = :edf)
            s_fair = es(X, y; method = :fair)
            @test s_edf == es(X, y)
            mean_xy = sum(i -> euclid(view(X, :, i), y), 1:m) / m
            @test s_edf - s_fair ≈ (mean_xy - s_edf) / (m - 1) atol = 1.0e-12 rtol = 1.0e-12
            @test s_fair < s_edf
        end
    end

    @testset "shift invariance and numeric types" begin
        X = [-1.2 -0.5 0.1 0.6 1.3; -0.8 0.2 -0.3 0.9 1.1]
        y = [0.0, 0.0]
        base = es(X, y; method = :fair)
        shift = 1.0e9
        @test es(X .+ shift, y .+ shift; method = :fair) ≈ base atol = 1.0e-6 rtol = 1.0e-6
        @test es(Float32.(X), Float32.(y); method = :fair) ≈ base rtol = 1.0e-6
        @test es([1 2 4; 3 1 5], [2, 2]; method = :fair) ≈
            es([1.0 2.0 4.0; 3.0 1.0 5.0], [2.0, 2.0]; method = :fair) atol = 1.0e-12
    end

    @testset "unbiasedness for small ensembles" begin
        rng = MersenneTwister(20260407)
        dist = Normal(1.5, 2.0)
        y = 2.0
        truth = crps(dist, y)
        m = 5
        n_rep = 10_000
        fair_vals = Vector{Float64}(undef, n_rep)
        edf_vals = Vector{Float64}(undef, n_rep)
        for r in 1:n_rep
            X = 1.5 .+ 2.0 .* randn(rng, 1, m)
            fair_vals[r] = es(X, [y]; method = :fair)
            edf_vals[r] = es(X, [y]; method = :edf)
        end
        mean_fair = sum(fair_vals) / n_rep
        se_fair = sqrt(sum(v -> abs2(v - mean_fair), fair_vals) / (n_rep - 1) / n_rep)
        mean_edf = sum(edf_vals) / n_rep
        se_edf = sqrt(sum(v -> abs2(v - mean_edf), edf_vals) / (n_rep - 1) / n_rep)
        @test abs(mean_fair - truth) < 3 * se_fair
        @test mean_edf - truth > 10 * se_edf
    end

    @testset "input validation" begin
        X = [-1.2 -0.5 0.1; -0.8 0.2 -0.3]
        y = [0.0, 0.0]
        @test_throws ArgumentError es(X, y; method = :unknown)
        @test_throws ArgumentError es(zeros(2, 0), y; method = :fair)
        @test_throws ArgumentError es(zeros(2, 1), y; method = :fair)
        @test_throws ArgumentError es(X, y; method = :fair, w = [1.0, 1.0, 1.0])
        @test_throws DimensionMismatch es(X, [0.0]; method = :fair)
    end

    @testset "ForwardDiff gradients" begin
        x0 = [-1.2, -0.8, -0.5, 0.2, 0.6, 0.9]
        y = [0.0, 0.0]
        f = x -> es(reshape(x, 2, 3), y; method = :fair)
        g = gradient(f, x0)
        h = 1.0e-6
        fd = [
            (f(x0 .+ h .* (1:6 .== i)) - f(x0 .- h .* (1:6 .== i))) / (2 * h)
                for i in 1:6
        ]
        @test all(isfinite, g)
        @test g ≈ fd atol = 1.0e-6 rtol = 1.0e-6
    end
end

@testitem "multivariate scores reject offset axes" tags = [:sample] begin
    using ScoringRules
    using OffsetArrays: OffsetArray

    # The score loops index `X`, `y`, `w` and `w_vs` over one-based ranges
    # under `@inbounds`, so offset axes read past the end of the array:
    # `es(OffsetArray([1.0 2; 3 4], 0:1, 0:1), OffsetArray([0.0, 1], 0:1))`
    # returned 1.8028 against the true 2.5673.
    P = [0.3 -1.2 0.8 0.1; -0.4 0.9 -0.2 1.3; 1.1 0.2 -1.5 0.6]
    y = [0.2, -0.3, 0.7]
    w = [1.0, 2.0, 0.5, 1.5]
    wvs = [1 / (1 + abs(k - l)) for k in 1:3, l in 1:3]
    bounds = (a = -1.25, b = 1.25)
    scores = (es, vs, mmds, twes, owes, twvs, owvs, twmmds, owmmds)
    kw(f) = f in (es, vs, mmds) ? (;) : bounds

    offset_X = (
        OffsetArray(P, 0:2, 1:4), OffsetArray(P, 1:3, 0:3),
        OffsetArray(P, 101:103, 101:104),
    )
    offset_y = (OffsetArray(y, 0:2), OffsetArray(y, 4:6))
    offset_w = (OffsetArray(w, 0:3), OffsetArray(w, 5:8))
    offset_wvs = (OffsetArray(wvs, 0:2, 0:2), OffsetArray(wvs, 1:3, 2:4))

    for f in scores
        for X in offset_X
            @test_throws ArgumentError f(X, y; kw(f)...)
        end
        for yo in offset_y
            @test_throws ArgumentError f(P, yo; kw(f)...)
        end
        for wo in offset_w
            @test_throws ArgumentError f(P, y; w = wo, kw(f)...)
        end
    end
    for f in (vs, twvs, owvs), wvo in offset_wvs
        @test_throws ArgumentError f(P, y; w_vs = wvo, kw(f)...)
        @test_throws ArgumentError f(P, y; w = w, w_vs = wvo, kw(f)...)
    end

    # An OffsetArray whose axes start at one is an ordinary array and scores
    # as one.
    X1 = OffsetArray(P, 1:3, 1:4)
    y1 = OffsetArray(y, 1:3)
    w1 = OffsetArray(w, 1:4)
    wvs1 = OffsetArray(wvs, 1:3, 1:3)
    for f in scores
        @test f(X1, y1; w = w1, kw(f)...) == f(P, y; w = w, kw(f)...)
    end
    for f in (vs, twvs, owvs)
        @test f(X1, y1; w = w1, w_vs = wvs1, kw(f)...) ==
            f(P, y; w = w, w_vs = wvs, kw(f)...)
    end
end
