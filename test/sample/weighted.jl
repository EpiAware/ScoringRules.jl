@testitem "weighted ensemble scores match R scoringRules" setup = [References] begin
    using ScoringRules
    atol = 1.0e-9
    rtol = 1.0e-7

    # ---------- helpers: load ensembles ----------

    function load_univ_ens(id::Int)
        c, _ = References.load("ens_univ_$id")
        n_mem = length(c)
        return [c["m$j"][1] for j in 1:n_mem]
    end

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

    univ_ens = [load_univ_ens(i) for i in 1:2]
    mv_ens = [load_mv_ens(i) for i in 1:2]

    ys_mv = [
        [0.0, 0.0, 0.0],
        [1.0, -1.0, 0.5],
        [-2.0, 2.0, -1.0],
    ]

    # ---------- univariate weighted scores ----------

    c, n = References.load("sample_weighted_univ")

    @testset "twcrps" begin
        for i in 1:n
            eid = Int(c["ens_id"][i])
            dat = univ_ens[eid]
            y = c["y"][i]
            a = c["a"][i]
            b = c["b"][i]
            ref = c["twcrps"][i]
            @test twcrps(dat, y; a = a, b = b) ≈ ref atol = atol rtol = rtol
        end
    end

    @testset "owcrps" begin
        for i in 1:n
            eid = Int(c["ens_id"][i])
            dat = univ_ens[eid]
            y = c["y"][i]
            a = c["a"][i]
            b = c["b"][i]
            ref = c["owcrps"][i]
            got = owcrps(dat, y; a = a, b = b)
            # Both Julia and R return 0 when y is outside (a,b); NaN when all
            # member weights are zero.
            if isnan(ref)
                @test isnan(got)
            else
                @test got ≈ ref atol = atol rtol = rtol
            end
        end
    end

    # ---------- multivariate weighted scores ----------

    cw, nw = References.load("sample_weighted_mv")

    @testset "twes" begin
        for i in 1:nw
            eid = Int(cw["ens_id"][i])
            yid = Int(cw["y_id"][i])
            X = mv_ens[eid]
            y = ys_mv[yid]
            a = cw["a"][i]
            b = cw["b"][i]
            ref = cw["twes"][i]
            @test twes(X, y; a = a, b = b) ≈ ref atol = atol rtol = rtol
        end
    end

    @testset "owes" begin
        for i in 1:nw
            eid = Int(cw["ens_id"][i])
            yid = Int(cw["y_id"][i])
            X = mv_ens[eid]
            y = ys_mv[yid]
            a = cw["a"][i]
            b = cw["b"][i]
            ref = cw["owes"][i]
            got = owes(X, y; a = a, b = b)
            if isnan(ref)
                @test isnan(got)
            else
                @test got ≈ ref atol = atol rtol = rtol
            end
        end
    end

    @testset "twvs" begin
        for i in 1:nw
            eid = Int(cw["ens_id"][i])
            yid = Int(cw["y_id"][i])
            X = mv_ens[eid]
            y = ys_mv[yid]
            a = cw["a"][i]
            b = cw["b"][i]
            p = cw["p_vs"][i]
            ref = cw["twvs"][i]
            @test twvs(X, y; p = p, a = a, b = b) ≈ ref atol = atol rtol = rtol
        end
    end

    @testset "owvs" begin
        for i in 1:nw
            eid = Int(cw["ens_id"][i])
            yid = Int(cw["y_id"][i])
            X = mv_ens[eid]
            y = ys_mv[yid]
            a = cw["a"][i]
            b = cw["b"][i]
            p = cw["p_vs"][i]
            ref = cw["owvs"][i]
            got = owvs(X, y; p = p, a = a, b = b)
            if isnan(ref)
                @test isnan(got)
            else
                @test got ≈ ref atol = atol rtol = rtol
            end
        end
    end

    @testset "twmmds" begin
        for i in 1:nw
            eid = Int(cw["ens_id"][i])
            yid = Int(cw["y_id"][i])
            X = mv_ens[eid]
            y = ys_mv[yid]
            a = cw["a"][i]
            b = cw["b"][i]
            ref = cw["twmmds"][i]
            @test twmmds(X, y; a = a, b = b) ≈ ref atol = atol rtol = rtol
        end
    end

    @testset "owmmds" begin
        for i in 1:nw
            eid = Int(cw["ens_id"][i])
            yid = Int(cw["y_id"][i])
            X = mv_ens[eid]
            y = ys_mv[yid]
            a = cw["a"][i]
            b = cw["b"][i]
            ref = cw["owmmds"][i]
            got = owmmds(X, y; a = a, b = b)
            if isnan(ref)
                @test isnan(got)
            else
                @test got ≈ ref atol = atol rtol = rtol
            end
        end
    end
end

@testitem "ow* scores return NaN when no member has positive weight" begin
    using ScoringRules

    dat = collect(range(-2.0, 2.0; length = 20))
    X = reshape(collect(range(-2.0, 2.0; length = 60)), 3, 20)
    y_mv = [0.0, 0.0, 0.0]

    # The interval (a, b) lies entirely outside the ensemble range, so every
    # member weight is zero and no conditional forecast exists.
    a, b = 100.0, 200.0

    @test isnan(owcrps(dat, 0.5; a = a, b = b))
    @test isnan(owes(X, y_mv; a = a, b = b))
    @test isnan(owvs(X, y_mv; a = a, b = b))
    @test isnan(owmmds(X, y_mv; a = a, b = b))

    # Custom weight functions that assign zero weight everywhere behave the
    # same way.
    @test isnan(owcrps(dat, 0.5; weight_func = z -> 0.0))
    @test isnan(owes(X, y_mv; weight_func = z -> 0.0))
    @test isnan(owvs(X, y_mv; weight_func = z -> 0.0))
    @test isnan(owmmds(X, y_mv; weight_func = z -> 0.0))

    # Invalid (negative) member weights still error, even when they sum to
    # zero: `dat` is symmetric about 0, so `z -> z` gives Σw = 0.
    @test_throws ArgumentError owcrps(dat, 0.5; weight_func = z -> -1.0)
    @test_throws ArgumentError owcrps(dat, 0.5; weight_func = z -> z)
end

@testitem "member-weighted tw/ow scores match R scoringRules" setup = [References] begin
    using ScoringRules
    atol = 1.0e-9
    rtol = 1.0e-7

    function load_univ_ens(id::Int)
        c, _ = References.load("ens_univ_$id")
        n_mem = length(c)
        return [c["m$j"][1] for j in 1:n_mem]
    end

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

    univ_ens = [load_univ_ens(i) for i in 1:2]
    mv_ens = [load_mv_ens(i) for i in 1:2]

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

    # Compare a possibly-NaN reference (all combined weights zero) with the
    # computed score.
    function test_ref(got, ref)
        if isnan(ref)
            @test isnan(got)
        else
            @test got ≈ ref atol = atol rtol = rtol
        end
    end

    c, n = References.load("member_w_weighted_univ")

    @testset "twcrps / owcrps with member weights" begin
        for i in 1:n
            dat = univ_ens[Int(c["ens_id"][i])]
            y = c["y"][i]
            a = c["a"][i]
            b = c["b"][i]
            wv = member_w(length(dat), Int(c["w_id"][i]))
            @test twcrps(dat, y; a = a, b = b, w = wv) ≈ c["twcrps"][i] atol = atol rtol = rtol
            test_ref(owcrps(dat, y; a = a, b = b, w = wv), c["owcrps"][i])
        end
    end

    cw, nw = References.load("member_w_weighted_mv")

    @testset "tw/ow multivariate scores with member weights" begin
        for i in 1:nw
            X = mv_ens[Int(cw["ens_id"][i])]
            y = ys_mv[Int(cw["y_id"][i])]
            a = cw["a"][i]
            b = cw["b"][i]
            p = cw["p_vs"][i]
            wv = member_w(size(X, 2), Int(cw["w_id"][i]))
            @test twes(X, y; a = a, b = b, w = wv) ≈ cw["twes"][i] atol = atol rtol = rtol
            @test twvs(X, y; p = p, a = a, b = b, w = wv) ≈ cw["twvs"][i] atol = atol rtol = rtol
            @test twmmds(X, y; a = a, b = b, w = wv) ≈ cw["twmmds"][i] atol = atol rtol = rtol
            test_ref(owes(X, y; a = a, b = b, w = wv), cw["owes"][i])
            test_ref(owvs(X, y; p = p, a = a, b = b, w = wv), cw["owvs"][i])
            test_ref(owmmds(X, y; a = a, b = b, w = wv), cw["owmmds"][i])
        end
    end

    @testset "argument validation" begin
        X = mv_ens[1]
        y = ys_mv[1]
        m = size(X, 2)
        dat = univ_ens[1]
        @test_throws DimensionMismatch twes(X, y; w = ones(m + 1))
        @test_throws ArgumentError owes(X, y; w = fill(-1.0, m))
        @test_throws DimensionMismatch owcrps(dat, 0.0; w = ones(length(dat) + 1))
        @test_throws ArgumentError twcrps(dat, 0.0; w = fill(-1.0, length(dat)))
    end

    @testset "all-zero member weights give NaN for outcome-weighted scores" begin
        # No member has positive weight, so the outcome-weighted scores are
        # undefined: R's ow*_sample return NaN, and so must we, consistently
        # across the univariate and multivariate scores.
        X = mv_ens[1]
        y = ys_mv[1]
        m = size(X, 2)
        dat = univ_ens[1]
        @test isnan(owcrps(dat, 0.0; w = zeros(length(dat))))
        @test isnan(owes(X, y; w = zeros(m)))
        @test isnan(owvs(X, y; w = zeros(m)))
        @test isnan(owmmds(X, y; w = zeros(m)))
    end
end

@testitem "pairwise-weighted twvs/owvs match R scoringRules" setup = [References] begin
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

    mv_ens = [load_mv_ens(i) for i in 1:2]

    ys_mv = [
        [0.0, 0.0, 0.0],
        [1.0, -1.0, 0.5],
        [-2.0, 2.0, -1.0],
    ]

    # Deterministic member-weight vectors, mirroring generate_references.R;
    # w_id 0 means no member weights.
    function member_w(m::Int, w_id::Int)
        w_id == 0 && return nothing
        w_id == 1 && return fill(2.0, m)
        w_id == 2 && return collect(1.0:m)
        return vcat(zeros(5), collect(1.0:(m - 5)))
    end

    # Pairwise weight matrices, mirroring wvs_list in generate_references.R.
    d = 3
    wvs_list = [
        [1 / (1 + abs(k - l)) for k in 1:d, l in 1:d],
        [(k + l) / 2 for k in 1:d, l in 1:d],
    ]

    c, n = References.load("vs_pairwise_w")

    @testset "twvs / owvs with w_vs" begin
        for i in 1:n
            X = mv_ens[Int(c["ens_id"][i])]
            y = ys_mv[Int(c["y_id"][i])]
            a = c["a"][i]
            b = c["b"][i]
            p = c["p_vs"][i]
            wv = member_w(size(X, 2), Int(c["w_id"][i]))
            wvs = wvs_list[Int(c["wvs_id"][i])]
            @test twvs(X, y; p = p, a = a, b = b, w = wv, w_vs = wvs) ≈ c["twvs"][i] atol = atol rtol = rtol
            got = owvs(X, y; p = p, a = a, b = b, w = wv, w_vs = wvs)
            ref = c["owvs"][i]
            if isnan(ref)
                @test isnan(got)
            else
                @test got ≈ ref atol = atol rtol = rtol
            end
        end
    end

    @testset "argument validation" begin
        X = mv_ens[1]
        y = ys_mv[1]
        @test_throws DimensionMismatch twvs(X, y; w_vs = ones(2, 2))
        @test_throws DimensionMismatch owvs(X, y; w_vs = ones(2, 2))
        @test_throws ArgumentError owvs(X, y; w_vs = -ones(3, 3))
        @test_throws ArgumentError twvs(
            X, y; w_vs = [1.0 2.0 3.0; 0.0 1.0 0.0; 0.0 0.0 1.0]
        )
    end
end

@testitem "tw/ow CRPS do not depend on the ensemble's axes" tags = [:sample] begin
    using ScoringRules
    using OffsetArrays

    # An ensemble with offset axes scores as the plain vector of the same
    # values; the reference values are from R scoringRules 1.1.3 on that
    # plain vector.
    v = [3.0, 1.0, 2.0, 5.0, -0.5]
    wv = [0.5, 1.0, 2.0, 0.3, 1.2]
    y = 1.5
    @test twcrps(v, y; a = 0, b = 2.5) ≈ 0.38 rtol = 1.0e-12
    @test owcrps(v, y; a = 0, b = 4) ≈ 0.3888888888888888 rtol = 1.0e-12
    for ax in (0:4, -3:1, 2:6)
        o = OffsetArray(v, ax)
        ow = OffsetArray(wv, ax)
        @test twcrps(o, y; a = 0, b = 2.5) ≈ twcrps(v, y; a = 0, b = 2.5) rtol = 1.0e-12
        @test owcrps(o, y; a = 0, b = 4) ≈ owcrps(v, y; a = 0, b = 4) rtol = 1.0e-12
        @test twcrps(o, y; a = 0, b = 2.5, w = ow) ≈
            twcrps(v, y; a = 0, b = 2.5, w = wv) rtol = 1.0e-12
        @test owcrps(o, y; a = 0, b = 4, w = ow) ≈
            owcrps(v, y; a = 0, b = 4, w = wv) rtol = 1.0e-12
        @test_throws DimensionMismatch twcrps(v, y; w = ow)
        @test_throws DimensionMismatch owcrps(v, y; w = ow)
        @test_throws DimensionMismatch owcrps(o, y; w = wv)
    end
end

@testitem "weighted CRPS does not wrap integer ensembles" tags = [:sample] begin
    using ScoringRules

    # Members and observation near the limits of each type, scored against
    # the same values as Float64 (whose scores are checked against R above).
    # A custom chaining function keeps the integer type, so the default
    # clamping alone would not show the wrap.
    for T in (UInt8, UInt32, UInt64, Int8, Int32)
        dat = T[typemin(T) + 2, typemax(T) - 10, typemax(T) - 3, typemax(T) ÷ 2, 1, 0, 7]
        y = typemax(T) - T(5)
        datf, yf = Float64.(dat), Float64(y)
        @testset "$T" begin
            @test twcrps(dat, y; a = 2, b = 1.0e30) ≈ twcrps(datf, yf; a = 2, b = 1.0e30) rtol = 1.0e-12
            @test twcrps(dat, y; chain_func = identity) ≈
                twcrps(datf, yf; chain_func = identity) rtol = 1.0e-12
            @test owcrps(dat, y; a = -1, b = 1.0e30) ≈ owcrps(datf, yf; a = -1, b = 1.0e30) rtol = 1.0e-12
            @test owcrps(dat, y; weight_func = z -> 1.0, w = 1:length(dat)) ≈
                owcrps(datf, yf; weight_func = z -> 1.0, w = 1:length(dat)) rtol = 1.0e-12
        end
    end
end

@testitem "twcrps scores offset member weights as plain ones" tags = [:sample] begin
    using ScoringRules
    using OffsetArrays: OffsetArray

    # The multivariate scores reject offset member weights; the univariate
    # twcrps shares their weight normalisation and must still accept them.
    dat = [0.3, -1.2, 0.8, 0.1]
    w = [1.0, 2.0, 0.5, 1.5]
    od, ow = OffsetArray(dat, 0:3), OffsetArray(w, 0:3)
    @test twcrps(od, 0.2; a = -1, b = 1, w = ow) ≈ twcrps(dat, 0.2; a = -1, b = 1, w = w)
end

@testitem "owes and owmmds return missing for a missing observation" begin
    using ScoringRules
    X = [0.1 0.5 -0.3 0.8; 0.2 -0.4 0.9 0.0]

    for y in ([0.0, missing], [missing, missing], Union{Missing, Float64}[0.0, 0.0])
        for kw in ((;), (; a = -1.0, b = 1.0), (; weight_func = z -> 1.0))
            if all(!ismissing, y)
                # A complete observation of the widened type scores as usual.
                @test owes(X, y; kw...) ≈ owes(X, Float64.(y); kw...)
                @test owmmds(X, y; kw...) ≈ owmmds(X, Float64.(y); kw...)
            elseif haskey(kw, :weight_func)
                continue
            else
                @test owes(X, y; kw...) === missing
                @test owmmds(X, y; kw...) === missing
            end
        end
    end

    # Member weights do not change the result for a missing observation.
    @test owes(X, [0.0, missing]; w = [1.0, 2.0, 3.0, 4.0]) === missing
    @test owmmds(X, [0.0, missing]; w = [1.0, 2.0, 3.0, 4.0]) === missing
end
