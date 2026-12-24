using SMLMClustering
# The reuse primitive is public but not exported — bring the names into scope explicitly.
using SMLMClustering: build_precision_neighbor_graph, precision_dbscan_labels,
                      precision_dbscan_labels!, PrecisionNeighborGraph
using SMLMData
using Test
using Random
include(joinpath(@__DIR__, "long", "utils", "helpers.jl"))   # _ref_dbscan_classical

# Same 2D SMLD builder shape as `_make_2d_smld` in long/utils/helpers.jl (precision σ_x = σ_y = 0.01 μm).
function _make_prec_smld(points::Vector{Tuple{Float64,Float64,Int}};
                         σ::Float64 = 0.01,
                         n_datasets::Int = maximum(p[3] for p in points))
    cam = IdealCamera(1:64, 1:64, 0.1)
    emitters = [Emitter2DFit{Float64}(
        x, y, 1000.0, 10.0, σ, σ, 50.0, 2.0;
        frame = 1, dataset = ds,
    ) for (x, y, ds) in points]
    BasicSMLD(emitters, cam, 1, n_datasets, Dict{String,Any}())
end

_prec_blob(rng, cx, cy, σ, n; dataset = 1) =
    [(cx + σ * randn(rng), cy + σ * randn(rng), dataset) for _ in 1:n]

@testset "Precision-weighted DBSCAN" begin

    # ---- primitive: neighbor graph -----------------------------------------
    @testset "build_precision_neighbor_graph — CSR + geometry" begin
        coords = [0.0 1.0 2.0; 0.0 0.0 0.0]      # 3 collinear points, spacing 1
        g = build_precision_neighbor_graph(coords, 2.5)
        @test g isa PrecisionNeighborGraph
        @test g.n == 3
        @test g.dims == 2
        @test g.max_radius == 2.5
        @test g.offsets == [1, 3, 5, 7]           # full adjacency within 2.5
        @test g.neighbors == [2, 3, 1, 3, 1, 2]   # index-sorted per point
        @test g.dists ≈ [1.0, 2.0, 1.0, 1.0, 2.0, 1.0]

        # tighter radius drops the far pair (1↔3, d=2)
        g2 = build_precision_neighbor_graph(coords, 1.5)
        @test g2.offsets == [1, 2, 4, 5]
        @test g2.neighbors == [2, 1, 3, 2]

        # empty input is well-formed
        ge = build_precision_neighbor_graph(zeros(2, 0), 1.0)
        @test ge.n == 0 && isempty(ge.neighbors) && ge.offsets == [1]

        @test_throws ArgumentError build_precision_neighbor_graph(zeros(2, 3), 0.0)
        @test_throws ArgumentError build_precision_neighbor_graph(zeros(4, 3), 1.0)  # bad dims
    end

    # ---- primitive: label pass ---------------------------------------------
    @testset "precision_dbscan_labels — thresholds + branches" begin
        coords = [0.0 1.0 2.0; 0.0 0.0 0.0]
        g = build_precision_neighbor_graph(coords, 2.5)
        σ = [1.0, 1.0, 1.0]

        # nsigma=0.6 → active iff d < 0.6*(1+1)=1.2 → the two unit edges → one CC
        @test precision_dbscan_labels(g, σ, 0.6; min_points = 0) == [1, 1, 1]
        # nsigma=0.4 → threshold 0.8 → no active edge → three singletons
        @test precision_dbscan_labels(g, σ, 0.4; min_points = 0) == [1, 2, 3]
        # core-point, self-inclusive minPts: min_points=2 → core iff active degree ≥ 1,
        # so all three points are core → one cluster
        @test precision_dbscan_labels(g, σ, 0.6; min_points = 2) == [1, 1, 1]

        # add an isolated 4th point → noise under the core-point branch
        coords4 = [0.0 1.0 2.0 10.0; 0.0 0.0 0.0 0.0]
        g4 = build_precision_neighbor_graph(coords4, 2.5)
        @test precision_dbscan_labels(g4, fill(1.0, 4), 0.6; min_points = 2) == [1, 1, 1, 0]
        # min_points=0 labels every point (singleton gets its own id)
        @test precision_dbscan_labels(g4, fill(1.0, 4), 0.6; min_points = 0) == [1, 1, 1, 2]

        # in-place form matches the allocating form
        buf = Vector{Int}(undef, 3)
        @test precision_dbscan_labels!(buf, g, σ, 0.6; min_points = 0) === buf
        @test buf == [1, 1, 1]

        # superset guard: nsigma*2*max(σ) must not exceed max_radius
        @test_throws ArgumentError precision_dbscan_labels(g, σ, 2.0; min_points = 0)  # need 4.0 > 2.5
        @test_throws ArgumentError precision_dbscan_labels(g, [1.0, 1.0], 0.6)      # σ length ≠ n
        @test_throws ArgumentError precision_dbscan_labels(g, σ, 0.0)               # nsigma ≤ 0
    end

    # ---- the reuse invariant that BaGoL depends on -------------------------
    @testset "cache reuse: coarse-built graph == tight-built graph" begin
        rng = Xoshiro(7)
        pts = [(0.10 + 0.02 * randn(rng), 0.10 + 0.02 * randn(rng)) for _ in 1:40]
        append!(pts, [(0.60 + 0.02 * randn(rng), 0.60 + 0.02 * randn(rng)) for _ in 1:40])
        coords = Matrix(reshape(reduce(vcat, ([p[1], p[2]] for p in pts)), 2, :))  # 2×N
        n = size(coords, 2)
        σ = fill(0.03, n)
        for ns in (2.0, 3.0, 4.0), mp in (0, 3)
            tight = build_precision_neighbor_graph(coords, ns * 2 * maximum(σ))
            coarse = build_precision_neighbor_graph(coords, 5.0 * 2 * maximum(σ))  # superset
            lt = precision_dbscan_labels(tight, σ, ns; min_points = mp)
            lc = precision_dbscan_labels(coarse, σ, ns; min_points = mp, check_superset = false)
            @test lt == lc                       # identical partition AND canonical ids
        end
    end

    @testset "strict boundary + heterogeneous-σ reuse + zero σ" begin
        # d == threshold is NOT active (strict `<`): two points 1.0 apart, σ=0.5 each,
        # nsigma=1.0 → threshold exactly 1.0 → not linked.
        gb = build_precision_neighbor_graph([0.0 1.0; 0.0 0.0], 1.0)
        @test precision_dbscan_labels(gb, [0.5, 0.5], 1.0; min_points = 0) == [1, 2]
        gb2 = build_precision_neighbor_graph([0.0 1.0; 0.0 0.0], 1.5)
        @test precision_dbscan_labels(gb2, [0.5, 0.5], 1.01; min_points = 0) == [1, 1]  # d=1.0 < 1.01

        # reuse invariant holds with per-point heterogeneous σ_eff (the realistic case)
        rng = Xoshiro(99)
        coords = Matrix(reshape(reduce(vcat,
            ([0.1 + 0.03 * randn(rng), 0.1 + 0.03 * randn(rng)] for _ in 1:60)), 2, :))
        n = size(coords, 2)
        σ = [0.02 + 0.03 * (i / n) for i in 1:n]
        for ns in (2.0, 3.5), mp in (0, 3)
            tight = build_precision_neighbor_graph(coords, ns * 2 * maximum(σ))
            coarse = build_precision_neighbor_graph(coords, 4.0 * 2 * maximum(σ))
            @test precision_dbscan_labels(tight, σ, ns; min_points = mp) ==
                  precision_dbscan_labels(coarse, σ, ns; min_points = mp, check_superset = false)
        end

        # all-zero precision → config cannot form a neighborhood → ArgumentError
        smld0 = _make_prec_smld([(0.0, 0.0, 1), (0.01, 0.0, 1)]; σ = 0.0)
        @test_throws ArgumentError cluster(smld0, PrecisionDBSCANConfig(nsigma = 5.0, per_dataset = false))
    end

    @testset "core-point branch: multi-cluster ids + border tie-break" begin
        # two separated pairs → two components; min_points=1 → all core; canonical ids by index
        gc = build_precision_neighbor_graph([0.0 0.01 1.0 1.01; 0.0 0.0 0.0 0.0], 0.2)
        @test precision_dbscan_labels(gc, fill(0.1, 4), 1.0; min_points = 1) == [1, 1, 2, 2]
        @test precision_dbscan_labels(gc, fill(0.1, 4), 1.0; min_points = 0) == [1, 1, 2, 2]

        # Border adjacent to two distinct core clusters joins the LOWER-id one.
        # A = idx 1-5 (blob at x≈0 + antenna idx5), B = idx 6-10 (blob at x≈1 + antenna
        # idx10). P = idx11 midway with large σ (0.40) reaches one antenna in each cluster,
        # active degree 2. With self-inclusive min_points=4 (core iff active degree ≥ 3),
        # P (degree 2) is a *border*, not a core bridge, so A and B stay disjoint. A is
        # labeled 1 (first core by index), B is 2 → P joins 1.
        xs = [0.0, 0.02, 0.0, 0.02, 0.07, 1.0, 1.02, 1.0, 1.02, 0.93, 0.5]
        ys = [0.0, 0.0, 0.02, 0.02, 0.01, 0.0, 0.0, 0.02, 0.02, 0.01, 0.01]
        coords = permutedims(hcat(xs, ys))            # 2×11, columns = points
        σ = [fill(0.05, 10); 0.40]
        gp = build_precision_neighbor_graph(coords, 0.80)
        @test precision_dbscan_labels(gp, σ, 1.0; min_points = 4) ==
              [1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 1]
    end

    @testset "min_points == classical DBSCAN minPts (self-inclusive)" begin
        # 5 collinear points (radius 1.5 → interior active degree 2, endpoints 1) + 1
        # isolated point. The self-inclusive fix makes precision's min_points identical
        # to classical DBSCAN's minPts across the core/border/noise regimes (checked
        # against the brute-force classical reference in long/utils/helpers.jl):
        # min_points=3 clusters the whole chain (it was ALL-NOISE under the old
        # self-exclusive count) and marks the isolated point noise.
        X = [0.0 1.0 2.0 3.0 4.0 20.0; 0.0 0.0 0.0 0.0 0.0 0.0]
        g = build_precision_neighbor_graph(X, 30.0)
        σ = fill(1.0, 6)                      # threshold = nsigma·2; nsigma=0.75 → 1.5
        for m in (2, 3, 4)
            ref, _ = _ref_dbscan_classical(X, 1.5, m)
            @test precision_dbscan_labels(g, σ, 0.75; min_points = m) == ref
        end
        @test precision_dbscan_labels(g, σ, 0.75; min_points = 3) == [1, 1, 1, 1, 1, 0]
    end

    # ---- SMLD-facing config ------------------------------------------------
    @testset "PrecisionDBSCANConfig construction + defaults" begin
        cfg = PrecisionDBSCANConfig(nsigma = 5.0)
        @test cfg isa AbstractClusterConfig
        @test cfg.nsigma == 5.0
        @test cfg.min_points == 5
        @test cfg.use_3d === false
        @test cfg.per_dataset === true
        @test cfg.remove_unclustered === false
    end

    @testset "config validation" begin
        smld = _make_prec_smld([(0.0, 0.0, 1), (1.0, 1.0, 1)])
        @test_throws ArgumentError cluster(smld, PrecisionDBSCANConfig(nsigma = 0.0))
        @test_throws ArgumentError cluster(smld, PrecisionDBSCANConfig(nsigma = 5.0, min_points = 0))
    end

    @testset "use_3d on 2D data errors" begin
        smld = _make_prec_smld([(0.0, 0.0, 1), (1.0, 1.0, 1)])
        @test_throws ErrorException cluster(smld, PrecisionDBSCANConfig(nsigma = 5.0, use_3d = true))
    end

    @testset "each localization searches the radius of its own precision" begin
        # Labels against a brute-force graph at mixed precisions, and the memory of a
        # call in which one localization has a precision 100 times the others'.
        for seed in 1:5
            rng = Xoshiro(seed)
            n = 300
            X = 3 .* rand(rng, 2, n)
            σ = 0.01 .+ 0.04 .* rand(rng, n)
            σ[7] = 0.5
            em = [Emitter2DFit{Float64}(X[1, i], X[2, i], 1000.0, 10.0, σ[i], σ[i], 50.0, 2.0;
                                        frame = 1, dataset = 1) for i in 1:n]
            smld = BasicSMLD(em, IdealCamera(1:64, 1:64, 0.1), 1, 1, Dict{String,Any}())
            for m in (1, 3, 5)
                g = build_precision_neighbor_graph(X, 2 * 2 * maximum(σ))
                ref = precision_dbscan_labels(g, σ, 2.0; min_points = m)
                sizes = [count(==(k), ref) for k in 1:maximum(ref)]
                kept = cumsum(sizes .>= m) .* (sizes .>= m)
                out, _ = cluster(smld, PrecisionDBSCANConfig(nsigma = 2.0, min_points = m))
                @test [e.id for e in out.emitters] == [l == 0 ? 0 : kept[l] for l in ref]
            end
        end
        rng = Xoshiro(1)
        pts = [(6rand(rng), 6rand(rng), 1) for _ in 1:4000]
        smld = _make_prec_smld(pts)
        cfg = PrecisionDBSCANConfig(nsigma = 3.0)
        cluster(smld, cfg)
        usual = @allocated cluster(smld, cfg)
        smld.emitters[1].σ_x = smld.emitters[1].σ_y = 1.0
        @test (@allocated cluster(smld, cfg)) < 3 * usual
        for bad in (NaN, Inf)       # Inf joined the whole field into one cluster
            smld.emitters[1].σ_x = bad
            @test_throws "is NaN or Inf" cluster(smld, cfg)
        end
        # precisions that are zero or negative
        em = [Emitter3DFit{Float64}(1.0 + dx, 1.0, 0.0, 1000.0, 10.0, s, s, sz, 50.0, 2.0; frame = 1, dataset = 1)
              for (dx, s, sz) in ((0.0, 0.02, 0.02), (0.005, 0.01, -0.01), (0.007, 0.0, 0.0))]
        smld = BasicSMLD(em, IdealCamera(1:64, 1:64, 0.1), 1, 1, Dict{String,Any}())
        out, _ = cluster(smld, PrecisionDBSCANConfig(nsigma = 1.0, min_points = 2, use_3d = true))
        @test [e.id for e in out.emitters] == [1, 1, 1]
    end

end
