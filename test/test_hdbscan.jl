using SMLMClustering
using SMLMData
using Test
using Random

# Helper: build a 2D BasicSMLD of Emitter2DFit{Float64} from (x, y, dataset)
# tuples (microns). frame=1 throughout.
function _make_2d_smld_hdbscan(points::Vector{Tuple{Float64,Float64,Int}};
                              n_datasets::Int = maximum(p[3] for p in points))
    cam = IdealCamera(1:64, 1:64, 0.1)
    emitters = [Emitter2DFit{Float64}(
        x, y, 1000.0, 10.0, 0.01, 0.01, 50.0, 2.0;
        frame = 1, dataset = ds,
    ) for (x, y, ds) in points]
    BasicSMLD(emitters, cam, 1, n_datasets, Dict{String,Any}())
end

function _blob_hdbscan(rng, cx, cy, σ, n; dataset = 1)
    [(cx + σ * randn(rng), cy + σ * randn(rng), dataset) for _ in 1:n]
end

@testset "HDBSCAN backend" begin

    @testset "config construction" begin
        cfg = HDBSCANConfig()
        @test cfg isa AbstractClusterConfig
        @test cfg.min_points == 5
        @test cfg.min_cluster_size === nothing
        @test cfg.knn_graph_k == 30
        @test cfg.cluster_selection_method === :eom
        @test cfg.allow_single_cluster === false
        @test cfg.halo_trim_frac == 0.10
        @test cfg.use_3d === false
        @test cfg.per_dataset === true
        @test cfg.remove_unclustered === false

        cfg2 = HDBSCANConfig(min_points = 10, min_cluster_size = 20,
                             knn_graph_k = 50, cluster_selection_method = :leaf,
                             allow_single_cluster = true,
                             use_3d = true, per_dataset = false,
                             remove_unclustered = true)
        @test cfg2.min_points == 10
        @test cfg2.min_cluster_size == 20
        @test cfg2.knn_graph_k == 50
        @test cfg2.cluster_selection_method === :leaf
        @test cfg2.allow_single_cluster === true
        @test cfg2.use_3d === true
        @test cfg2.per_dataset === false
        @test cfg2.remove_unclustered === true
    end

    @testset "argument validation" begin
        smld = _make_2d_smld_hdbscan([(0.0, 0.0, 1)])
        @test_throws ArgumentError cluster(smld, HDBSCANConfig(min_points = 0))
        @test_throws ArgumentError cluster(smld, HDBSCANConfig(knn_graph_k = 0))
        @test_throws ArgumentError cluster(smld, HDBSCANConfig(min_cluster_size = 1))
        @test_throws ArgumentError cluster(smld, HDBSCANConfig(cluster_selection_method = :bogus))
    end

    @testset "halo trimming keeps a diffuse cluster within its physical extent" begin
        # Regression for the HDBSCAN over-assignment bug: raw HDBSCAN* labels every
        # point under a selected cluster's branch, so a diffuse cluster near the noise
        # floor sweeps in background far beyond itself. halo_trim_frac (default 0.10) must
        # keep its members within the cluster's physical extent (~0.7µm here).
        rng = Xoshiro(20260627)
        pts = Tuple{Float64,Float64,Int}[]
        append!(pts, _blob_hdbscan(rng, 1.5, 2.5, 0.03, 400))   # dense
        append!(pts, _blob_hdbscan(rng, 3.5, 2.5, 0.20, 400))   # diffuse, near noise floor
        for _ in 1:150
            push!(pts, (5.0 * rand(rng), 5.0 * rand(rng), 1))   # uniform background
        end
        smld = _make_2d_smld_hdbscan(pts; n_datasets = 1)

        # (label, max radius from the diffuse core) of the cluster covering (3.5, 2.5)
        diffuse_radius = function (o)
            lab = [e.id for e in o.emitters]
            X = [e.x for e in o.emitters]; Y = [e.y for e in o.emitters]
            dl = lab[argmin((X .- 3.5) .^ 2 .+ (Y .- 2.5) .^ 2)]
            mem = findall(==(dl), lab)
            (dl, maximum(sqrt.((X[mem] .- 3.5) .^ 2 .+ (Y[mem] .- 2.5) .^ 2)))
        end

        out, info = cluster(smld, HDBSCANConfig(min_points = 10, min_cluster_size = 25,
                                                per_dataset = false))
        @test info.n_clusters == 2
        dl, rmax = diffuse_radius(out)
        @test dl > 0
        @test rmax < 0.8                     # physical edge ≈ 0.7µm

        # halo_trim_frac = 0 disables trimming → the wide halo returns
        out0, info0 = cluster(smld, HDBSCANConfig(min_points = 10, min_cluster_size = 25,
                                                  per_dataset = false, halo_trim_frac = 0.0))
        @test info0.n_clusters == 2
        dl0, rmax0 = diffuse_radius(out0)
        @test dl0 > 0
        @test rmax0 > 1.4

        # out-of-range halo_trim_frac is rejected
        @test_throws ArgumentError cluster(smld,
            HDBSCANConfig(halo_trim_frac = 1.0, per_dataset = false))
    end

    # Planted clusters of different widths on a uniform background, in random order.
    function _mixed_scene(rng; n_clusters = 12, per = 60, n_background = 280)
        pts = Tuple{Float64,Float64,Int}[]
        for _ in 1:n_clusters
            append!(pts, _blob_hdbscan(rng, 1 + 8rand(rng), 1 + 8rand(rng), 0.01 + 0.2rand(rng), per))
        end
        append!(pts, [(10rand(rng), 10rand(rng), 1) for _ in 1:n_background])
        return shuffle!(rng, pts)
    end
    _labels(smld) = [e.id for e in smld.emitters]
    _first_seen(l) = (d = Dict{Int,Int}(); [v == 0 ? 0 : get!(d, v, length(d) + 1) for v in l])

    @testset "spanning tree equals Prim's on the complete graph" begin
        # Prim's algorithm on the dense mutual-reachability matrix, no kNN graph.
        function prim_weights(X, m)
            n = size(X, 2)
            D = [hypot(X[1, i] - X[1, j], X[2, i] - X[2, j]) for i in 1:n, j in 1:n]
            core = [sort(D[:, i])[m + 1] for i in 1:n]
            W = [max(D[i, j], core[i], core[j]) for i in 1:n, j in 1:n]
            key = W[:, 1]; done = falses(n); done[1] = true; out = Float64[]
            for _ in 2:n
                j = argmin(ifelse.(done, Inf, key))
                push!(out, key[j]); done[j] = true
                key .= min.(key, @view W[:, j])
            end
            return sort!(out)
        end
        for seed in 1:3, (m, k) in ((5, 30), (5, 2), (40, 30), (20, 999))
            pts = _mixed_scene(Xoshiro(seed); per = 20, n_background = 100)
            X = [p[r] for r in 1:2, p in pts]
            mst = SMLMClustering._mreach_mst(X, m, k)
            @test length(mst) == size(X, 2) - 1
            @test [e[1] for e in mst] ≈ prim_weights(X, m) rtol = 1e-12
        end
        # coincident points: zero-weight edges, and the tree still spans
        X = hcat(repeat([1.0, 1.0], 1, 8), repeat([4.0, 2.0], 1, 8), rand(Xoshiro(1), 2, 30))
        @test [e[1] for e in SMLMClustering._mreach_mst(X, 3, 4)] ≈ prim_weights(X, 3) rtol = 1e-12
    end

    @testset "labels do not depend on emitter order or knn_graph_k" begin
        for seed in 1:3
            rng = Xoshiro(10 + seed)
            pts = _mixed_scene(rng)
            n = length(pts)
            smld = _make_2d_smld_hdbscan(pts)
            ref = _labels(cluster(smld, HDBSCANConfig())[1])
            for k in (4, 300)
                @test _labels(cluster(smld, HDBSCANConfig(knn_graph_k = k))[1]) == ref
            end
            perm = randperm(rng, n)
            shuffled = zeros(Int, n)
            shuffled[perm] = _labels(cluster(_make_2d_smld_hdbscan(pts[perm]), HDBSCANConfig())[1])
            @test _first_seen(shuffled) == _first_seen(ref)
        end
    end

    @testset "halo trimming keeps the middle of a cluster with substructure" begin
        # Two dense clumps inside a broad cluster: the broad cluster is selected, and
        # points that left a clump inside it were in it for its whole life.
        for seed in 1:3
            rng = Xoshiro(seed)
            pts = vcat(_blob_hdbscan(rng, 4.0, 4.0, 0.5, 1500), _blob_hdbscan(rng, 4.3, 4.2, 0.12, 200),
                       _blob_hdbscan(rng, 3.7, 3.8, 0.12, 200), _blob_hdbscan(rng, 12.0, 4.0, 0.5, 800),
                       [(16rand(rng), 8rand(rng), 1) for _ in 1:300])
            out, info = cluster(_make_2d_smld_hdbscan(pts),
                                HDBSCANConfig(min_points = 10, min_cluster_size = 30))
            @test info.n_clusters == 2
            middle = [hypot(p[1] - 4, p[2] - 4) < 0.5 || hypot(p[1] - 12, p[2] - 4) < 0.5 for p in pts]
            @test count(_labels(out)[middle] .== 0) == 0
            @test info.n_noise > 0                       # the outer halo is still trimmed
        end
    end

    @testset "spanning tree and clusters on exact ties" begin
        prim_total(X, m) = begin
            n = size(X, 2)
            D = [sqrt(sum(abs2, X[:, i] - X[:, j])) for i in 1:n, j in 1:n]
            core = [sort(D[:, i])[m + 1] for i in 1:n]
            key = fill(Inf, n); key[1] = 0.0; done = falses(n); total = 0.0
            for _ in 1:n
                j = argmin(ifelse.(done, Inf, key)); done[j] = true; total += key[j]
                key .= min.(key, max.(D[:, j], core, core[j]))
            end
            total
        end
        # A search that asks for more neighbors than lie outside the component.
        pts = [(99i, 100j, 100k) for i in -4:6 for j in -4:4 for k in -4:4 if max(abs(j), abs(k)) == 4]
        append!(pts, [(x, y, z) for x in (-12, 210) for (y, z) in ((205, 0), (-205, 0), (0, 205))])
        append!(pts, [(0, 0, -213), (0, 0, 0), (210, 0, 0)])
        X = Float64[p[d] for d in 1:3, p in pts]
        @test sum(e[1] for e in SMLMClustering._mreach_mst(X, 3, 3)) ≈ prim_total(X, 3) rtol = 1e-12

        # Coordinates on a grid: labels equal, ids included, for every order and width.
        run(pts; kw...) = _labels(cluster(_make_2d_smld_hdbscan(pts), HDBSCANConfig(; kw...))[1])
        line = [(0.0, 1.0, 1), (1.0, 1.0, 1), (2.0, 1.0, 1), (3.0, 1.0, 1)]
        kw = (min_points = 1, min_cluster_size = 2, knn_graph_k = 3)
        @test run(line; kw...)[[1, 4, 2, 3]] == run(line[[1, 4, 2, 3]]; kw...)
        for seed in 1:6, method in (:eom, :leaf)
            rng = Xoshiro(seed)
            grid = unique((round(p[1] / 0.01) * 0.01, round(p[2] / 0.01) * 0.01, 1)
                          for p in _mixed_scene(rng; per = 40, n_background = 200))
            ref = run(grid; cluster_selection_method = method)
            for k in (2, 200)
                @test run(grid; cluster_selection_method = method, knn_graph_k = k) == ref
            end
            q = randperm(rng, length(grid))
            @test run(grid[q]; cluster_selection_method = method) == ref[q]
        end
    end

    @testset "halo trimming around coincident emitters" begin
        for seed in 1:5
            rng = Xoshiro(seed)
            pts = vcat(_blob_hdbscan(rng, 2.0, 2.0, 0.05, 60), _blob_hdbscan(rng, 4.0, 2.0, 0.05, 60))
            append!(pts, fill(pts[1], 19))
            out, _ = cluster(_make_2d_smld_hdbscan(pts), HDBSCANConfig(min_cluster_size = 20))
            @test count(>(0), _labels(out)[1:60]) > 50
        end
    end

end
