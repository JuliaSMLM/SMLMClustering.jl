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

    # HDBSCAN* (Campello 2013) by its definition, on the full mutual-reachability matrix:
    # a group splits into the parts that hold together below its heaviest necessary link,
    # all links of that weight cut at once. Returns the clusters as lists of points.
    function _brute_force_hdbscan(X, m, mcs; method = :eom, trim = 0.10)
        n = size(X, 2)
        D = [sqrt(sum(abs2, X[:, i] - X[:, j])) for i in 1:n, j in 1:n]
        core = [sort(D[:, i])[m + 1] for i in 1:n]
        W = [i == j ? 0.0 : max(D[i, j], core[i], core[j]) for i in 1:n, j in 1:n]
        function heaviest_link(S)                        # Prim's algorithm inside S
            key = W[S, S[1]]; done = falses(length(S)); done[1] = true; h = 0.0
            for _ in 2:length(S)
                j = argmin(ifelse.(done, Inf, key))
                h = max(h, key[j]); done[j] = true
                key .= min.(key, W[S, S[j]])
            end
            return h
        end
        function parts(S, w)
            left = Set(S); out = Vector{Int}[]
            while !isempty(left)
                part = [pop!(left)]
                for i in part, j in collect(left)        # part grows while it is read
                    W[i, j] < w && (push!(part, j); delete!(left, j))
                end
                push!(out, part)
            end
            return out
        end
        function clusters(S, birth, root)                # (stability, clusters) of the best choice
            all_points = S; stability = 0.0; left = Tuple{Vector{Int},Float64}[]
            while true
                w = heaviest_link(S); λ = 1 / w
                ps = parts(S, w)
                big = filter(p -> length(p) >= mcs, ps)
                stays = length(big) == 1 ? big[1] : Int[]
                isfinite(λ) && (stability += (λ - birth) * (length(S) - length(stays)))
                if length(big) == 1
                    push!(left, (setdiff(S, stays), λ)); S = stays
                    continue
                end
                kids = [clusters(p, λ, false) for p in big]
                kids_stability = sum(sort([k[1] for k in kids]); init = 0.0)
                if root || !(isempty(kids) || (method === :eom && stability >= kids_stability))
                    return kids_stability, reduce(vcat, [k[2] for k in kids]; init = Vector{Int}[])
                end
                halo = [p for (ps, l) in left if isfinite(λ) && l - birth < trim * (λ - birth) for p in ps]
                return stability, [setdiff(all_points, halo)]
            end
        end
        return clusters(collect(1:n), 0.0, true)[2]
    end

    @testset "clusters equal brute force, in any emitter order and for any knn_graph_k" begin
        # Random coordinates, a grid with many exact ties (its step is a power of two, so
        # equal spacings are equal numbers), and 19 coincident emitters.
        for seed in 1:4, step in (0.0, 1 / 16), method in (:eom, :leaf)
            rng = Xoshiro(seed)
            pts = _mixed_scene(rng; per = 20, n_background = 100)
            step > 0 && (pts = unique((step * round(x / step), step * round(y / step), 1) for (x, y, _) in pts))
            append!(pts, fill(pts[1], 19))
            X = [p[r] for r in 1:2, p in pts]
            cfg(k) = HDBSCANConfig(cluster_selection_method = method, knn_graph_k = k)
            labels = _labels(cluster(_make_2d_smld_hdbscan(pts), cfg(30))[1])
            found = [findall(==(c), labels) for c in 1:maximum(labels)]
            @test Set(found) == Set(sort.(_brute_force_hdbscan(X, 5, 5; method)))
            @test _labels(cluster(_make_2d_smld_hdbscan(pts), cfg(1))[1]) == labels
            q = randperm(rng, length(pts))               # the cluster ids are kept too
            @test _labels(cluster(_make_2d_smld_hdbscan(pts[q]), cfg(30))[1]) == labels[q]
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

end
