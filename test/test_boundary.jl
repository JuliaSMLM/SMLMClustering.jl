using SMLMClustering
using SMLMData
using SMLMSim
using Test
using Random
using Statistics
include(joinpath(@__DIR__, "long", "utils", "helpers.jl"))

const SC = SMLMClustering
ring_area(x, y, k) = SC._shoelace([(x[i], y[i]) for i in k[1:(end - 1)]])   # > 0: counterclockwise

# n points spread evenly over the part of [-R, R]² where inside(u, v) holds (u, v in -1:1).
function shape_points(rng, n, R, inside)
    x = Float64[]; y = Float64[]
    while length(x) < n
        u, v = 2rand(rng) - 1, 2rand(rng) - 1
        inside(u, v) && (push!(x, R * u); push!(y, R * v))
    end
    return x, y
end
disc(u, v) = u^2 + v^2 <= 1
bay(u, v) = disc(u, v) && !(u > 0 && abs(v) < 0.4)              # a disc with a slot from the right
ringshape(u, v) = 0.36 <= u^2 + v^2 <= 1
const SLOT = 0.4 * sqrt(1 - 0.16) + asin(0.4)                    # area of the slot, unit disc

# A labeled SMLD: one (points, dataset, id) per cluster.
function labeled(clusters...)
    smld = _make_2d_smld([(x, y, ds) for ((xs, ys), ds, _) in clusters for (x, y) in zip(xs, ys)])
    ids = [id for ((xs, _), _, id) in clusters for _ in xs]
    foreach((e, id) -> (e.id = id), smld.emitters, ids)
    return smld
end
stats(smld; kw...) = boundary_statistics(smld, boundary_clusters(smld, BoundaryClustersConfig(; kw...))[2])[2]

@testset "cluster outlines" begin

    @testset "configs and argument errors" begin
        cfg = BoundaryClustersConfig()
        @test cfg isa SMLMData.AbstractSMLMConfig
        @test cfg.shrink == 0.5
        @test cfg.per_dataset === DBSCANConfig(eps_nm = 1.0).per_dataset === true
        x3 = [0.0, 1.0, 0.5]; y3 = [0.0, 0.0, 1.0]
        @test_throws ArgumentError boundary_cluster(x3, y3; shrink = -0.1)
        @test_throws ArgumentError boundary_cluster(x3, y3; shrink = 1.1)
        @test_throws ArgumentError boundary_cluster([1.0, 2.0], [1.0])
        @test_throws ArgumentError boundary_cluster([x3; NaN], [y3; 0.0])
        smld = labeled(((x3, y3), 1, 1))
        @test_throws ArgumentError boundary_clusters(smld, BoundaryClustersConfig(shrink = 1.5))
        @test_throws "SMLMClusteringFiguresExt" plot_clusters(smld, smld, ClusterPlotConfig())
    end

    @testset "few points, one line, one place" begin
        @test boundary_cluster(Float64[], Float64[]) == Int[]
        @test boundary_cluster([1.0], [1.0]) == [1]
        @test boundary_cluster([1.0, 2.0], [0.0, 0.0]) == [1, 2, 1]
        @test boundary_cluster([0.0, 1.0, 0.5], [0.0, 0.0, 1.0]) == [1, 2, 3, 1]
        @test boundary_cluster([0.0, 0.5, 1.0], [0.0, 1.0, 0.0]) == [1, 3, 2, 1]    # given clockwise
        @test boundary_cluster([3.0, 1, 2, 5, 4], [3.0, 1, 2, 5, 4]) == [2, 4, 2]
        @test boundary_cluster(fill(1.0, 5), fill(2.0, 5)) == [1]
        @test boundary_cluster([1.0, 1, 1, 2, 2], [1.0, 1, 1, 2, 2]) == [1, 4, 1]
        s = stats(labeled((([1.0, 2, 3], [1.0, 2, 3]), 1, 1)))
        @test isnan(s.area[1]) && isnan(s.perimeter[1])
        @test s.cluster_width[1] ≈ sqrt(8)
    end

    @testset "small sets with a known outline" begin
        # The answer of MATLAB's boundary() at shrink 0, 0.5 and 1, as its user reported it.
        x = [0.0, 1, 2, 3, 3, 2, 1, 0]; y = [0.0, 1, 1, 0, 3, 2, 2, 3]
        for shrink in (0, 0.5, 1)
            @test boundary_cluster(x, y; shrink) == [1, 4, 5, 8, 1]
        end
        x = [0.0, 1.0, 2.0, 3.0, 3.0, 0.0]; y = [0.0, 1.0, 1.0, 0.0, 2.0, 2.0]
        @test boundary_cluster(x, y; shrink = 0) == [1, 4, 5, 6, 1]
        # Points on a grid: every outline is the square.
        gx = [Float64(i) for i in 0:5 for _ in 0:5]; gy = [Float64(j) for _ in 0:5 for j in 0:5]
        for shrink in (0, 0.5, 1)
            @test ring_area(gx, gy, boundary_cluster(gx, gy; shrink)) == 25
        end
    end

    @testset "the outline holds the cluster and has its area" begin
        for (inside, area) in ((disc, π), (bay, π - SLOT)), shrink in (0.5, 1)
            ratio = map(1:10) do seed
                x, y = shape_points(Xoshiro(seed), 1000, 0.1, inside)
                ring_area(x, y, boundary_cluster(x, y; shrink)) / (0.01 * area)
            end
            @test 0.85 < minimum(ratio) && maximum(ratio) < 1.05
        end
        rng = Xoshiro(3)
        for inside in (disc, bay, ringshape), n in (4, 10, 60, 300), shrink in (0, 0.2, 0.5, 1)
            x, y = shape_points(rng, n, 0.1, inside)
            k = boundary_cluster(x, y; shrink)
            @test k[1] == k[end] && allunique(k[2:end]) && ring_area(x, y, k) > 0
            cell = [CellPolygon([(x[i], y[i]) for i in k[1:(end - 1)]])]
            @test all(in_region(x[i], y[i], cell) for i in 1:n)
            # Another order, and the points repeated: the same outline.
            p = shuffle(rng, 1:n)
            @test p[boundary_cluster(x[p], y[p]; shrink)] == k
            @test boundary_cluster([x; x], [y; y]; shrink) == k
        end
        # A larger shrink never gives a larger outline.
        x, y = shape_points(rng, 300, 0.1, bay)
        a = [ring_area(x, y, boundary_cluster(x, y; shrink)) for shrink in 0:0.1:1]
        @test issorted(a; rev = true) && a[1] > a[end]
    end

    @testset "clusters of several datasets" begin
        rng = Xoshiro(4)
        blob(cx, cy) = (cx .+ 0.02 .* randn(rng, 60), cy .+ 0.02 .* randn(rng, 60))
        a, b = blob(1.0, 1.0), blob(3.0, 3.0)
        smld = _make_2d_smld([[(x, y, 1) for (x, y) in zip(a...)]; [(x, y, 2) for (x, y) in zip(b...)]])
        smld_out, info = cluster(smld, DBSCANConfig(eps_nm = 50.0))
        same, binfo = boundary_clusters(smld_out, BoundaryClustersConfig())
        @test same === smld_out
        @test binfo.n_clusters == info.n_clusters == 2
        @test binfo.cluster_keys == [(1, 1), (2, 1)]
        @test maximum(binfo.boundaries_x[1]) < 2 < minimum(binfo.boundaries_x[2])
        same, s = boundary_statistics(smld_out, binfo; algorithm = info.algorithm)
        @test same === smld_out
        @test s.n_pts_per_cluster == info.cluster_sizes
        @test (s.n_locs_in, s.n_clustered, s.n_noise) == (info.n_locs_in, info.n_clustered, info.n_noise)
        @test s.algorithm === :dbscan && s.shrink == 0.5
        # Each is alone in its dataset, so it has no neighbor; pooled, they are neighbors.
        @test all(isnan, s.min_c2c_dists) && isnan(s.min_c2c_dist) && isnan(s.min_e2e_dist)
        pooled = cluster(smld, DBSCANConfig(eps_nm = 50.0, per_dataset = false))[1]
        s = stats(pooled; per_dataset = false)
        @test s.cluster_keys == [(1, 1), (1, 2)]
        @test s.min_c2c_dist ≈ sqrt(8) atol = 0.02
        # Another SMLD than the one that was outlined.
        @test_throws ArgumentError boundary_statistics(smld, binfo)
        # The same clusters by name, but labeled again with a smaller radius: other outlines.
        again = cluster(smld, DBSCANConfig(eps_nm = 12.0, min_points = 5))[1]
        for e in again.emitters
            e.id > 1 && (e.id = 0)
        end
        @test boundary_clusters(again, BoundaryClustersConfig())[2].cluster_keys == binfo.cluster_keys
        @test_throws "outlines in binfo" boundary_statistics(again, binfo)
        # No clusters.
        empty_ = stats(smld)
        @test empty_.n_clusters == 0 && isempty(empty_.area) && isnan(empty_.min_c2c_dist)
    end

    @testset "statistics of known shapes" begin
        rng = Xoshiro(5)
        x, y = shape_points(rng, 5000, 0.1, disc)
        s = stats(labeled(((x, y), 1, 1)); shrink = 1.0)
        @test s.equiv_radius[1] ≈ 0.1 rtol = 0.03
        @test s.cluster_width[1] ≈ 0.2 rtol = 0.01
        @test s.n_pts_per_area[1] ≈ 5000 / (π * 0.01) rtol = 0.06
        @test s.areaTight[1] == s.area[1] <= s.areaConvex[1]
        @test s.circularity[1] > 0.9 && s.solidity[1] > 0.95
        s = stats(labeled((shape_points(rng, 5000, 0.1, bay), 1, 1)))
        @test s.solidity[1] ≈ (π - SLOT) / π rtol = 0.1          # the hull closes the slot
        for v in (s.compactness, s.circularity, s.convexity, s.solidity)
            @test 0 < v[1] <= 1
        end
        g = 0.03 .* randn(rng, 2, 5000)
        s = stats(labeled(((g[1, :], g[2, :]), 1, 1)))
        @test s.sigma_actual[1] ≈ 0.03 rtol = 0.03
        @test s.center[1][1] ≈ mean(g[1, :]) && s.center[1][2] ≈ mean(g[2, :])
        nn = [minimum(hypot(g[1, i] - g[1, j], g[2, i] - g[2, j]) for j in 1:5000 if j != i) for i in 1:50]
        @test s.nn_within_clusters[1][1:50] ≈ nn
        # A square: exact values.
        square = ([0.0, 1, 1, 0], [0.0, 0, 1, 1])
        s = stats(labeled((square, 1, 1)))
        @test s.area[1] == 1 && s.perimeter[1] == 4 && s.compactness[1] ≈ π / 4
        @test s.equiv_radius[1] ≈ 1 / sqrt(π) && s.cluster_width[1] ≈ sqrt(2)
    end

    @testset "distance between clusters" begin
        square(cx, cy) = (cx .+ [0.0, 1, 1, 0], cy .+ [0.0, 0, 1, 1])
        gap(cx, cy) = stats(labeled((square(0, 0), 1, 1), (square(cx, cy), 1, 2))).min_e2e_dist
        @test gap(1.1, 0.5) ≈ 0.1                    # between sides, not corners
        @test gap(1.3, 1.4) ≈ 0.5                    # between corners
        @test gap(0.5, 0.5) == 0                     # overlapping
        bars = labeled((([0.0, 3, 3, 0], [1.0, 1, 2, 2]), 1, 1), (([1.0, 2, 2, 1], [0.0, 0, 3, 3]), 1, 2))
        @test stats(bars).min_e2e_dist == 0          # crossing, no corner inside the other
        line = labeled((square(0, 0), 1, 1), (([2.0, 3], [0.5, 0.5]), 1, 2), (([0.5], [4.0]), 1, 3))
        s = stats(line)
        @test s.min_e2e_dists ≈ [1.0, 1.0, 3.0] && isnan(s.sigma_actual[3])
        # Many clusters: the nearest hull by checking every pair.
        rng = Xoshiro(6)
        cs = [(10rand(rng) .+ 0.3rand(rng) .* randn(rng, 12), 10rand(rng) .+ 0.1 .* randn(rng, 12)) for _ in 1:40]
        s = stats(labeled(((c, 1, i) for (i, c) in enumerate(cs))...))
        hulls = [collect(zip(c...))[k] for (c, k) in zip(cs, s.indicesConvex)]
        @test s.min_e2e_dists ≈ [minimum(SC._hull_distance(hulls[i], hulls[j]) for j in 1:40 if j != i) for i in 1:40]
    end

    @testset "what plot_clusters shows" begin
        # One cluster seen in two datasets, one more in the first, and noise.
        smld = labeled((([1.0, 1.2], [1.0, 1.0]), 1, 1), (([1.0, 1.2], [1.4, 1.4]), 2, 1),
                       (([3.0], [2.0]), 1, 2), (([4.0, 5.0], [4.0, 5.0]), 1, 0))
        pooled = boundary_clusters(smld, BoundaryClustersConfig(per_dataset = false))[2]
        centers(; kw...) = SC._cluster_centers(smld, ClusterPlotConfig(; kw...))
        flat(v) = collect(Iterators.flatten(v))
        @test flat(centers(boundaries = pooled)) ≈ [1.1, 1.2, 3.0, 2.0]
        @test centers(per_dataset = false) == centers(boundaries = pooled)
        @test flat(centers()) ≈ [1.1, 1.0, 3.0, 2.0, 1.1, 1.4]
        without_noise = BasicSMLD(filter(e -> e.id != 0, smld.emitters), smld.camera, 1, 2)
        @test SC._cluster_plot_title(smld, without_noise) == "Clusters: 5 / 7 localizations clustered"
        by_id = ClusterPlotConfig(color_by = :id)
        @test SC._plotted(smld, without_noise, ClusterPlotConfig()) === smld
        @test SC._plotted(smld, without_noise, by_id) === without_noise
        # Nothing clustered and the noise removed: every localization, none with a label.
        nothing_left = BasicSMLD(filter(e -> e.id < 0, smld.emitters), smld.camera, 1, 2)
        shown = SC._plotted(smld, nothing_left, by_id).emitters
        @test [(e.x, e.y, e.id) for e in shown] == [(e.x, e.y, 0) for e in smld.emitters]
        @test any(e -> e.id != 0, smld.emitters)             # the input keeps its ids
        @test collect(SC._image_range([1.0, 3.0], 221, 0.01)) ≈ [0.9, 3.11]
        @test collect(SC._image_range([1.0, 1.0], 2, 0.01)) ≈ [0.9945, 1.0145]
    end

    @testset "from simulation to statistics" begin
        Random.seed!(42)
        cam = IdealCamera(1:40, 1:40, 0.1)
        smld, _ = simulate(StaticSMLMConfig(density = 0.5, σ_psf = 0.13, nframes = 300, ndatasets = 1);
                           pattern = Nmer2D(n = 6, d = 0.1), camera = cam,
                           molecule = GenericFluor(photons = 1e4, k_off = 50.0, k_on = 1.0))
        smld_out, info = cluster(smld, DBSCANConfig(eps_nm = 100.0, min_points = 5))
        s = stats(smld_out)
        @test s.n_clusters == info.n_clusters >= 3
        @test s.n_pts_per_cluster == info.cluster_sizes
        @test all(0 .< s.area .<= s.areaConvex) && all(s.perimeter .> 0)
        @test length.(s.nn_within_clusters) == s.n_pts_per_cluster
        @test isfinite(s.min_c2c_dist) && isfinite(s.min_e2e_dist)
    end

end
