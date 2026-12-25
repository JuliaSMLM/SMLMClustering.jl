using SMLMClustering
using SMLMData
using Test
using Random

# Dummy concrete subtype used to exercise the abstract `cluster` fallback.
struct _DummyClusterCfg <: AbstractClusterConfig end

@testset "types" begin

    @testset "types — abstract interface" begin
        @test AbstractClusterConfig <: SMLMData.AbstractSMLMConfig
        @test ClusterInfo <: SMLMData.AbstractSMLMInfo
    end

    @testset "ClusterInfo construction" begin
        info = ClusterInfo(100, 85, 15, 4, [20, 25, 18, 22], :dbscan, 0.123)
        @test info.n_locs_in == 100
        @test info.n_clustered == 85
        @test info.n_noise == 15
        @test info.n_clusters == 4
        @test info.cluster_sizes == [20, 25, 18, 22]
        @test sum(info.cluster_sizes) == info.n_clustered
        @test info.algorithm === :dbscan
        @test info.elapsed_s ≈ 0.123
    end

    @testset "cluster() abstract fallback errors" begin
        # The abstract fallback should refuse for any config subtype without a
        # concrete `cluster` method — exercised via a dummy subtype here.
        cam = IdealCamera(1:8, 1:8, 0.1)
        smld = BasicSMLD(SMLMData.Emitter2DFit{Float64}[], cam, 1, 1, Dict{String,Any}())
        @test_throws ErrorException cluster(smld, _DummyClusterCfg())
    end

    @testset "non-finite coordinates raise ArgumentError" begin
        # Every backend that reads coordinates rejects a NaN or Inf one (an Inf one
        # crashed the kNN-graph MRF on Julia 1.10, through invalid neighbor indices),
        # and one more than 1e150 from the middle of its range (squared distances
        # overflow, and NearestNeighbors leaves neighbor slots unfilled).
        rng = Random.Xoshiro(1)
        base = vcat([(5 + 0.05randn(rng), 5 + 0.05randn(rng)) for _ in 1:60],
                    [(10rand(rng), 10rand(rng)) for _ in 1:60])
        n = length(base)
        seed = falses(n); seed[1] = true
        support = falses(n); support[1:5] .= true
        for bad in (Inf, -Inf, NaN, 1e200), axis in 1:2
            pts = copy(base)
            pts[7] = axis == 1 ? (bad, pts[7][2]) : (pts[7][1], bad)
            ems = [SMLMData.Emitter2DFit{Float64}(x, y, 1000.0, 10.0, 0.01, 0.01, 50.0, 2.0;
                                                  frame = 1, dataset = 1) for (x, y) in pts]
            smld = BasicSMLD(ems, IdealCamera(1:128, 1:128, 0.1), 1, 1, Dict{String,Any}())
            @test_throws ArgumentError cluster(smld, DBSCANConfig(eps_nm = 100.0, min_points = 5))
            @test_throws ArgumentError cluster(smld, PrecisionDBSCANConfig(nsigma = 5.0))
            @test_throws ArgumentError cluster(smld, HDBSCANConfig())
            @test_throws ArgumentError cluster(smld, HierarchicalConfig(cut_threshold = 200.0))
            @test_throws ArgumentError cluster(smld, VoronoiConfig())
            for d in (:knn, :voronoi), g in (:knn, :delaunay)
                @test_throws ArgumentError cluster(smld,
                    MRFDensityClusterConfig(density_estimator = d, graph_kind = g))
            end
            @test_throws ArgumentError calibrate_regime_thresholds(smld; density_estimator = :knn)
            @test_throws ArgumentError calibrate_regime_thresholds(smld; density_estimator = :voronoi)
            @test_throws ArgumentError cluster(smld, PointHysteresisConfig(); seed = seed, support = support)
            @test_throws ArgumentError cluster_statistics(smld, HopkinsConfig())
            @test_throws ArgumentError cluster_statistics(smld, VoronoiDensityConfig())
            @test_throws ArgumentError cluster_statistics(smld,
                LocalContrastFeature(density_k = 5, background_k = 20))   # defaults skip 120 points
        end
        # The functions that take coordinates directly check them too.
        x = [0.02i for i in 0:15 for j in 0:15]; y = [0.02j for i in 0:15 for j in 0:15]
        for cfg in (OuterPolygonConfig(), KdeValleyConfig()), bad in (Inf, NaN, 1e200)
            xb = copy(x); xb[1] = bad
            @test_throws ArgumentError classify_emitters(xb, y, cfg; fov_um = (-1.0, 1.32, -1.0, 1.32))
        end
        info = classify_emitters(x, y, OuterPolygonConfig(); fov_um = (-1.0, 1.32, -1.0, 1.32))
        xb = copy(x); xb[1] = Inf
        @test_throws ArgumentError compute_concavity_metric(info, xb, y)
        @test_throws ArgumentError SMLMClustering.build_precision_neighbor_graph([0.0 0.1 Inf; 0.0 0.1 0.2], 1.0)
        @test_throws ArgumentError SMLMClustering.build_precision_neighbor_graph([0.0 1e200; 0.0 0.0], 1.0)
        # Hopkins sampled an infinite query point from finite coordinates near floatmax.
        M = floatmax(Float64)
        ems = [SMLMData.Emitter2DFit{Float64}(x, y, 1000.0, 10.0, 0.01, 0.01, 50.0, 2.0;
                                              frame = 1, dataset = 1) for (x, y) in ((-M, 0.0), (M, 1.0))]
        smld = BasicSMLD(ems, IdealCamera(1:128, 1:128, 0.1), 1, 1, Dict{String,Any}())
        @test_throws ArgumentError cluster_statistics(smld, HopkinsConfig(n_samples = 1, seed = 1))
        # The bound is exact: a half-range of exactly 1e150 passes, a hair more does not.
        L = 1e150
        @test SMLMClustering._check_coords([0.0 2L; 0.0 0.0]) == [0.0 2L; 0.0 0.0]
        @test_throws ArgumentError SMLMClustering._check_coords([-eps(L) / 2 2L; 0.0 0.0])
        # z is checked with use_3d = true.
        e3(x, y, z) = SMLMData.Emitter3DFit{Float64}(x, y, z, 1000.0, 10.0, 0.01, 0.01, 0.02,
                                                     50.0, 2.0; frame = 1, dataset = 1)
        p3 = [(x, y, 0.01i) for (i, (x, y)) in enumerate(base)]
        p3[7] = (p3[7][1], p3[7][2], Inf)
        smld3 = BasicSMLD([e3(t...) for t in p3], IdealCamera(1:128, 1:128, 0.1), 1, 1, Dict{String,Any}())
        @test_throws ArgumentError cluster(smld3, DBSCANConfig(eps_nm = 100.0, min_points = 5, use_3d = true))
        @test_throws ArgumentError cluster(smld3, PrecisionDBSCANConfig(nsigma = 5.0, use_3d = true))
        @test_throws ArgumentError cluster(smld3, HDBSCANConfig(use_3d = true))
        @test_throws ArgumentError cluster(smld3, HierarchicalConfig(cut_threshold = 200.0, use_3d = true))
        @test_throws ArgumentError cluster(smld3, PointHysteresisConfig(use_3d = true); seed = seed, support = support)
        @test_throws ArgumentError cluster_statistics(smld3, HopkinsConfig(use_3d = true))
        @test_throws ArgumentError cluster_statistics(smld3,
            LocalContrastFeature(density_k = 5, background_k = 20, use_3d = true))
        # A group too small for the Voronoi backends is skipped without being read: a
        # two-point dataset holding an Inf coordinate beside a valid dataset.
        e2(x, y, ds) = SMLMData.Emitter2DFit{Float64}(x, y, 1000.0, 10.0, 0.01, 0.01, 50.0, 2.0;
                                                      frame = 1, dataset = ds)
        ems = vcat([e2(x, y, 1) for (x, y) in base], [e2(Inf, 0.0, 2), e2(1.0, 1.0, 2)])
        smld2 = BasicSMLD(ems, IdealCamera(1:128, 1:128, 0.1), 1, 2, Dict{String,Any}())
        out, _ = cluster(smld2, VoronoiConfig())
        @test all(e -> e.id == 0, out.emitters[end-1:end])
        # Two failed fits at (NaN, NaN) are reported as non-finite, not as duplicates.
        pn = copy(base); pn[3] = (NaN, NaN); pn[9] = (NaN, NaN)
        smldn = BasicSMLD([e2(x, y, 1) for (x, y) in pn], IdealCamera(1:128, 1:128, 0.1), 1, 1,
                          Dict{String,Any}())
        for f in (() -> cluster(smldn, VoronoiConfig()),
                  () -> cluster_statistics(smldn, VoronoiDensityConfig()))
            err = try f(); nothing catch e; e end
            @test err isa ArgumentError && occursin("finite", err.msg) && !occursin("duplicate", err.msg)
        end
        # A Hopkins region given as cells is checked like a polygon.
        badcell = CellPolygon([(0.0, 0.0), (10.0, 0.0), (Inf, 10.0)])
        smldh = BasicSMLD([e2(x, y, 1) for (x, y) in base], IdealCamera(1:128, 1:128, 0.1), 1, 1,
                          Dict{String,Any}())
        @test_throws ArgumentError cluster_statistics(smldh, HopkinsConfig(region = [badcell]))
        # Cell regions get the polygon checks: at least 3 vertices, holes too.
        sq = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
        @test_throws ArgumentError cluster_statistics(smldh,
            HopkinsConfig(region = [CellPolygon([(0.0, 0.0), (1.0, 1.0)])]))
        @test_throws ArgumentError cluster_statistics(smldh,
            HopkinsConfig(region = [CellPolygon(sq, [[(1.0, 1.0), (2.0, 2.0)]])]))
        # A region and the data together must meet the coordinate rule: reference points
        # are drawn from the region, distances measured to the data.
        two(a, b) = BasicSMLD([e2(a..., 1), e2(b..., 1)], IdealCamera(1:128, 1:128, 0.1), 1, 1,
                              Dict{String,Any}())
        far = [(0.0, 0.0), (1e153, 0.0), (1e153, 1.0), (0.0, 1.0)]
        @test_throws ArgumentError cluster_statistics(two((0.0, 0.0), (1.0, 1.0)),
            HopkinsConfig(n_samples = 1, seed = 1, region = far))
        unit = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        @test_throws ArgumentError cluster_statistics(two((1e153, 0.0), (1e153, 1.0)),
            HopkinsConfig(n_samples = 1, seed = 1, region = unit))
        # 3D Hopkins anywhere in the rule: the same H at a scale where cubed distances
        # used to overflow (an exact power-of-two scale, so the points are the same).
        h3(sc) = cluster_statistics(BasicSMLD([e3(sc * x, sc * y, sc * z) for (x, y, z) in p3],
                                              IdealCamera(1:128, 1:128, 0.1), 1, 1, Dict{String,Any}()),
                                    HopkinsConfig(use_3d = true, seed = 3))[2].statistic
        p3[7] = (p3[7][1], p3[7][2], 0.0)
        @test isfinite(h3(1.0)) && h3(2.0^365) == h3(1.0)
        # A point inside the rule but far outside the field of view is classed, not an
        # error (its raster bin number used to overflow Int).
        rngd = Random.Xoshiro(2)
        disk = [(r = 3sqrt(rand(rngd)); t = 2pi * rand(rngd); (5 + r * cos(t), 5 + r * sin(t)))
                for _ in 1:2500]
        xd = first.(disk); yd = last.(disk); xd[1] = 1e20
        @test classify_emitters(xd, yd, KdeValleyConfig(); fov_um = (0.0, 10.0, 0.0, 10.0)).class[1] == :outside
        # Hopkins scales by the largest measured distance, so tight data in a region 1e150 wide,
        # or a whole field at either end of the coordinate rule, keep their value.
        sqr(a, b) = [(a, a), (b, a), (b, b), (a, b)]
        t = 2.0^-20
        hr(s, n, reg) = cluster_statistics(s, HopkinsConfig(n_samples = n, seed = 1, region = reg))[2].statistic
        @test hr(two((5e149, t), (5e149, 2t)), 1, sqr(0.0, 1e150)) == 1.0
        rngw = Random.Xoshiro(5)
        dw = [(rand(rngw), rand(rngw)) for _ in 1:30]
        in_box(wd) = hr(BasicSMLD([e2(wd * x, wd * y, 1) for (x, y) in dw], IdealCamera(1:128, 1:128, 0.1), 1, 1,
                                  Dict{String,Any}()), 5, sqr(0.0, wd))
        @test 0 < in_box(1.0) < 1
        @test in_box(2.0^-490) == in_box(2.0^490) == in_box(1.0)
        # No data inside the region: no value.
        @test isnan(hr(two((1e150, 0.0), (1e150, t)), 1, sqr(0.0, t)))
        Lw = 2.0^365
        wide = [e3(x, y, z) for x in (0.0, Lw, Lw * rand(Random.Xoshiro(1))) for (y, z) in ((0.0, 0.0), (1.0, 1.0))]
        hw = cluster_statistics(BasicSMLD(wide, IdealCamera(1:128, 1:128, 0.1), 1, 1, Dict{String,Any}()),
                                HopkinsConfig(use_3d = true, n_samples = 1, seed = 1))[2].statistic
        @test 0 < hw < 1
        @test all(k -> h3(2.0^k) == h3(1.0), (-500, -300, 300, 495))
        # The KDE raster refuses a non-finite or huge field of view with a clear error.
        @test_throws ArgumentError classify_emitters(x, y, KdeValleyConfig(); fov_um = (0.0, Inf, 0.0, 1.0))
        @test_throws ArgumentError classify_emitters(x, y, KdeValleyConfig(footprint_bin_um = Inf);
                                                     fov_um = (-1.0, 1.32, -1.0, 1.32))
        @test_throws ArgumentError classify_emitters(x, y, KdeValleyConfig(footprint_bin_um = nextfloat(0.0));
                                                     fov_um = (-1.0, 1.32, -1.0, 1.32))   # count overflows
        xf = copy(x); xf[1] = 1e19        # the raster spans the data within the field of view
        @test_throws ArgumentError classify_emitters(xf, y, KdeValleyConfig(); fov_um = (0.0, 1e20, 0.0, 1.0))
        # The private HDBSCAN core still takes a matrix view.
        Xv = [0.0 0.1 1.0 1.1; 0.0 0.1 1.0 1.1]
        @test length(SMLMClustering._hdbscan_core(view(Xv, :, :); min_points = 2, min_cluster_size = 2,
            knn_graph_k = 3, cluster_selection_method = :eom)) == 4
    end

end
