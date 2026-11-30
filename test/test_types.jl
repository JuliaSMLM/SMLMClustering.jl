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
        # crashed the kNN-graph MRF on Julia 1.10, through invalid neighbor indices).
        rng = Random.Xoshiro(1)
        base = vcat([(5 + 0.05randn(rng), 5 + 0.05randn(rng)) for _ in 1:60],
                    [(10rand(rng), 10rand(rng)) for _ in 1:60])
        n = length(base)
        seed = falses(n); seed[1] = true
        support = falses(n); support[1:5] .= true
        for bad in (Inf, -Inf, NaN), axis in 1:2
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
    end

end
