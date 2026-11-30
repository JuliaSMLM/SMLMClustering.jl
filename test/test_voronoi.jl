using SMLMClustering
using SMLMData
using Test
using Random
include(joinpath(@__DIR__, "long", "utils", "helpers.jl"))

@testset "Voronoi backend" begin

    @testset "config construction" begin
        cfg = VoronoiConfig()
        @test cfg isa AbstractClusterConfig
        @test cfg.density_factor == 2.0
        @test cfg.min_points == 5
        @test cfg.use_3d === false
        @test cfg.per_dataset === true
        @test cfg.remove_unclustered === false

        cfg2 = VoronoiConfig(density_factor = 3.5, min_points = 3,
                              per_dataset = false, remove_unclustered = true)
        @test cfg2.density_factor == 3.5
        @test cfg2.min_points == 3
        @test cfg2.per_dataset === false
        @test cfg2.remove_unclustered === true
    end

    @testset "argument validation" begin
        smld = _make_2d_smld([(0.0, 0.0, 1), (1.0, 0.0, 1), (0.0, 1.0, 1)])
        @test_throws ArgumentError cluster(smld, VoronoiConfig(density_factor = 0.0))
        @test_throws ArgumentError cluster(smld, VoronoiConfig(density_factor = -1.0))
        @test_throws ArgumentError cluster(smld, VoronoiConfig(min_points = 0))
        @test_throws ArgumentError cluster(smld, VoronoiConfig(use_3d = true))
    end

    @testset "duplicate coordinates raise ArgumentError" begin
        # Exact-coincident (x,y) generators cause DelaunayTriangulation.get_area
        # to raise KeyError; we want a clean ArgumentError before triangulation.
        pts = [(0.0, 0.0, 1), (1.0, 0.0, 1), (0.0, 1.0, 1), (1.0, 1.0, 1),
               (0.0, 0.0, 1)]  # duplicate of first point
        smld = _make_2d_smld(pts; n_datasets = 1)
        cfg = VoronoiConfig(density_factor = 2.0, min_points = 1, per_dataset = false)
        @test_throws ArgumentError cluster(smld, cfg)

        # Duplicate in a multi-dataset split: per_dataset=true means each dataset
        # is processed independently, so the error fires per-group.
        pts2 = [(0.0, 0.0, 1), (1.0, 0.0, 1), (0.0, 1.0, 1), (0.0, 0.0, 1)]
        smld2 = _make_2d_smld(pts2; n_datasets = 1)
        cfg2 = VoronoiConfig(density_factor = 2.0, min_points = 1, per_dataset = true)
        @test_throws ArgumentError cluster(smld2, cfg2)
    end

    @testset "cell areas: square lattices, rectangle corners, offsets" begin
        areas(pts) = first(SMLMClustering._voronoi_areas(
            _make_2d_smld([(x, y, 1) for (x, y) in pts]; n_datasets = 1).emitters))
        # Square lattices: corner cells are quarters, edge cells halves, interior
        # cells unit squares. The 2×2 lattice (four corners of a square) is the case
        # DelaunayTriangulation 1.7 tessellates wrongly for every insertion order (one
        # cell missing, so cluster threw KeyError, and two halved); the rest guard it.
        for n in (2, 3, 5), _ in 1:3
            pts = [(Float64(i), Float64(j)) for i in 0:(n - 1) for j in 0:(n - 1)]
            w(k) = k in (0, n - 1) ? 0.5 : 1.0
            @test areas(pts) ≈ [w(i) * w(j) for i in 0:(n - 1) for j in 0:(n - 1)] rtol = 1e-12
        end
        @test areas([(0.0, 0.0), (2.0, 0.0), (0.0, 1.0), (2.0, 1.0)]) ≈ fill(0.5, 4) rtol = 1e-12
        # The same square through the exported functions.
        sq = _make_2d_smld([(0.0, 0.0, 1), (1.0, 0.0, 1), (0.0, 1.0, 1), (1.0, 1.0, 1)]; n_datasets = 1)
        _, info = cluster(sq, VoronoiConfig(density_factor = 2.0, min_points = 1))
        @test info.n_locs_in == 4
        _, info = cluster(sq, MRFDensityClusterConfig(regime_thresholds = [0.0]))
        @test info.n_locs_in == 4
        # A 50 nm cluster shifted by 1 cm and by 10 cm keeps its cell areas (computed
        # from absolute coordinates they were off by about 1% and 100%).
        rng = Xoshiro(11)
        base = [(0.05 * randn(rng), 0.05 * randn(rng)) for _ in 1:500]
        a0 = areas(base)
        for off in (1e4, 1e5)
            @test maximum(abs.(areas([(x + off, y + off) for (x, y) in base]) .- a0) ./ a0) < 1e-6
        end
        # Ring area, polygon area and circumradius of a unit right triangle at 1e8.
        t = [(1e8, 1e8), (1e8 + 1, 1e8), (1e8, 1e8 + 1)]
        @test SMLMClustering._ring_area(t) == 0.5
        @test SMLMClustering.EdgeClassify._polygon_area(t) == 0.5
        @test SMLMClustering.EdgeClassify._circumradius(t...) ≈ sqrt(0.5) rtol = 1e-12
        # Near zero nothing is shifted: a sliver with a vertex at 1e-17 keeps its area
        # and radius (a shift to its first vertex would merge two vertices).
        s = [(1.0, 1.0), (0.0, 0.0), (1e-17, 0.0)]
        @test SMLMClustering._ring_area(s) == 5e-18
        @test SMLMClustering.EdgeClassify._polygon_area(s) == 5e-18
        @test SMLMClustering.EdgeClassify._circumradius(s...) ≈ 1.0 rtol = 1e-12
        @test isfinite(SMLMClustering._exact_shift([1e308, nextfloat(1e308)]))
    end

end
