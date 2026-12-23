using SMLMClustering
using SMLMData
using Test
using Random
include(joinpath(@__DIR__, "long", "utils", "helpers.jl"))

@testset "Hierarchical backend" begin

    @testset "config construction" begin
        cfg = HierarchicalConfig(cut_threshold = 200.0)
        @test cfg isa AbstractClusterConfig
        @test cfg.cut_threshold == 200.0
        @test cfg.n_clusters === nothing
        @test cfg.linkage === :ward
        @test cfg.min_points == 5
        @test cfg.use_3d === false
        @test cfg.per_dataset === true
        @test cfg.remove_unclustered === false

        cfg2 = HierarchicalConfig(cut_threshold = 150.0, linkage = :single,
                                   min_points = 3, use_3d = true,
                                   per_dataset = false, remove_unclustered = true)
        @test cfg2.linkage === :single
        @test cfg2.min_points == 3
        @test cfg2.use_3d === true
        @test cfg2.per_dataset === false
        @test cfg2.remove_unclustered === true

        cfg3 = HierarchicalConfig(n_clusters = 3, linkage = :ward)
        @test cfg3.cut_threshold === nothing
        @test cfg3.n_clusters == 3
        @test cfg3.linkage === :ward
    end

    @testset "argument validation" begin
        smld = _make_2d_smld([(0.0, 0.0, 1)])
        # cut_threshold must be positive.
        @test_throws ArgumentError cluster(smld, HierarchicalConfig(cut_threshold = 0.0))
        # n_clusters must be ≥ 1.
        @test_throws ArgumentError cluster(smld, HierarchicalConfig(n_clusters = 0))
        # min_points must be ≥ 1.
        @test_throws ArgumentError cluster(smld, HierarchicalConfig(cut_threshold = 100.0, min_points = 0))
        # Linkage must be one of the four valid symbols.
        @test_throws ArgumentError cluster(smld,
            HierarchicalConfig(cut_threshold = 100.0, linkage = :bogus))
        # Exactly one of cut_threshold / n_clusters must be set — neither.
        @test_throws ArgumentError cluster(smld, HierarchicalConfig())
        # Exactly one of cut_threshold / n_clusters must be set — both.
        @test_throws ArgumentError cluster(smld,
            HierarchicalConfig(cut_threshold = 100.0, n_clusters = 2))
    end

    @testset "use_3d on 2D data errors" begin
        smld = _make_2d_smld([(0.0, 0.0, 1), (1.0, 1.0, 1)])
        cfg = HierarchicalConfig(cut_threshold = 100.0, use_3d = true)
        @test_throws ErrorException cluster(smld, cfg)
    end

    @testset "same clusters far from zero" begin
        # Coordinates that are multiples of 2^-20 µm shift exactly by 2^20 µm.
        rng = Xoshiro(3)
        pts = [(rand(rng, 0:2^21) / 2^20, rand(rng, 0:2^21) / 2^20) for _ in 1:400]
        labels = map((0.0, 2.0^20)) do s
            em = [Emitter2DFit{Float64}(x + s, y + s, 1000.0, 10.0, 0.01, 0.01, 50.0, 2.0;
                                        frame = 1, dataset = 1) for (x, y) in pts]
            smld = BasicSMLD(em, IdealCamera(1:64, 1:64, 0.1), 1, 1, Dict{String,Any}())
            out, _ = cluster(smld, HierarchicalConfig(cut_threshold = 40.0, linkage = :single, min_points = 2))
            [e.id for e in out.emitters]
        end
        @test maximum(labels[1]) > 10
        @test labels[1] == labels[2]
    end

    @testset "a close pair in a very wide field" begin
        # 7.8125 nm apart, 2 m from a third point: not within 5 nm of each other.
        em = [Emitter2DFit{Float64}(x, 0.0, 1000.0, 10.0, 0.01, 0.01, 50.0, 2.0; frame = 1, dataset = 1)
              for x in (2.0^22, 2.0^22 + 2.0^-7, 2.0^22 + 2.0^21)]
        smld = BasicSMLD(em, IdealCamera(1:64, 1:64, 0.1), 1, 1, Dict{String,Any}())
        n(cut) = cluster(smld, HierarchicalConfig(cut_threshold = cut, linkage = :single, min_points = 2))[2].n_clusters
        @test n(5.0) == 0
        @test n(8.0) == 1
    end

end
