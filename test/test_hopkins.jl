using SMLMClustering
using SMLMData
using Test
using Random
include(joinpath(@__DIR__, "long", "utils", "helpers.jl"))

@testset "Hopkins backend" begin

    @testset "config construction" begin
        cfg = HopkinsConfig()
        @test cfg isa AbstractStatisticsConfig
        @test cfg.n_samples == 20
        @test cfg.random_repeats == 1
        @test cfg.seed === nothing
        @test cfg.use_3d === false
        @test cfg.per_dataset === true
        @test cfg.region === nothing

        cfg2 = HopkinsConfig(n_samples = 50, random_repeats = 5, seed = 42,
                             use_3d = true, per_dataset = false)
        @test cfg2.n_samples == 50
        @test cfg2.random_repeats == 5
        @test cfg2.seed == 42
        @test cfg2.use_3d === true
        @test cfg2.per_dataset === false
    end

    @testset "input SMLD is not modified (passthrough preserves emitter state)" begin
        rng = Xoshiro(20260427)
        pts = Tuple{Float64,Float64,Int}[]
        for _ in 1:200
            push!(pts, (2.5 + 0.01 * randn(rng), 2.5 + 0.01 * randn(rng), 1))
        end
        smld = _make_2d_smld(pts; n_datasets = 1)
        # Pre-flight: all ids are 0 (default emitter state).
        @test all(e -> e.id == 0, smld.emitters)

        cfg = HopkinsConfig(n_samples = 30, random_repeats = 2, seed = 4,
                            per_dataset = false)
        smld_out, _ = cluster_statistics(smld, cfg)
        @test smld_out === smld
        @test all(e -> e.id == 0, smld.emitters)
    end

    @testset "argument validation" begin
        smld = _make_2d_smld([(1.0, 1.0, 1), (2.0, 2.0, 1), (3.0, 3.0, 1)])
        @test_throws ArgumentError cluster_statistics(smld, HopkinsConfig(n_samples = 0))
        @test_throws ArgumentError cluster_statistics(smld, HopkinsConfig(random_repeats = 0))
        tri = [(0.0, 0.0), (4.0, 0.0), (2.0, 4.0)]
        # region (a 2D polygon) is incompatible with 3D
        @test_throws ArgumentError cluster_statistics(smld, HopkinsConfig(use_3d = true, region = tri))
        # :metadata requested but no polygon present
        @test_throws ArgumentError cluster_statistics(smld, HopkinsConfig(region = :metadata, per_dataset = false))
        # malformed polygon (< 3 vertices)
        @test_throws ArgumentError cluster_statistics(smld, HopkinsConfig(region = [(0.0, 0.0), (1.0, 1.0)], per_dataset = false))
    end

    @testset "localizations outside the region change nothing" begin
        # An evenly filled disc of radius 3 µm, and others around it.
        rng = Xoshiro(31)
        disc(n, R0, R1; ds = 1) = map(1:n) do _
            r = sqrt(R0^2 + (R1^2 - R0^2) * rand(rng)); t = 2π * rand(rng)
            (5 + r * cos(t), 5 + r * sin(t), ds)
        end
        inside, outside = disc(3000, 0, 3), disc(150, 3.1, 5)
        ring(R) = [(5 + R * cos(t), 5 + R * sin(t)) for t in range(0, 2π, length = 361)[1:360]]
        H(pts; kw...) = cluster_statistics(_make_2d_smld(pts),
            HopkinsConfig(; n_samples = 100, random_repeats = 20, seed = 1, kw...))[2].statistic
        mixed = shuffle(rng, [inside; outside])
        keep(region) = [p for p in mixed if in_region(p[1], p[2], region)]
        cell = [CellPolygon(ring(3.0))]
        for region in (ring(3.0), cell)
            @test 0.45 < H(mixed; region) < 0.55                 # 0.31 up to 0.4.4
            @test H(mixed; region) == H(keep(cell); region)
        end
        # Localizations on the outline belong to the cell, as in classify_emitters.
        corners = [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)]
        for region in (corners, [CellPolygon(corners)])
            on = [(x, y, 1) for (x, y) in corners]
            @test isfinite(H([on; (9.0, 9.0, 1)]; region, n_samples = 4))
            @test isnan(H([on; (9.0, 9.0, 1)]; region, n_samples = 5))
        end
        # A hole of the mask is outside it, and so are the localizations in it.
        holed = [CellPolygon(ring(3.0), [ring(1.0)])]
        @test length(keep(holed)) < length(keep(cell)) - 200
        @test H(mixed; region = holed) == H(keep(holed); region = holed)
        # The outline that classify_emitters writes, and one outline per dataset.
        smld = _make_2d_smld(mixed)
        smld.metadata["edge_cells"] = cell
        @test cluster_statistics(smld, HopkinsConfig(n_samples = 100, random_repeats = 20, seed = 1,
                                                     region = :metadata))[2].statistic == H(mixed; region = cell)
        two = [mixed; [(x, y, 2) for (x, y, _) in mixed]]
        _, info = cluster_statistics(_make_2d_smld(two), HopkinsConfig(n_samples = 100, random_repeats = 20,
                                                                       seed = 1, region = Dict(1 => ring(3.0), 2 => ring(0.1))))
        @test info.extras[:hopkins_per_dataset][1] == H(mixed; region = ring(3.0))
        # Fewer localizations inside than are sampled: no value.
        @test isnan(info.extras[:hopkins_per_dataset][2])
        @test isnan(H(outside; region = ring(3.0)))
    end

    @testset "several datasets, one mask" begin
        # n localizations spread evenly over a disc of radius 3 µm about (cx, 6).
        rng = Xoshiro(32)
        disc(n, cx, ds) = map(1:n) do _
            r = 3 * sqrt(rand(rng)); t = 2π * rand(rng)
            (cx + r * cos(t), 6 + r * sin(t), ds)
        end
        H(smld; kw...) = cluster_statistics(smld,
            HopkinsConfig(; n_samples = 100, random_repeats = 20, seed = 1, kw...))[2].extras[:hopkins_per_dataset]
        even(v) = all(h -> 0.45 < h < 0.55, v)
        # Two fields with the cells side by side, and a few localizations of each field at the place of the other's cell.
        pts = [disc(8000, 5.0, 1); disc(8000, 14.0, 2); disc(400, 14.0, 1); disc(400, 5.0, 2)]
        smld, info = classify_emitters(_make_2d_smld(pts; n_datasets = 2), OuterPolygonConfig())
        @test length(info.cells) == 2
        @test even(H(smld; region = :metadata))                  # both 1.0 up to 0.4.4 without the few
        @test even(H(smld; region = info.cells))
        # Also after the other field is taken out.
        @test even(H(@filter(smld, dataset == 1); region = :metadata)[1])
        # A dimmer cell of the same field counts, down to a tenth of the density.
        two = info.cells
        @test only(H(_make_2d_smld([disc(8000, 5.0, 1); disc(1600, 14.0, 1)]); region = two)) > 0.58
        @test even(H(_make_2d_smld([disc(8000, 5.0, 1); disc(400, 14.0, 1)]); region = two))

        # Fields whose cells overlap need one mask each: their joint mask is one cell.
        smld, info = classify_emitters(_make_2d_smld([disc(8000, 5.0, 1); disc(8000, 8.0, 2)]; n_datasets = 2),
                                       OuterPolygonConfig())
        @test length(info.cells) == 1
        masks = Dict(d => classify_emitters(@filter(smld, dataset == d), OuterPolygonConfig())[2].cells for d in 1:2)
        @test even(H(smld; region = masks))
        @test H(smld; region = masks) == H(smld; region = Dict(d => masks[d][1].outer for d in 1:2))
        @test_throws ArgumentError H(smld; region = Dict(1 => masks[1]))
        @test_throws ArgumentError H(smld; region = Dict(1 => masks[1], 2 => CellPolygon[]))
    end

    @testset "values by dataset number" begin
        # Dataset 1 even, 3 clustered, 2 and 4 without localizations.
        rng = Xoshiro(33)
        smld = _make_2d_smld([[(5 * rand(rng), 5 * rand(rng), 1) for _ in 1:400];
                              _blob(rng, 2.0, 2.0, 0.05, 200; dataset = 3); _blob(rng, 3.0, 3.0, 0.05, 200; dataset = 3)];
                             n_datasets = 4)
        cfg(; kw...) = HopkinsConfig(; n_samples = 100, random_repeats = 10, seed = 1, kw...)
        _, info = cluster_statistics(smld, cfg())
        h = info.extras[:hopkins_per_dataset]
        @test length(h) == 4                                             # 2 up to 0.4.4
        @test 0.4 < h[1] < 0.6 && h[3] > 0.95 && isnan(h[2]) && isnan(h[4])
        @test info.statistic == (h[1] + h[3]) / 2
        # A dataset without localizations needs no region.
        field = [(0.0, 0.0), (5.0, 0.0), (5.0, 5.0), (0.0, 5.0)]
        _, info = cluster_statistics(smld, cfg(region = Dict(1 => field, 3 => field)))
        @test isnan.(info.extras[:hopkins_per_dataset]) == [false, true, false, true]
        none = cluster_statistics(_make_2d_smld(Tuple{Float64,Float64,Int}[]; n_datasets = 2), cfg())[2]
        @test isnan(none.statistic) && length(none.extras[:hopkins_per_dataset]) == 2
    end

end
