using Test
using SMLMClustering

@testset "Region (MultiCellMask)" begin
    sq(x0, y0, s) = [(Float64(x0), Float64(y0)), (Float64(x0 + s), Float64(y0)),
                     (Float64(x0 + s), Float64(y0 + s)), (Float64(x0), Float64(y0 + s))]

    @testset "simple cell" begin
        m = build_mask([sq(0, 0, 10)])
        @test length(m) == 1
        @test m[1] isa CellPolygon
        @test isempty(m[1].holes)
        @test in_region(5.0, 5.0, m)
        @test !in_region(20.0, 20.0, m)
        @test isapprox(region_area(m), 100.0; atol = 1e-6)
    end

    @testset "hole keep vs discard" begin
        outer = sq(0, 0, 10); hole = sq(3, 3, 4)
        mk = build_mask([outer, hole]; keep_internal = true)
        @test length(mk) == 1
        @test length(mk[1].holes) == 1
        @test !in_region(5.0, 5.0, mk)              # (5,5) is in the hole
        @test in_region(1.0, 1.0, mk)               # inside cell, not in hole
        @test isapprox(region_area(mk), 100.0 - 16.0; atol = 1e-6)
        md = build_mask([outer, hole]; keep_internal = false)
        @test isempty(md[1].holes)
        @test in_region(5.0, 5.0, md)               # hole discarded → solid
        @test isapprox(region_area(md), 100.0; atol = 1e-6)
    end

    @testset "min_hole_frac scale separation" begin
        outer = sq(0, 0, 10)                        # area 100
        bighole = sq(1, 1, 4)                       # area 16 → frac 0.16 (real void)
        smallhole = sq(7, 7, 1)                     # area 1  → frac 0.01 (texture)
        loops = [outer, bighole, smallhole]
        @test length(build_mask(loops; keep_internal = true, min_hole_frac = 0.0)[1].holes) == 2
        m = build_mask(loops; keep_internal = true, min_hole_frac = 0.05)
        @test length(m[1].holes) == 1               # small dropped, big kept
        @test in_region(7.5, 7.5, m)                # small hole filled → interior
        @test !in_region(2.5, 2.5, m)               # big hole still a void
        @test isapprox(region_area(m), 100.0 - 16.0; atol = 1e-6)
        @test length(build_mask(loops; keep_internal = true, min_hole_frac = 0.2)[1].holes) == 0
        @test isempty(build_mask(loops; keep_internal = false, min_hole_frac = 0.05)[1].holes)
        @test_throws ArgumentError build_mask(loops; min_hole_frac = 1.0)
        @test_throws ArgumentError build_mask(loops; min_hole_frac = -0.1)
    end

    @testset "multiple cells + debris cutoff" begin
        big = sq(0, 0, 10); other = sq(20, 0, 10); tiny = sq(40, 40, 1)
        @test length(build_mask([big, other])) == 2                  # equal area → both kept
        @test length(build_mask([big, tiny])) == 1                   # tiny < 1/3 → dropped
        @test length(build_mask([big, tiny]; min_cell_frac = 0)) == 2  # 0 keeps everything
    end

    @testset "self-touching loop split" begin
        # figure-8: the shared vertex (5,5) splits the loop into two simple rings
        fig8 = [(0.0, 0.0), (10.0, 0.0), (5.0, 5.0), (10.0, 10.0), (0.0, 10.0), (5.0, 5.0)]
        m = build_mask([fig8]; min_cell_frac = 0)
        @test length(m) >= 1
        @test all(c -> length(c.outer) >= 3, m)
    end

    @testset "empty input" begin
        @test isempty(build_mask(Vector{NTuple{2,Float64}}[]))
        @test !in_region(0.0, 0.0, CellPolygon[])
        @test region_area(CellPolygon[]) == 0.0
    end

    @testset "a void that touches the outline" begin
        # A triangle (area 7.5) with two vertices on the outline, at each corner in turn.
        square = [(0.0, 0.0), (7.0, 0.0), (10.0, 0.0), (10.0, 5.0), (10.0, 10.0), (0.0, 10.0)]
        void = [(7.0, 0.0), (10.0, 5.0), (5.0, 5.0)]
        area = SMLMClustering._ring_area(void)
        turn(ring, k) = k == 0 ? ring : turn([(10.0 - y, x) for (x, y) in ring], k - 1)
        for k in 0:3, frac in (0, 1 / 3)
            m = build_mask([turn(square, k), turn(void, k)]; keep_internal = true, min_cell_frac = frac)
            @test length(m) == 1 && length(m[1].holes) == 1
            @test region_area(m) ≈ 100 - area
            @test !in_region(turn([(7.5, 3.5)], k)[1]..., m)
        end
        # a ring one floating-point step high still has a point inside
        thin = build_mask([[(0.0, prevfloat(1.0)), (1.0, prevfloat(1.0)), (0.0, 1.0)]])
        @test length(thin) == 1 && region_area(thin) > 0
    end

    @testset "an island inside a filled void is not a second cell" begin
        rings = [sq(0, 0, 10), sq(1, 1, 8), sq(2, 2, 6), sq(3, 3, 4), sq(4, 4, 2)]
        solid = build_mask(rings; min_cell_frac = 0)
        @test length(solid) == 1 && region_area(solid) == 100
        kept = build_mask(rings; keep_internal = true, min_cell_frac = 0)
        @test length(kept) == 3 && region_area(kept) == 100 - 64 + 36 - 16 + 4
        # the inner void (16 of 36) is kept, the outer one (64 of 100) too; at 0.5 the inner is filled
        part = build_mask(rings; keep_internal = true, min_cell_frac = 0, min_hole_frac = 0.5)
        @test length(part) == 2 && region_area(part) == 100 - 64 + 36
    end

end
