using SMLMClustering
using SMLMData
using Test
using Random
include(joinpath(@__DIR__, "long", "utils", "helpers.jl"))

# Six clusters 1.2 um apart along a straight border of the field, 10 localizations per um²
# around them; each keeps its own label.
@testset "clusters along the edge of the field" begin
    rng = Xoshiro(12)
    pts = [(8rand(rng), 8rand(rng), 1) for _ in 1:640]
    for k in 1:6, _ in 1:60
        push!(pts, (abs(0.03randn(rng)), 0.4 + 1.2k + 0.03randn(rng), 1))
    end
    smld = _make_2d_smld(pts)
    for cfg in (VoronoiConfig(), MRFDensityClusterConfig())
        ids = [e.id for e in cluster(smld, cfg)[1].emitters]
        most(v) = argmax(l -> count(==(l), v), unique(v))
        labels = [most(filter(>(0), ids[(640 + 60k - 59):(640 + 60k)])) for k in 1:6]
        @test allunique(labels)
        for (k, l) in enumerate(labels)
            ys = [pts[i][2] for i in eachindex(ids) if ids[i] == l]
            @test maximum(abs.(ys .- (0.4 + 1.2k))) < 0.6
        end
    end
end

# The rule of SR-Tesseler written out from its steps, for a few points: the Delaunay triangles
# are the triples with no point inside their circle, found by trying all of them. Returns the
# clusters as sets of points; two of them can have a point in common.
function _sr_tesseler_by_hand(pts, factor)
    n = length(pts)
    cross(p, q) = p[1] * q[2] - p[2] * q[1]
    square(p) = p[1]^2 + p[2]^2
    function inside(a, b, c, d)            # is d inside the circle through a, b and c?
        u, v, w = a .- d, b .- d, c .- d
        lifted = square(u) * cross(v, w) - square(v) * cross(u, w) + square(w) * cross(u, v)
        return lifted * cross(b .- a, c .- a) > 0
    end
    triangles = [Set((a, b, c)) for a in 1:n for b in (a + 1):n for c in (b + 1):n
                 if !any(d -> !(d in (a, b, c)) && inside(pts[a], pts[b], pts[c], pts[d]), 1:n)]
    around = [union(Set(i), filter(t -> i in t, triangles)...) for i in 1:n]   # i and its neighbors
    areas = SMLMClustering._voronoi_cell_areas(pts)[1]             # tested against exact cells below
    dense = [length(a) / sum(areas[j] for j in a) > factor * n / sum(areas) for a in around]
    clusters = Vector{Set{Int}}[]                                  # each a list of triangles
    for t in filter(t -> all(v -> dense[v], t), triangles)
        joined = filter(c -> any(u -> length(intersect(u, t)) == 2, c), clusters)
        clusters = [filter(c -> !(c in joined), clusters); [reduce(vcat, joined; init = [t])]]
    end
    return [union(c...) for c in clusters]
end

@testset "rule of SR-Tesseler" begin
    rng = Xoshiro(5)
    scene(n, k) = [[(rand(rng), rand(rng), 1) for _ in 1:n];
                   [(0.3 + 0.05randn(rng), 0.3 + 0.05randn(rng), 1) for _ in 1:k];
                   [(0.7 + 0.05randn(rng), 0.6 + 0.05randn(rng), 1) for _ in 1:k]]
    ids(pts; kw...) = [e.id for e in cluster(_make_2d_smld(pts), VoronoiConfig(; kw...))[1].emitters]
    # With density_factor = 1 this has two clusters of three points, 3, 7, 8 and 2, 5, 7.
    touching = [(x, y, 1) for (x, y) in ((0.4, 0.5), (0.75, 0.0), (0.3, 0.6), (0.95, 0.55),
                                         (0.5, 0.2), (0.4, 0.45), (0.5, 0.0), (0.05, 1.0))]
    members(labels) = Set(Set(findall(==(l), labels)) for l in unique(labels) if l > 0)

    @testset "against its steps written out" begin
        @test Set(_sr_tesseler_by_hand([(p[1], p[2]) for p in touching], 1.0)) == Set([Set((3, 7, 8)), Set((2, 5, 7))])
        for (pts, factor) in ((touching, 1.0), (scene(50, 0), 1.0), (scene(50, 0), 1.2), (scene(30, 12), 1.0),
                              (scene(30, 12), 2.0), (scene(45, 0), 0.9), (scene(20, 20), 1.5))
            xy = [(p[1], p[2]) for p in pts]
            clusters = _sr_tesseler_by_hand(xy, factor)
            # A point of two clusters goes to the larger one, between equal ones by the coordinates.
            sort!(clusters; by = c -> (length(c), sort(xy[collect(c)])))
            expected = zeros(Int, length(pts))
            for (l, c) in pairs(clusters); expected[collect(c)] .= l; end
            @test members(ids(pts; rule = :sr_tesseler, density_factor = factor, min_points = 1)) == members(expected)
        end
        # Without the shared point the smaller cluster has two points, which min_points = 3 drops.
        _, info = cluster(_make_2d_smld(touching), VoronoiConfig(rule = :sr_tesseler, density_factor = 1.0, min_points = 3))
        @test info.cluster_sizes == [3]
    end

    @testset "the order of the points does not matter" begin
        rounded(pts) = unique([(round(x; digits = 2), round(y; digits = 2), 1) for (x, y, _) in pts])
        for (pts, factor) in ((touching, 1.0), (scene(3000, 0), 1.2), (scene(300, 40), 1.0), (rounded(scene(300, 40)), 1.0))
            labels = ids(pts; rule = :sr_tesseler, density_factor = factor, min_points = 1)
            @test maximum(labels) > 1
            for _ in 1:10
                perm = randperm(rng, length(pts))
                again = ids(pts[perm]; rule = :sr_tesseler, density_factor = factor, min_points = 1)
                @test members(again[invperm(perm)]) == members(labels)
            end
        end
    end

    @testset "sizes, labels and the other rule" begin
        pts = scene(1500, 60)
        smld = _make_2d_smld(pts)
        out, info = cluster(smld, VoronoiConfig(rule = :sr_tesseler))
        labels = [e.id for e in out.emitters]
        @test info.algorithm === :voronoi
        @test info.cluster_sizes == [count(==(l), labels) for l in 1:info.n_clusters]
        @test all(>=(5), info.cluster_sizes)
        @test unique(filter(>(0), labels)) == 1:info.n_clusters    # numbered in the order of the points
        # Without clusters to find, chance makes far fewer of them than with single cells.
        random = scene(3000, 0)
        @test 2 * maximum(ids(random; rule = :sr_tesseler)) < maximum(ids(random))
        # The default is the other rule.
        @test VoronoiConfig().rule === :cell
        @test ids(pts) == ids(pts; rule = :cell) != labels
        @test_throws ArgumentError cluster(smld, VoronoiConfig(rule = :tesseler))
    end
end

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
        # Exactly coincident (x,y) generators have no cell between them; we want a
        # clean ArgumentError before triangulation.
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

        # 0.0 and -0.0 are the same coordinate (`unique` alone keeps both).
        sz = _make_2d_smld([(0.0, 0.0, 1), (-0.0, 0.0, 1), (1.0, 0.0, 1), (0.0, 1.0, 1)])
        @test_throws ArgumentError cluster(sz, cfg)
        @test_throws ArgumentError SMLMClustering._voronoi_areas(sz.emitters)
        # Points are compared as the Float64 values the cells are computed from.
        @test SMLMClustering._has_coincident([(big(1.0), 1.0), (nextfloat(big(1.0)), 1.0), (2.0, 3.0)])
        # A group exactly on one line has no cells with area.
        line = _make_2d_smld([(y - 1, y, 1) for y in (1.0, 1.01, 1.08)])
        @test_throws ArgumentError cluster(line, cfg)
        @test_throws ArgumentError SMLMClustering._voronoi_areas(line.emitters)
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
        # An exactly collinear ring cannot bound a cell, whatever its rounded area.
        @test isempty(build_mask([[(y - 1, y) for y in (1.0, 1.01, 1.08)]]))
        @test length(build_mask([s])) == 1
        # A ring whose first edge is subnormal is still a rectangle, in every rotation.
        r = [(0.0, 0.0), (nextfloat(0.0), 0.0), (1.0, 0.0), (1.0, 0.25), (0.0, 0.25)]
        @test all(SMLMClustering.region_area(build_mask([circshift(r, k)])) == 0.25 for k in 0:4)
        # Extreme scales: a collinear ring near 1e154 (where orient2's products overflow)
        # is collinear, and a ring near 1e-162 (whose squared distances would underflow) is not.
        big_line = [(ldexp(t - 1.5, 513), ldexp(t - 1.51, 513)) for t in (1.5, 1.503, 1.9375, 1.0625)]
        @test SMLMClustering._collinear(big_line)
        t = 1.5e-162
        @test !any(SMLMClustering._collinear(circshift([(t, t), (2t, 2t), (0.0, 2t), (0.0, 0.0)], k)) for k in 0:3)
        # Exact at any dynamic range: where orient2 itself underflows, an exact rational
        # check decides (a triangle of area 1 spanning 2^538 to 2^-484, and a collinear
        # ring spanning 2^543 to 2^-461).
        x = 2.0^538
        tri1 = [(x, 0.0), (prevfloat(x), 0.0), (x, 2.0^-484)]
        @test !any(SMLMClustering._collinear(circshift(tri1, k)) for k in 0:2)
        @test all(SMLMClustering.region_area(build_mask([circshift(tri1, k)])) == 1.0 for k in 0:2)
        wide_line = [(ldexp(t, 543), ldexp(1 + 9t, -461)) for t in (-2.0^-24, 27 * 2.0^-14, 27 * 2.0^-49)]
        @test all(SMLMClustering._collinear(circshift(wide_line, k)) for k in 0:2)
        # orient2 returns a tiny nonzero (nextfloat(0.0)) on this exactly collinear ring:
        # the exact check, not that rounded value, must decide.
        tiny_line = [(ldexp(t, 10), ldexp(1 + 9t, -994)) for t in (-2.0^-24, 27 * 2.0^-14, 27 * 2.0^-49)]
        @test all(SMLMClustering._collinear(circshift(tiny_line, k)) for k in 0:2)
    end

    @testset "cell areas against exact rational cells" begin
        # Exact reference: the convex hull cut by the bisector toward every other
        # generator, in rational arithmetic (Float64 inputs are exact rationals).
        function exact_cells(pts)
            P = [(Rational{BigInt}(x), Rational{BigInt}(y)) for (x, y) in pts]
            cross(o, a, b) = (a[1] - o[1]) * (b[2] - o[2]) - (a[2] - o[2]) * (b[1] - o[1])
            chain(S) = foldl(S; init = eltype(P)[]) do h, p
                while length(h) >= 2 && cross(h[end - 1], h[end], p) <= 0
                    pop!(h)
                end
                push!(h, p)
            end
            S = sort(P)
            lo = chain(S); hi = chain(reverse(S))
            hull = vcat(lo[1:(end - 1)], hi[1:(end - 1)])
            map(eachindex(P)) do j
                poly = hull; p = P[j]
                for (k, q) in pairs(P)
                    k == j && continue
                    n = (q[1] - p[1], q[2] - p[2]); half = (n[1]^2 + n[2]^2) / 2
                    side(v) = (v[1] - p[1]) * n[1] + (v[2] - p[2]) * n[2] - half
                    out = eltype(P)[]
                    for (i, a) in pairs(poly)
                        b = poly[mod1(i + 1, length(poly))]; fa, fb = side(a), side(b)
                        fa <= 0 && push!(out, a)
                        if fa * fb < 0
                            t = fa / (fa - fb)
                            push!(out, (a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])))
                        end
                    end
                    poly = out
                end
                Float64(abs(sum(poly[i][1] * poly[mod1(i + 1, end)][2] -
                                poly[mod1(i + 1, end)][1] * poly[i][2] for i in eachindex(poly))) / 2)
            end
        end
        areas(pts) = first(SMLMClustering._voronoi_cell_areas(pts))
        relerr(pts) = maximum(abs.(areas(pts) ./ exact_cells(pts) .- 1))
        # Points on a ring: DelaunayTriangulation's clipping threw KeyError for
        # regular polygons, among them a decagon centered at (100, 100).
        @test relerr([(100 + cospi(2j / 10), 100 + sinpi(2j / 10)) for j in 0:9]) < 1e-12
        rng = Xoshiro(5)
        for _ in 1:40
            n = rand(rng, 4:12); θ = 2π * rand(rng); r = 10.0^rand(rng, -2:1)
            o = rand(rng, (0.0, 1.0, 5.0, 100.0))
            ring = [(o + r * cos(θ + 2π * j / n), o + r * sin(θ + 2π * j / n)) for j in 1:n]
            @test maximum(abs.(areas(ring) ./ (r^2 * sin(2π / n) / 2) .- 1)) < 1e-9
        end
        # Small cells at a hull corner, 3.9 nm apart in a 10 µm field: the library gave
        # one of them no area, and with one more point 35% of it.
        d = 1 / 256
        @test relerr([(10.0, 10.0), (0.0, 10.0), (10.0, 0.0), (10 + d, 3d), (10 + d, 2d)]) < 1e-12
        @test relerr([(10.0, 10.0), (0.0, 10.0), (10.0, 0.0), (10 + 3d, 0.0), (10 + d, 3d), (10 + d, 2d)]) < 1e-12
        # A 1e-6 µm² cell in a 10 cm field: summing its area from absolute coordinates
        # made it 43% too large.
        L = 100000.0; c = L / 2
        @test relerr([(0.0, 0.0), (L, 0.0), (0.0, L), (L, L), (c, c),
                      (c + 0.001, c), (c - 0.001, c), (c, c + 0.001), (c, c - 0.001)]) < 1e-6
        # A small cell at one end of a long thin hull: a cut point placed from the far
        # end of the edge made it 1.8% too large at 1 cm (191% at 10 cm).
        for L in (1e3, 1e4)
            @test relerr([(0.0, 0.0), (0.001, 0.001), (L, L), (L, L + 0.001)]) < 1e-6
        end
        # At 10 cm the same group is within 1e-8 of its length of a line: rejected.
        @test_throws ArgumentError areas([(0.0, 0.0), (0.001, 0.001), (1e5, 1e5), (1e5, 1e5 + 0.001)])
        # A near-collinear group on which DelaunayTriangulation stalled once its
        # coordinates were shifted, and a thin hull on which its representative-point
        # recomputation took seconds.
        @test relerr([(30000.0, 30000.0), (36666.666666666664, 41333.33333333334),
                      (43333.333333333336, 52666.66666666667), (50000.0, 64000.0),
                      (50000.0, 65250.0)]) < 1e-12
        @test relerr([(0.0, 0.0), (500.0, 0.001), (1000.0, 0.0)]) < 1e-9
        # Near-collinear groups on which DelaunayTriangulation, from some insertion
        # orders, missed an edge (a cell four times too large), threw, or did not
        # finish; the triangulation now starts from a wide triangle.
        g = [(100000.0 + 4000k, 100000.0 + 6800k) for k in 0:5]
        g[2] = (104000.0, prevfloat(106800.0)); push!(g, (120000.0, 134625.0))
        @test relerr(g) < 1e-12
        @test relerr([(x - 40000.0, y) for (x, y) in [(30000.0, 30000.0),
                      (36666.666666666664, 41333.33333333334), (43333.333333333336, 52666.66666666667),
                      (50000.0, 64000.0), (50000.0, 65250.0)]]) < 1e-12
        # The cells use a local random number generator: the global one is not advanced.
        Random.seed!(1); areas(g); r1 = rand()
        Random.seed!(1); @test rand() == r1
        # Groups within about 1e-8 to 1e-7 of their span of a line raise ArgumentError instead
        # of stalling or coming back wrong: a noise-free line in a 100 µm field (it
        # stalled about half the time from random insertion orders), and an integer line
        # with one point 1e5 ulps off it. A line with 1e-6 relative noise passes.
        nf = [(16.74714745214165, 10.757796219331365), (16.74700711313415, 10.756028417842954),
              (16.71834252545104, 10.394950612943944), (16.73538594194587, 10.609640581066527),
              (16.731446402341028, 10.560015575866528), (16.770214733530395, 11.048366710730487)]
        @test_throws ArgumentError areas(nf)
        il = [(Float64(i), 2.0i + 1) for i in 1:8]; il[4] = (il[4][1], il[4][2] + 1e5 * eps(il[4][2]))
        @test_throws ArgumentError areas(il)
        @test relerr([(t, 0.5t + 3 + 1e-6 * t * randn(rng)) for t in (1.0, 2.5, 3.0, 4.75, 6.0, 8.0)]) < 1e-6
        # The guard depends on the group's span, not on where it sits: two pairs 2.8 nm
        # apart across 8.192 mm pass at every exact translation (at 8192 the earlier
        # scale, set by the largest coordinate, rejected them).
        w = 2.0^-9
        for o in (0.0, 8192.0, 8193.0)
            @test relerr([(o, 0.0), (o + w, w), (o + 8192.0, 0.0), (o + 8192 - w, w)]) < 1e-9
        end
        # Coordinates out of range raise ArgumentError: non-finite, more than 1e150 from
        # the middle of the group's range on either axis, or a nonzero coordinate below
        # 2^-200 of the span.
        @test_throws ArgumentError areas([(0.0, 0.0), (1.0, 0.0), (0.0, Inf)])
        @test_throws ArgumentError areas([(0.0, 0.0), (1e160, 0.0), (0.0, 1e160)])
        @test_throws ArgumentError areas([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1e-320, 0.5)])
        d = 2.0^-280
        @test_throws ArgumentError areas([(1.0, 0.0), (0.0, 1.0), (d, 0.0), (-2d, d), (0.0, 2d), (2d, -2d)])
        # A nonzero coordinate that scaling would flush to zero is out of range too.
        @test_throws ArgumentError areas([(0.0, 0.0), (nextfloat(0.0), 0.0), (2.0, 0.0), (0.0, 2.0)])
        # The 1e150 limit is measured from the middle of each axis's range, wherever the
        # group sits: a rectangle 1.5e150 wide with a corner at zero keeps its quarter
        # areas (to rounding), and one 2.1e150 wide is out of range.
        q = areas([(0.0, 0.0), (1.5e150, 0.0), (0.0, 1e149), (1.5e150, 1e149)])
        @test length(q) == 4 && all(isapprox.(q, 3.75e298; rtol = 1e-12))
        @test_throws ArgumentError areas([(0.0, 0.0), (2.1e150, 0.0), (0.0, 1e149), (2.1e150, 1e149)])
        # A half-range that rounds onto 1e150 is decided exactly: just above is out.
        L = 1e150
        @test_throws ArgumentError areas([(-eps(L) / 2, 0.0), (2L, 0.0), (-eps(L) / 2, L), (2L, L)])
        q = areas([(0.0, 0.0), (2L, 0.0), (0.0, L), (2L, L)])
        @test length(q) == 4 && all(>(0), q)
        # A subnormal span is scaled without overflow; its areas underflow to zero.
        L = 2.0^-1024
        @test areas([(0.0, 0.0), (L, 0.0), (0.0, L)]) == zeros(3)
        # The sign of a zero and the order of the points change nothing: the start
        # triangle, and with it the near-line decision, depend only on the point set.
        pz(z) = [(0.0, 0.0), (z, 4096.0), (0.0, 8192.0), (3 / 4096, 4096 + 1 / 256)]
        @test areas(pz(-0.0)) == areas(pz(0.0))
        @test relerr(pz(0.0)) < 1e-12
        q = pz(0.0)
        @test all(isapprox.(areas(q[[3, 1, 4, 2]]), areas(q)[[3, 1, 4, 2]]; rtol = 1e-12))  # cut order may differ
        # The pairs of cells that share a side, which the clustering links cells by. On a
        # grid they are the 24 pairs one step apart, in every order of the points: cells
        # across a diagonal meet in a point only.
        grid = [(Float64(i), Float64(j)) for i in 0:3 for j in 0:3]
        pairs_(p, perm = eachindex(p)) =
            Set(Set(perm[[e...]]) for e in SMLMClustering._voronoi_cell_areas(p[perm])[2])
        steps = Set(Set((i, j)) for i in 1:16 for j in 1:16
                    if sum(abs, grid[i] .- grid[j]) == 1)
        @test length(steps) == 24
        @test all(pairs_(grid, randperm(Xoshiro(r), 16)) == steps for r in 1:20)
        # Two points on a straight border with a third just inside it between them: their
        # cells meet only outside the hull. Without the third they share a side.
        border = [(0.0, 0.0), (0.0, 10.0), (12.0, 0.0), (12.0, 10.0), (0.1, 5.0)]
        @test !(Set((1, 2)) in pairs_(border))
        @test Set((1, 2)) in pairs_(border[1:4])
        # Points on hull edges are dropped from the polygon that is cut; the cells stay.
        @test SMLMClustering._hull_corners([(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]) ==
              [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]
        strip = vcat([(2.0 * i, 0.0) for i in 0:10], [(2.0 * i, 0.05) for i in 0:10],
                     [(20 * rand(rng), 0.05 * rand(rng)) for _ in 1:10])
        @test relerr(strip) < 1e-9
        # Random sets: uniform, and a 10 nm cluster far out in a field that contains zero.
        for _ in 1:30
            u = [(rand(rng), rand(rng)) for _ in 1:rand(rng, 3:25)]
            @test relerr(u) < 1e-11
            f = vcat([(1e4 * rand(rng), 1e4 * rand(rng)) for _ in 1:10],
                     [(9000 + 0.01 * randn(rng), 9000 + 0.01 * randn(rng)) for _ in 1:8])
            @test relerr(f) < 1e-6
        end
    end

end
