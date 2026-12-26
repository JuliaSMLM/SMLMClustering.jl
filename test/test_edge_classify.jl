using Test
using Random
using Statistics
using SMLMClustering
using SMLMData

# A dummy concrete subtype to exercise the unsupported-config fallback error.
struct _UnsupportedEdgeConfig <: SMLMClustering.AbstractEdgeClassifyConfig end

# Synthetic: dense disk (cell) at (5,5) r=2 + sparse background, in a 10µm FOV.
function _edge_cloud(seed; n_cell = 7000, n_noise = 350)
    rng = Random.MersenneTwister(seed)
    x = Float64[]; y = Float64[]
    while length(x) < n_cell
        xx = 10rand(rng); yy = 10rand(rng)
        (xx - 5)^2 + (yy - 5)^2 <= 2.0^2 && (push!(x, xx); push!(y, yy))
    end
    for _ in 1:n_noise
        push!(x, 10rand(rng)); push!(y, 10rand(rng))
    end
    return x, y
end

function _edge_smld(x, y)
    cam = IdealCamera(1:100, 1:100, 0.1)            # 10µm FOV, edges 0:0.1:10
    em = [Emitter2DFit{Float64}(x[i], y[i], 1000.0, 10.0, 0.01, 0.01, 50.0, 2.0;
                                frame = 1, dataset = 1) for i in eachindex(x)]
    return BasicSMLD(em, cam, 1, 1, Dict{String,Any}())
end

const _FOV = (0.0, 10.0, 0.0, 10.0)

@testset "EdgeClassify (dispatch)" begin

    @testset "config types + convention" begin
        @test AbstractEdgeClassifyConfig <: SMLMData.AbstractSMLMConfig
        for T in (OuterPolygonConfig, KdeValleyConfig)
            @test T <: AbstractEdgeClassifyConfig
        end
        @test OuterPolygonConfig().alpha_nm == 300.0
        @test OuterPolygonConfig().rho_k_thresh == 200.0
        @test OuterPolygonConfig().k_list == (16, 128)        # frozen tuple → immutable provenance
        @test KdeValleyConfig().alpha_nm == 600.0             # validated, baked into the type
        @test KdeValleyConfig().sigma_nm == 150.0
        @test method_name(OuterPolygonConfig()) == "outer_polygon"
        @test method_name(KdeValleyConfig()) == "kde_valley"
    end

    @testset "validation + error paths" begin
        @test_throws ArgumentError classify_emitters([0.0,1.0], [0.0,1.0],
            KdeValleyConfig(sigma_nm = 0.0); fov_um = (0.0,1.0,0.0,1.0))
        @test_throws ArgumentError classify_emitters([0.0,1.0], [0.0,1.0],
            OuterPolygonConfig(alpha_nm = -1.0); fov_um = (0.0,1.0,0.0,1.0))
        @test_throws ArgumentError classify_emitters([0.0,1.0], [0.0],
            OuterPolygonConfig(); fov_um = _FOV)
        @test_throws ArgumentError classify_emitters([0.0,1.0], [0.0,1.0],
            OuterPolygonConfig(); fov_um = (1.0,0.0,0.0,1.0))
        # unsupported config subtype → clear error (not a raw MethodError)
        @test_throws ErrorException classify_emitters([0.0,1.0], [0.0,1.0],
            _UnsupportedEdgeConfig(); fov_um = _FOV)
    end

    @testset "degenerate + outlier inputs" begin
        # The pure-Julia Delaunay engine returns no triangles on fewer-than-3-
        # distinct or collinear input; the _alpha_shape_loops guard then surfaces
        # the package's clean no-boundary ErrorException (no crash/hang).
        @test_throws ErrorException classify_emitters(fill(5.0, 12), fill(5.0, 12),
            OuterPolygonConfig(); fov_um = (0.0,12.0,0.0,12.0))               # all identical
        @test_throws ErrorException classify_emitters(collect(1.0:12.0), fill(3.0, 12),
            OuterPolygonConfig(); fov_um = (0.0,13.0,0.0,13.0))               # all collinear
        # exact duplicates inside a valid dense cloud must classify, not crash
        x, y = _edge_cloud(7)
        info = classify_emitters(vcat(x, fill(x[1], 25)), vcat(y, fill(y[1], 25)),
            OuterPolygonConfig(rho_k_thresh = 50.0); fov_um = _FOV)
        @test info isa EdgeClassifyInfo && info.n_interior > 0
        # EVERY point duplicated past alpha_knn: without the coincident-coordinate
        # dedup, every k-NN distance is 0 → adaptive α collapses to 0 → no loops. The
        # shape must still form (dedup runs before the alpha-shape).
        copies = OuterPolygonConfig().alpha_knn + 1
        xd = repeat(x, inner = copies); yd = repeat(y, inner = copies)
        infod = classify_emitters(xd, yd, OuterPolygonConfig(rho_k_thresh = 50.0); fov_um = _FOV)
        @test !isempty(infod.cells) && infod.n_interior > 0
        # a far-outlier localization must not blow the footprint/enclosure raster
        # (extent is clamped to the FOV ± one FOV-width); just complete bounded.
        xc, yc = _edge_cloud(8)
        info2 = classify_emitters(vcat(xc, 5000.0), vcat(yc, 5000.0),
            KdeValleyConfig(sigma_nm = 200.0); fov_um = _FOV)
        @test info2 isa EdgeClassifyInfo
    end

    @testset "delaunay engine robustness" begin
        DT = SMLMClustering.EdgeClassify._delaunay_triangles
        # signed-zero coincident points must dedup as one (a -0.0 phantom vertex
        # would corrupt the triangulation): (0,0),(-0,0),(1,0),(0,1) → 3 distinct → 1 tri
        @test length(DT([0.0 -0.0 1.0 0.0; 0.0 0.0 0.0 1.0])) == 1
        # non-finite coordinates rejected cleanly (not a crash / InexactError)
        @test_throws ArgumentError DT([0.0 1.0 NaN; 0.0 0.0 1.0])
        @test_throws ArgumentError DT([0.0 1.0 0.5; 0.0 Inf 1.0])
        # sanity on small exact inputs
        @test length(DT([0.0 1.0 1.0 0.0; 0.0 0.0 1.0 1.0])) == 2   # unit square → 2
        @test length(DT([0.0 1.0 0.5; 0.0 0.0 1.0])) == 1           # single triangle
        @test isempty(DT([1.0 2.0 3.0; 1.0 2.0 3.0]))               # collinear → none
    end

    @testset "fov_um accepts Int tuple" begin
        x, y = _edge_cloud(1)
        info = classify_emitters(x, y, OuterPolygonConfig(rho_k_thresh = 50.0); fov_um = (0, 10, 0, 10))
        @test info isa EdgeClassifyInfo
        @test info.fov_um === (0.0, 10.0, 0.0, 10.0)
    end

    @testset "dispatch + partition" begin
        x, y = _edge_cloud(1)
        for cfg in (OuterPolygonConfig(rho_k_thresh = 50.0), KdeValleyConfig(sigma_nm = 200.0))
            info = classify_emitters(x, y, cfg; fov_um = _FOV)
            @test info isa EdgeClassifyInfo
            @test typeof(info.config) == typeof(cfg)
            @test eltype(info.class) == Symbol
            @test all(c -> c in (:outside, :membrane, :interior), info.class)
            @test info.n_outside + info.n_membrane + info.n_interior == info.n_emitters
            @test length(info.class) == length(x)
            @test all((info.class .!= :outside) .== in_cell(info))
            @test 0.0 <= interior_fraction(info) <= 1.0
            # multi-cell mask: published cells + back-compat outer_polygon
            @test info.cells isa Vector{CellPolygon}
            @test !isempty(info.cells)
            @test info.outer_polygon == info.cells[1].outer
            @test all((info.class .!= :outside) .== info.inside_outer)
        end
    end

    @testset "topology contract" begin
        x, y = _edge_cloud(2)
        oi = classify_emitters(x, y, OuterPolygonConfig(rho_k_thresh = 50.0); fov_um = _FOV)
        @test all(in_cell(oi) .== oi.inside_outer)   # outer: no enclosure
        ki = classify_emitters(x, y, KdeValleyConfig(sigma_nm = 200.0); fov_um = _FOV)
        for i in 1:ki.n_emitters
            if ki.class[i] == :interior && !ki.inside_outer[i]
                @test isnan(ki.dist_to_outer_um[i])   # enclosure-recovered → NaN geometric dist
            end
            ki.inside_outer[i] && @test in_cell(ki)[i]   # geometric ⊆ topological
        end
    end

    @testset "SMLD API + metadata mirror" begin
        x, y = _edge_cloud(3)
        smld = _edge_smld(x, y)
        smld_out, info = classify_emitters(smld, KdeValleyConfig(sigma_nm = 200.0))
        @test smld_out isa BasicSMLD
        @test info isa EdgeClassifyInfo
        # Only GEOMETRY is mirrored to metadata (subset-safe); the per-emitter class is
        # NOT (it would desync under emitter-subsetting) — it lives in info.class.
        @test haskey(smld_out.metadata, "edge_cells")
        @test smld_out.metadata["edge_cells"] === info.cells
        @test haskey(smld_out.metadata, "edge_outer_polygon")
        @test !haskey(smld_out.metadata, "edge_classify_class")
        # per-emitter class is the info channel; interior_mask is its strict subset
        @test all(c -> c in (:interior, :membrane, :outside), info.class)
        @test interior_mask(info) == (info.class .== :interior)
        @test info.n_emitters == length(smld.emitters)
    end

    @testset "concavity metric" begin
        x, y = _edge_cloud(5)
        info = classify_emitters(x, y, OuterPolygonConfig(rho_k_thresh = 50.0); fov_um = _FOV)
        rep = compute_concavity_metric(info, x, y)
        @test rep isa ConcavityMetricReport
        @test rep.n_interior == info.n_interior
        @test rep.n_suspect >= 0
    end

    @testset "write_edge_artifacts" begin
        x, y = _edge_cloud(6)
        info = classify_emitters(x, y, KdeValleyConfig(sigma_nm = 200.0); fov_um = _FOV)
        mktempdir() do dir
            leaf = joinpath(dir, "cond", "cell")
            write_edge_artifacts(leaf, info, x, y; condition = "cond", cell = "cell")
            @test isfile(joinpath(leaf, "classified.tsv"))
            @test isfile(joinpath(leaf, "params.json"))
            @test isfile(joinpath(leaf, "manifest.json"))
            hdr = readlines(joinpath(leaf, "classified.tsv"))
            @test occursin("schema_version: 2", hdr[1])
            @test occursin("in_cell", hdr[6])
        end
    end

    @testset "emitters that outline the mask are in the cell" begin
        # The mask's vertices are emitters. Rotating the field by 180 degrees (exact in
        # floating point) keeps the mask, so it must keep every emitter's class.
        rng = Xoshiro(11)
        pts = [(6rand(rng) - 3, 6rand(rng) - 3) for _ in 1:4000]
        filter!(p -> hypot(p...) < 3, pts)
        x = first.(pts); y = last.(pts)
        cfg = OuterPolygonConfig(rho_k_thresh = 5.0)
        a = classify_emitters(x, y, cfg; fov_um = (-5.0, 5.0, -5.0, 5.0))
        b = classify_emitters(-x, -y, cfg; fov_um = (-5.0, 5.0, -5.0, 5.0))
        @test a.class == b.class
        ring = Set(v for c in a.cells for v in c.outer)
        on = [p in ring for p in pts]
        @test count(on) > 50
        @test all(a.class[on] .== :membrane)
        @test all(a.dist_to_outer_um[on] .== 0)
        # the public membership test agrees, with holes kept too
        @test in_region.(x, y, Ref(a.cells)) == in_cell(a)
        ring_shaped = hypot.(x, y) .> 1
        u = x[ring_shaped]; v = y[ring_shaped]
        k = classify_emitters(u, v, OuterPolygonConfig(rho_k_thresh = 5.0, keep_internal = true);
                              fov_um = (-5.0, 5.0, -5.0, 5.0))
        @test sum(length(c.holes) for c in k.cells) > 0
        @test in_region.(u, v, Ref(k.cells)) == in_cell(k)
    end

    @testset "small clouds, Float32 coordinates and any metadata" begin
        rng = Xoshiro(12)
        cfg = OuterPolygonConfig(rho_k_thresh = 0.5, k_list = (5,))
        x = 5rand(rng, 100); y = 5rand(rng, 100)
        info = classify_emitters(x, y, cfg; fov_um = (0.0, 5.0, 0.0, 5.0))
        @test compute_concavity_metric(info, x, y).n_interior == info.n_interior   # fewer than 129
        x32 = Float32.(x); y32 = Float32.(y)
        i32 = classify_emitters(x32, y32, cfg; fov_um = (0.0, 5.0, 0.0, 5.0))
        @test compute_concavity_metric(i32, x32, y32).n_interior == i32.n_interior
        mktempdir() do dir
            write_edge_artifacts(joinpath(dir, "a"), i32, x32, y32; condition = "c", cell = "1")
            @test isfile(joinpath(dir, "a", "manifest.json"))
            smld = _edge_smld(x, y)
            smld.metadata["modality"] = :dstorm
            smld.metadata["transform"] = [1.0 0.0; 0.0 1.0]
            smld.metadata["note"] = missing
            out, si = classify_emitters(smld, cfg)
            write_edge_report(compute_edge_report(out, si); output_dir = joinpath(dir, "b"))
            params = read(joinpath(dir, "b", "params.json"), String)
            @test occursin("\"modality\": \"dstorm\"", params)
            @test occursin("\"note\": null", params)
            @test isfile(joinpath(dir, "b", "manifest.json"))
        end
    end

    # Molecules that each appear several times: parts of the alpha shape meet at points.
    function _blinking_cell(rng; molecules = 60.0, r = 2.0)
        pts = NTuple{2,Float64}[]
        for _ in 1:round(Int, 100molecules)
            p = (10rand(rng), 10rand(rng))
            hypot(p[1] - 5, p[2] - 5) < r || continue
            append!(pts, [(p[1] + 0.01randn(rng), p[2] + 0.01randn(rng)) for _ in 1:5])
        end
        append!(pts, [(10rand(rng), 10rand(rng)) for _ in 1:50])
        return shuffle!(rng, pts)
    end

    @testset "the mask is the union of the kept triangles, in any input order" begin
        EC = SMLMClustering.EdgeClassify
        for seed in 1:4
            rng = Xoshiro(seed)
            pts = _blinking_cell(rng)
            X = [p[k] for k in 1:2, p in pts]
            tris = EC._delaunay_triangles(X)
            area(t) = abs(EC._polygon_area([pts[i] for i in t]))
            covered = sum(area(t) for t in tris if EC._circumradius((pts[i] for i in t)...) <= 0.12)
            m = build_mask(EC._alpha_shape_loops(X, 0.12); keep_internal = true, min_cell_frac = 0)
            @test region_area(m) ≈ covered rtol = 1e-10
            for cfg in (KdeValleyConfig(), OuterPolygonConfig(rho_k_thresh = 50.0))
                a = classify_emitters(first.(pts), last.(pts), cfg; fov_um = _FOV)
                q = randperm(rng, length(pts))
                b = classify_emitters(first.(pts[q]), last.(pts[q]), cfg; fov_um = _FOV)
                @test b.class == a.class[q]
                @test region_area(b.cells) ≈ region_area(a.cells) rtol = 1e-12
                # the loop that holds the published outline is marked, split or not
                ring = Set(a.cells[1].outer)
                own = only(l for (l, loop) in enumerate(a.loops) if issubset(ring, Set(loop)))
                @test a.loop_diagnostics[own].used_in_outer
            end
        end
    end

    @testset "artifact values" begin
        x, y = _edge_cloud(7; n_cell = 1000, n_noise = 0)
        for (α, text) in ((Inf, "Inf"), (1e20, "1.0e20"), (450.0, "450"))
            info = classify_emitters(x, y, OuterPolygonConfig(alpha_nm = α, alpha_adaptive = false,
                                                              rho_k_thresh = 1.0); fov_um = _FOV)
            mktempdir() do dir
                write_edge_artifacts(dir, info, x, y; condition = "c", cell = "1",
                                     smld_input_meta = Dict("modality" => :dstorm))
                @test isfile(joinpath(dir, "manifest.json"))
                @test "# alpha_nm: $text" in readlines(joinpath(dir, "polygon_loops.tsv"))
            end
        end
        mktempdir() do dir            # not a git repository: the state is unknown, not clean
            @test SMLMClustering.EdgeClassify._git_provenance(dir) == ("", nothing)
        end
    end

    @testset "grid coordinates in any order" begin
        # The diagonal of a square decides which emitter is in the cell here.
        h = 2.0^-10
        pts = [(0.0, 0.0), (h, 0.0), (h, h), (0.0, h), (0.0, -h / 4), (h, -h / 4), (256.0, 256.0)]
        cfg = OuterPolygonConfig(rho_k_thresh = 0.0, core_frac = 0.0, alpha_knn = 1, alpha_scale = 1.0)
        run(p) = Dict(zip(p, classify_emitters(first.(p), last.(p), cfg; fov_um = (-1.0, 300.0, -1.0, 300.0)).class))
        @test run(pts) == run(pts[[1, 2, 4, 3, 5, 6, 7]]) == run(reverse(pts))
    end

    @testset "concavity suspects when the field cuts every side" begin
        x = [0.0, 1.0, 1.0, 0.0, 0.1]; y = [0.0, 0.0, 1.0, 1.0, 0.5]
        info = classify_emitters(x, y, OuterPolygonConfig(alpha_nm = Inf, alpha_adaptive = false,
                                 rho_k_thresh = 0.0, core_frac = 0.0); fov_um = (0.0, 1.0, 0.0, 1.0))
        rep = compute_concavity_metric(info, x, y; asym_R_nm = 1500.0)
        @test rep.n_suspect_fov_edge == rep.n_suspect >= 1
    end

    @testset "parts that touch at points enclose a void" begin
        # The corners of a square, cut off along its diamond, touch at four points.
        EC = SMLMClustering.EdgeClassify
        pts = [(0.0, 1.0), (1.0, 0.0), (0.0, -1.0), (-1.0, 0.0),
               (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0), (-1.0, 1.0)]
        corners = [(1, 2, 5), (2, 3, 6), (3, 4, 7), (4, 1, 8)]
        for q in ([1, 2, 3, 4], [3, 1, 4, 2], [4, 3, 2, 1])
            loops = EC._boundary_polygons(pts, corners[q])
            @test EC._polygon_area.(loops) == [4.0, -2.0]
            @test region_area(build_mask(loops)) == 4
            @test region_area(build_mask(loops; keep_internal = true)) == 2
        end
        # Molecules seen a varying number of times, about 11 on average.
        rng = Xoshiro(2)
        x = Float64[]; y = Float64[]; cell = Bool[]
        for _ in 1:10000
            p = (10rand(rng), 10rand(rng))
            hypot(p[1] - 5, p[2] - 5) < 3 || continue
            for _ in 0:floor(Int, -10log(rand(rng)))
                push!(x, p[1] + 0.01randn(rng)); push!(y, p[2] + 0.01randn(rng)); push!(cell, true)
            end
        end
        for _ in 1:50
            push!(x, 10rand(rng)); push!(y, 10rand(rng)); push!(cell, false)
        end
        info = classify_emitters(x, y, KdeValleyConfig(alpha_knn = 5); fov_um = _FOV)
        @test count(in_cell(info) .& cell) > 0.8 * count(cell)
    end

    @testset "the rim of a dense cell with nothing around it" begin
        # An evenly filled disc of radius 3 µm. At its edge the density is half the interior's.
        rng = Xoshiro(41)
        polar(r, t) = (5 + r * cos(t), 5 + r * sin(t))
        disc(ρ, R0, R1) = [polar(sqrt(R0^2 + (R1^2 - R0^2) * rand(rng)), 2π * rand(rng)) for _ in 1:round(Int, ρ * π * (R1^2 - R0^2))]
        for ρ in (300.0, 1000.0)
            pts = disc(ρ, 0, 3)
            info = classify_emitters(first.(pts), last.(pts), KdeValleyConfig(); fov_um = _FOV)
            rim = [hypot(x - 5, y - 5) > 2.9 for (x, y) in pts]
            @test mean(in_cell(info)[rim]) > 0.95                # 0.75 and 0.69 up to 0.4.4
            @test 0.97 < region_area(info.cells) / 9π < 1.0
        end
        # Localizations around it are not taken in: 10 times less dense, and a few.
        for ρ_out in (100.0, 1.0)
            cell, out = disc(1000.0, 0, 3), disc(ρ_out, 3, 4.9)
            info = classify_emitters(first.([cell; out]), last.([cell; out]), KdeValleyConfig(); fov_um = _FOV)
            far = [hypot(x - 5, y - 5) > 3.2 for (x, y) in out]
            @test mean(in_cell(info)[(length(cell) + 1):end][far]) < 0.01
            @test mean(in_cell(info)[1:length(cell)]) > 0.99
            # The outline stays on the edge: the true rim is called membrane, not interior.
            rim = [hypot(x - 5, y - 5) > 2.9 for (x, y) in cell]
            @test mean(info.class[1:length(cell)][rim] .== :membrane) > 0.6
        end
        # Half the peak's density is a limit, not the cutoff: a second cell at 0.4 of it is kept.
        two = [[(0.5x, 0.5y) for (x, y) in disc(ρ / 4, 0, 4)] for ρ in (1000.0, 400.0)]
        x = [first.(two[1]); first.(two[2]) .+ 5]; y = [last.(two[1]); last.(two[2])]
        append!(x, 10 .* rand(rng, 30)); append!(y, 5 .+ 5 .* rand(rng, 30))
        info = classify_emitters(x, y, KdeValleyConfig(); fov_um = _FOV)
        n1 = length(two[1])
        @test length(info.cells) == 2
        @test mean(in_cell(info)[1:n1]) > 0.95 && mean(in_cell(info)[(n1 + 1):(end - 30)]) > 0.95
        # A cell that fills the field has no rim: all of it is in the cell.
        n = 30_000
        info = classify_emitters(10 .* rand(rng, n), 10 .* rand(rng, n), KdeValleyConfig(); fov_um = _FOV)
        @test all(in_cell(info))
        # The limit holds with nothing or next to nothing around the cell, whatever a few
        # localizations at its corners read, and not with surroundings 10 times less dense.
        # (The peak of this narrow mode is read up to 15 % off.)
        cutoff(low...) = SMLMClustering.EdgeClassify._kde_cutoff(
            [1000 .+ 50 .* randn(Xoshiro(42), 5000); low...], KdeValleyConfig()) / 1000
        @test 0.4 < cutoff() < 0.6
        @test 0.4 < cutoff(fill(200.0, 5)) < 0.6                    # corners
        @test 0.4 < cutoff(fill(2.0, 500), fill(200.0, 100)) < 0.6  # 1/500, and points beside the rim
        @test cutoff(fill(100.0, 500)) > 0.75
        # A second cell with half the density, nothing around: its rim is not taken for surroundings.
        two = [disc(ρ, 0, 2.2) for ρ in (1000.0, 500.0)]
        x = [first.(two[1]) .- 2.5; first.(two[2]) .+ 2.5]; y = [last.(two[1]); last.(two[2])]
        info = classify_emitters(x, y, KdeValleyConfig(); fov_um = _FOV)
        @test mean(in_cell(info)[(length(two[1]) + 1):end]) > 0.7
        # The left base of the peak.
        base, peak = SMLMClustering.EdgeClassify._kde_leftbase([zeros(100); fill(2.0, 1000)])
        @test base < peak
        @test peak ≈ 2 atol = 0.05
        @test SMLMClustering.EdgeClassify._kde_leftbase(fill(1.5, 10)) == (1.5, 1.5)
    end

    @testset "eight localizations per molecule" begin
        # The 5th neighbor is another localization of the same molecule; the 10th is not.
        @test OuterPolygonConfig().alpha_knn == KdeValleyConfig().alpha_knn == 10
        rng = Xoshiro(42)
        x = Float64[]; y = Float64[]
        for _ in 1:2827
            r = 3 * sqrt(rand(rng)); t = 2π * rand(rng)
            append!(x, 5 + r * cos(t) .+ 0.01 .* randn(rng, 8)); append!(y, 5 + r * sin(t) .+ 0.01 .* randn(rng, 8))
        end
        for cfg in (OuterPolygonConfig(rho_k_thresh = 20.0), KdeValleyConfig())
            @test mean(in_cell(classify_emitters(x, y, cfg; fov_um = _FOV))) > 0.98      # 0.12 and 0.13 up to 0.4.4
        end
        # One localization per molecule: a bay 1.4 µm wide and 3 µm deep stays open.
        bay = [(x, y) for (x, y) in zip(x[1:8:end], y[1:8:end]) if x < 5 || abs(y - 5) > 0.7]
        for cfg in (OuterPolygonConfig(rho_k_thresh = 20.0), KdeValleyConfig())
            info = classify_emitters(first.(bay), last.(bay), cfg; fov_um = _FOV)
            @test !any(u -> in_region(u, 5.0, info.cells), 5.8:0.1:8.0)
            @test mean(in_cell(info)) > 0.95
        end
    end

    @testset "a dim cell beside a bright one" begin
        # Discs of radius 1.5 µm with their centers 5 µm apart, one 12 times dimmer than the other.
        rng = Xoshiro(43)
        disc(n, R, cx, cy) = [(cx + r * cos(t), cy + r * sin(t)) for (r, t) in ((R * sqrt(rand(rng)), 2π * rand(rng)) for _ in 1:n)]
        bright, dim = disc(36_000, 1.5, 2.5, 5.0), disc(3_000, 1.5, 7.5, 5.0)
        info = classify_emitters(first.([bright; dim]), last.([bright; dim]), OuterPolygonConfig(); fov_um = _FOV)
        @test length(info.cells) == 2                                    # 1 up to 0.4.4
        @test mean(in_cell(info)[(length(bright) + 1):end]) > 0.95
        # A small group beside a cell is still judged by the median of the field, and dropped.
        filter_ = SMLMClustering.EdgeClassify._relative_core_filter
        pts = [bright; disc(200, 0.2, 5.0, 5.0)]
        kept(min_cell_frac) = filter_(first.(pts), last.(pts), collect(eachindex(pts)), 0.6, 0.1, min_cell_frac)
        @test kept(1 / 3) == eachindex(bright)
        @test kept(0.0) == eachindex(pts)                                # any group may be a cell
    end

end
