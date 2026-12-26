# Voronoi-tessellation backend: density clustering by the areas of Voronoi cells, with two
# rules for which points are dense and which of them belong together:
#
# - `:cell` (_cell_labels) takes the area of each point's own cell and joins dense points
#   whose cells share a side;
# - `:sr_tesseler` (_sr_tesseler_labels) is the rule of Levet et al., "SR-Tesseler: a method
#   to segment and quantify localization-based super-resolution microscopy data," Nat.
#   Methods (2015): the density over a cell and its neighbors, joined through triangles.
#
# Small clusters are relabeled noise via `min_points`.
#
# Uses DelaunayTriangulation.jl (pure Julia, 2D). 3D clustering is not
# supported — `use_3d=true` raises an error.

"""
    VoronoiConfig(; rule=:cell, density_factor=2.0, min_points=5, use_3d=false,
                    per_dataset=true, remove_unclustered=false)

Configuration for clustering SMLM localizations by the area of their Voronoi cells.

# Algorithm
1. Build the Voronoi tessellation of the localization coordinates (per
   dataset when `per_dataset=true`), clipped to the convex hull so every
   generator has a finite cell.
2. A localization is **dense** when its density exceeds `density_factor × mean_density`,
   where the mean density is the number of points over the area of their convex hull.
3. Dense points that are neighbors are merged into clusters.
4. Clusters with fewer than `min_points` members are relabeled noise
   (`id = 0`); the rest are renumbered compactly `1..K` within the group.

`rule` sets steps 2 and 3:

- `:cell` (default): the density of a localization is one over the area of its own cell,
  and dense points are neighbors when their clipped cells share a side.
- `:sr_tesseler`, the rule of SR-Tesseler (Levet et al., Nat. Methods 2015): the density is
  the number of points in the cell and all its neighboring cells over their summed area.
  Delaunay triangles whose three corners are dense form a cluster when they share a side.
  A point where two clusters touch belongs to the larger one, before `min_points` is applied.

The clusters of the two rules differ: evenly spread random points give about a tenth as
many with `:sr_tesseler`, and clusters along a straight border of the field, micrometers
apart, are often joined by it. Say which rule was used. The manual page of the method has the
numbers, and what the SR-Tesseler program does otherwise.

# Fields
- `rule::Symbol = :cell`: `:cell` or `:sr_tesseler`, see above.
- `density_factor::Float64 = 2.0`: density threshold multiplier. Higher values
  require stronger local density to qualify as a cluster member (fewer dense points).
- `min_points::Int = 5`: minimum cluster size; smaller connected components
  become noise.
- `use_3d::Bool = false`: must be `false`. 3D Voronoi clustering is not
  supported — DelaunayTriangulation.jl is 2D only.
- `per_dataset::Bool = true`: cluster within each dataset independently so
  that `(dataset, id)` uniquely identifies a cluster.
- `remove_unclustered::Bool = false`: drop noise emitters (`id == 0`) from the
  returned SMLD.

!!! note "Boundary handling"
    Cells are clipped to the convex hull of the generator set. Generators on
    the hull get cells smaller than their true infinite-plane area, which can
    bias mean-area estimates on very small groups. In practice the effect is
    second-order for SMLM datasets with thousands of localizations.

!!! note "Degenerate input"
    Groups with fewer than 3 points are tagged all-noise (a tessellation
    requires at least 3 non-collinear points). Groups containing exact-duplicate
    (x,y) coordinate pairs raise `ArgumentError`; deduplicate input
    localizations before calling `cluster`. Coordinates are converted to
    `Float64` first, and every check here applies to the converted values. A
    group of 3 or more points also raises `ArgumentError` when its points lie on
    a straight line, or closer to one than about 1e-8 to 1e-7 of their span, or
    when its coordinates are not finite, lie more than 1e150 from the middle of
    the group's range on either axis, or are nonzero but smaller than about
    2^-200 of the group's span.

# Example
```julia
cfg = VoronoiConfig(density_factor=2.0, min_points=5)
(smld_out, info) = cluster(smld, cfg)
(smld_out, info) = cluster(smld, VoronoiConfig(rule=:sr_tesseler))
```

See also: [`AbstractClusterConfig`](@ref), [`ClusterInfo`](@ref), [`cluster`](@ref).
"""
Base.@kwdef struct VoronoiConfig <: AbstractClusterConfig
    rule::Symbol = :cell
    density_factor::Float64 = 2.0
    min_points::Int = 5
    use_3d::Bool = false
    per_dataset::Bool = true
    remove_unclustered::Bool = false
end

# The two rules. Each returns a label per point (0 = in no cluster) before `min_points` is
# applied, and the number of labels; labels count up in the order of the points.

function _cell_labels(areas::Vector{Float64}, edges, density_factor::Float64)
    n = length(areas)
    dense = areas .< sum(areas) / n / density_factor
    return _connected_components_bfs(_build_adj(n, edges), dense)
end

function _sr_tesseler_labels(pts, areas::Vector{Float64}, tri, density_factor::Float64)
    n = length(areas)
    # The density over a cell and all its neighbors.
    cells = ones(Int, n)
    total = copy(areas)
    for (i, j) in DelaunayTriangulation.each_solid_edge(tri)
        cells[i] += 1; total[i] += areas[j]
        cells[j] += 1; total[j] += areas[i]
    end
    # The 1e-12 covers rounding: where all cells are neighbors, every density is the mean.
    dense = cells ./ total .> density_factor * n / sum(areas) * (1 + 1e-12)

    # Triangles with three dense corners, joined where two of them have a side in common.
    triangles = [t for t in DelaunayTriangulation.each_solid_triangle(tri) if all(v -> dense[v], t)]
    sides = sort!([(minmax(a, b), k) for (k, (u, v, w)) in pairs(triangles)
                                     for (a, b) in ((u, v), (v, w), (w, u))])
    shared = [(s[2], t[2]) for (s, t) in zip(sides, Iterators.drop(sides, 1)) if s[1] == t[1]]
    piece, n_pieces = _connected_components_bfs(_build_adj(length(triangles), shared),
                                                trues(length(triangles)))
    members = [Int[] for _ in 1:n_pieces]
    for (k, t) in pairs(triangles)
        append!(members[piece[k]], t)
    end
    foreach(m -> unique!(sort!(m; by = v -> pts[v])), members)

    # Pieces can touch in a point. It goes to the largest of them, written last; between
    # equal ones the coordinates decide, so the order of the points does not matter.
    label = zeros(Int, n)
    for (l, m) in pairs(sort!(members; by = m -> (length(m), pts[m])))
        label[m] .= l
    end
    number = Dict{Int,Int}()
    return [l == 0 ? 0 : get!(number, l, length(number) + 1) for l in label], length(number)
end

function cluster(smld::SMLMData.BasicSMLD, cfg::VoronoiConfig)
    t0 = time_ns()
    # Non-mutating semantics: deep-copy emitters so cluster labels go to a
    # fresh SMLD, not back onto the caller's input. See KB V9.
    smld = SMLMData.BasicSMLD(deepcopy(smld.emitters), smld.camera,
                              smld.n_frames, smld.n_datasets, smld.metadata)
    n_in = length(smld.emitters)
    cfg.rule in (:cell, :sr_tesseler) ||
        throw(ArgumentError("VoronoiConfig.rule must be :cell or :sr_tesseler (got :$(cfg.rule))"))
    cfg.density_factor > 0 ||
        throw(ArgumentError("VoronoiConfig.density_factor must be > 0 (got $(cfg.density_factor))"))
    cfg.min_points >= 1 ||
        throw(ArgumentError("VoronoiConfig.min_points must be ≥ 1 (got $(cfg.min_points))"))
    cfg.use_3d &&
        throw(ArgumentError(
            "VoronoiConfig does not support use_3d=true. " *
            "3D Voronoi tessellation is not implemented by DelaunayTriangulation.jl; " *
            "use DBSCANConfig or HierarchicalConfig with use_3d=true for 3D data."))

    groups = _group_by_dataset(smld, cfg.per_dataset)

    cluster_sizes = Int[]
    n_clustered = 0

    for idxs in groups
        n = length(idxs)
        if n < 3
            # Tessellation requires ≥3 non-collinear points; tag all as noise.
            @inbounds for i in idxs
                smld.emitters[i].id = 0
            end
            continue
        end

        sub = view(smld.emitters, idxs)
        pts = [(sub[j].x, sub[j].y) for j in 1:n]  # μm
        # Coordinates first (finite, in range), so (NaN, NaN) twice is not called a
        # duplicate.
        _check_coords((Float64(p[1]) for p in pts), (Float64(p[2]) for p in pts))

        # Exactly coincident generators have no Voronoi cell between them.
        _has_coincident(pts) &&
            throw(ArgumentError(
                "VoronoiConfig: group of $n points contains duplicate (x,y) " *
                "coordinates; deduplicate input localizations before calling cluster()."))

        # Cell areas clipped to the convex hull, each computed directly
        # (_voronoi_cell_areas), the pairs of neighboring cells, and the triangulation.
        areas, edges, tri = _voronoi_cell_areas(pts)
        raw_labels, k_raw = cfg.rule === :cell ?
            _cell_labels(areas, edges, cfg.density_factor) :
            _sr_tesseler_labels(pts, areas, tri, cfg.density_factor)

        # Tally raw component sizes, drop those below min_points, compact relabel.
        raw_counts = zeros(Int, k_raw)
        @inbounds for l in raw_labels
            l > 0 && (raw_counts[l] += 1)
        end
        label_map, added = _compact_relabel!(cluster_sizes, raw_counts, cfg.min_points)
        n_clustered += added

        # Write final labels (local to group per V3).
        @inbounds for (j, i) in pairs(idxs)
            rl = raw_labels[j]
            smld.emitters[i].id = rl > 0 ? label_map[rl] : 0
        end
    end

    n_clusters = length(cluster_sizes)
    n_noise = n_in - n_clustered
    smld_out = _build_output(smld, cfg.remove_unclustered)

    info = ClusterInfo(
        n_in,
        n_clustered,
        n_noise,
        n_clusters,
        cluster_sizes,
        :voronoi,
        (time_ns() - t0) / 1e9,
    )
    return smld_out, info
end
