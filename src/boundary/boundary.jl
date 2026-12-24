# Cluster outlines: an alpha-shape boundary for each labeled 2D cluster.
#
# `boundary_cluster` returns the outline of one 2D point cloud, like MATLAB's
# `boundary(x, y, shrink)`. The Delaunay triangles of the points are kept up to a
# circumradius set by `shrink`, between two ends:
#
#   shrink = 0  →  every triangle: the convex hull
#   shrink = 1  →  the smallest radius at which the kept triangles still form one piece
#                  that reaches every point (MATLAB's "one-region" critical alpha)
#
# so the outline always holds the whole cluster. `boundary_clusters` applies it to every
# cluster of a labeled SMLD.
#
# Triangulation, circumradius and ring tracing are EdgeClassify's.
#
# Reference: Edelsbrunner, Kirkpatrick, Seidel, "On the shape of a set of points in the
# plane," IEEE Trans. Inform. Theory 29(4), 1983.

# The corners of the convex hull, counterclockwise from the smallest point (x, then y), as
# indices into P. Two for points on one line, none for a single place.
function _convex_hull(P::Vector{NTuple{2,Float64}})
    order = unique(i -> P[i], sortperm(P))
    function chain(idx)
        h = Int[]
        for i in idx
            while length(h) >= 2 && AdaptivePredicates.orient2(P[h[end - 1]], P[h[end]], P[i]) <= 0
                pop!(h)
            end
            push!(h, i)
        end
        return h[1:(end - 1)]
    end
    return [chain(order); chain(reverse(order))]
end

# The triangles of circumradius at most r that hang together through shared sides, if they
# reach all n_places distinct points; else none. `touching` lists the pairs of triangles
# that share a side. A set that reaches every point has at least n_places − 2 triangles and
# any other set fewer, so the largest is the one to test.
function _one_piece(triangles, radius, touching, r, n_places)
    parent = collect(eachindex(triangles)); sizes = ones(Int, length(triangles))
    for (s, t) in touching
        radius[s] <= r && radius[t] <= r && _uf_union!(parent, sizes, s, t)
    end
    kept = findall(<=(r), radius)
    root = [_uf_find(parent, t) for t in kept]
    main = argmax(t -> sizes[t], root)
    piece = triangles[kept[root .== main]]
    return length(Set(v for t in piece for v in t)) == n_places ? piece : empty(piece)
end

"""
    boundary_cluster(x, y; shrink = 0.5) -> Vector{Int}

Outline of a 2D point cloud, like MATLAB's `boundary(x, y, shrink)`.

# Arguments
- `x`, `y`: coordinates, of equal length and in one unit. They must be finite.
- `shrink`: how closely the outline follows the points, from 0 to 1.
  - `0`: the convex hull.
  - `1`: the tightest alpha shape that is one piece and holds every point.
  - between: the alpha radius moves through the triangle radii between those two ends.

# Returns
Indices into `x` and `y` around the outline, counterclockwise and closed
(`result[1] == result[end]`), starting from the point with the smallest `x` (then `y`).
Every point lies inside or on the outline, and no vertex is visited twice. Voids inside the
cluster are not cut out. The outline does not depend on the order of the points.

Points without an outline: `[i, j, i]` for points on one line (`i` and `j` are its ends),
`[i]` for a single place, and `Int[]` for no points.

# Algorithm
1. Delaunay triangulation of the distinct points, and the circumradius of each triangle.
2. The smallest radius `r₁` at which the triangles up to `r₁` form one piece, joined
   through shared sides, that reaches every point.
3. The alpha radius is the `1 − shrink` quantile of the triangle radii from `r₁` up.
4. The outer ring of that piece.

# Example
```julia
x = randn(500); y = randn(500)
k = boundary_cluster(x, y; shrink = 0.5)
# x[k], y[k] trace the outline
```

See also: [`boundary_clusters`](@ref), [`BoundaryClustersConfig`](@ref).
"""
function boundary_cluster(x::AbstractVector{<:Real}, y::AbstractVector{<:Real}; shrink::Real = 0.5)
    n = length(x)
    n == length(y) || throw(ArgumentError(
        "boundary_cluster: x and y must have the same length (got $n and $(length(y)))."))
    0 <= shrink <= 1 ||
        throw(ArgumentError("boundary_cluster: shrink must be in [0, 1] (got $shrink)."))
    n == 0 && return Int[]
    X = Matrix{Float64}(undef, 2, n)
    X[1, :] = x; X[2, :] = y
    _check_coords(X)
    points = [(X[1, i] + 0.0, X[2, i] + 0.0) for i in 1:n]       # one zero, not -0.0 and 0.0

    hull = _convex_hull(points)
    isempty(hull) && return [argmin(points)]
    closed(ring) = [ring; ring[1]]
    triangles = shrink == 0 ? NTuple{3,Int}[] : EdgeClassify._delaunay_triangles(X)
    isempty(triangles) && return closed(hull)

    radius = [EdgeClassify._circumradius(points[a], points[b], points[c]) for (a, b, c) in triangles]
    first_with = Dict{Tuple{Int,Int},Int}()
    touching = Tuple{Int,Int}[]
    for (t, (a, b, c)) in pairs(triangles), side in (minmax(a, b), minmax(b, c), minmax(c, a))
        s = get!(first_with, side, t)
        s == t || push!(touching, (s, t))
    end
    # Points on one circle (a grid) give equal radii up to rounding: they go together.
    piece(r) = _one_piece(triangles, radius, touching, r * (1 + 1e-12), length(Set(points)))

    radii = sort(radius)
    m = length(radii)
    # Every point can be reached only through triangles too thin to compute when the
    # points almost lie on a line: the hull is the outline then.
    isempty(piece(radii[m])) && return closed(hull)
    lo, hi = 1, m                       # the first radius that keeps one piece is in lo:hi
    while lo < hi
        mid = (lo + hi) ÷ 2
        isempty(piece(radii[mid])) ? (lo = mid + 1) : (hi = mid)
    end
    alpha = radii[lo - 1 + max(1, ceil(Int, (1 - shrink) * (m - lo + 1)))]
    rings = EdgeClassify._trace_boundary_loops(piece(alpha), points)
    outer = argmax(ring -> _shoelace(points[ring]), rings)
    return closed(circshift(outer, 1 - argmin(points[outer])))
end

"""
    BoundaryClustersConfig(; shrink = 0.5, per_dataset = true)

Configuration for [`boundary_clusters`](@ref).

# Fields
- `shrink::Float64 = 0.5`: how closely the outlines follow the points; see
  [`boundary_cluster`](@ref).
- `per_dataset::Bool = true`: whether cluster ids restart in each dataset, so that
  `(dataset, id)` names a cluster. Use the value the `cluster` call had (its default is
  also `true`): with `false`, clusters of different datasets that share an id are outlined
  as one, and with `true`, a cluster found across pooled datasets is split.
"""
Base.@kwdef struct BoundaryClustersConfig <: SMLMData.AbstractSMLMConfig
    shrink::Float64 = 0.5
    per_dataset::Bool = true
end

"""
    ClusterBoundaryInfo

Second return value of [`boundary_clusters`](@ref).

# Fields
- `n_clusters::Int`: number of clusters.
- `cluster_keys::Vector{Tuple{Int,Int}}`: sorted `(dataset, id)` of each cluster; the
  first entry is 1 for every cluster when `per_dataset = false`.
- `boundaries_x`, `boundaries_y::Vector{Vector{Float64}}`: the outline of each cluster (µm),
  closed and counterclockwise, in the order of `cluster_keys`. Fewer than 4 entries mean
  that the cluster has no outline: its points lie on one line or in one place.
- `shrink::Float64`, `per_dataset::Bool`: the settings used.
- `elapsed_s::Float64`: wall-clock time in seconds.

```julia
j = findfirst(==((1, 2)), binfo.cluster_keys)      # cluster 2 of dataset 1
lines(binfo.boundaries_x[j], binfo.boundaries_y[j])
```
"""
struct ClusterBoundaryInfo <: SMLMData.AbstractSMLMInfo
    n_clusters::Int
    cluster_keys::Vector{Tuple{Int,Int}}
    boundaries_x::Vector{Vector{Float64}}
    boundaries_y::Vector{Vector{Float64}}
    shrink::Float64
    per_dataset::Bool
    elapsed_s::Float64
end

function Base.show(io::IO, info::ClusterBoundaryInfo)
    print(io, "ClusterBoundaryInfo(",
          info.n_clusters, " clusters, shrink=", info.shrink, ", ",
          round(info.elapsed_s * 1e3, digits = 1), " ms)")
end

# The emitters of each cluster, by its key (noise left out).
function _group_emitter_indices(emitters, per_dataset::Bool)
    groups = Dict{Tuple{Int,Int},Vector{Int}}()
    for (i, e) in pairs(emitters)
        e.id == 0 && continue
        push!(get!(Vector{Int}, groups, (per_dataset ? e.dataset : 1, e.id)), i)
    end
    return groups
end

"""
    boundary_clusters(smld, cfg::BoundaryClustersConfig) -> (smld, ClusterBoundaryInfo)

Outline every cluster of a labeled SMLD with [`boundary_cluster`](@ref).

`smld` carries the labels in `emitter.id` (`0` = noise), as [`cluster`](@ref) returns it. It
is not changed, and the same object is returned, as from [`cluster_statistics`](@ref).
Outlines are in x and y; z is not used.

# Example
```julia
(smld_out, _) = cluster(smld, DBSCANConfig(eps_nm = 50.0, min_points = 10))
(_, binfo) = boundary_clusters(smld_out, BoundaryClustersConfig(shrink = 0.5))
```

See also: [`boundary_statistics`](@ref), [`plot_clusters`](@ref).
"""
function boundary_clusters(smld::SMLMData.BasicSMLD, cfg::BoundaryClustersConfig)
    t0 = time_ns()
    0 <= cfg.shrink <= 1 || throw(ArgumentError(
        "BoundaryClustersConfig.shrink must be in [0, 1] (got $(cfg.shrink))."))
    groups = _group_emitter_indices(smld.emitters, cfg.per_dataset)
    cluster_keys = sort!(collect(keys(groups)))
    boundaries_x = Vector{Float64}[]
    boundaries_y = Vector{Float64}[]
    for key in cluster_keys
        members = view(smld.emitters, groups[key])
        x = Float64[e.x for e in members]; y = Float64[e.y for e in members]
        ring = boundary_cluster(x, y; shrink = cfg.shrink)
        push!(boundaries_x, x[ring]); push!(boundaries_y, y[ring])
    end
    return smld, ClusterBoundaryInfo(length(cluster_keys), cluster_keys, boundaries_x, boundaries_y,
                                     cfg.shrink, cfg.per_dataset, (time_ns() - t0) / 1e9)
end
