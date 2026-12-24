# Size, shape and spacing statistics of outlined clusters.
#
# `boundary_statistics` computes them for every cluster of a `ClusterBoundaryInfo`: area and
# perimeter of three outlines (at the `shrink` of `boundary_clusters`, the convex hull, and
# the tightest one), shape descriptors made from those, point counts and densities, and
# distances within and between clusters.
#
# Reference for the shape descriptors:
# Wooten ZT, Yu C, Court LE, Peterson CB. "Predictive modeling using shape
# statistics for interpretable and robust quality assurance of automated
# contours in radiation treatment planning." PMCID: PMC10091357,
# NIHMSID: NIHMS1888738, PMID: 36540994.
# https://pmc.ncbi.nlm.nih.gov/articles/PMC10091357/

# Area and perimeter of a closed ring; NaN without three distinct vertices.
function _area_perimeter(ring::Vector{NTuple{2,Float64}})
    length(ring) < 4 && return (NaN, NaN)
    return (abs(_shoelace(ring[1:(end - 1)])),
            sum(hypot(b[1] - a[1], b[2] - a[2]) for (a, b) in zip(ring, ring[2:end])))
end

# Distance from each point to its nearest neighbor; empty for fewer than two points.
function _nn_within(points::Vector{NTuple{2,Float64}})
    n = length(points)
    n < 2 && return Float64[]
    X = collect(reinterpret(reshape, Float64, points))
    _, dists = NearestNeighbors.knn(_kdtree(X), X, 2)      # the point itself, at 0, and its neighbor
    return Float64[maximum(d) for d in dists]
end

# Shortest distance between two convex rings (closed; one or two places are allowed),
# 0 when they overlap.
function _hull_distance(A::Vector{NTuple{2,Float64}}, B::Vector{NTuple{2,Float64}})
    any(p -> _point_in_polygon(p..., B), A) && return 0.0
    any(p -> _point_in_polygon(p..., A), B) && return 0.0
    turn(a, b, c) = sign(AdaptivePredicates.orient2(a, b, c))
    best = Inf
    for i in 1:max(1, length(A) - 1), j in 1:max(1, length(B) - 1)
        a, b = A[i], A[min(i + 1, end)]
        c, d = B[j], B[min(j + 1, end)]
        turn(a, b, c) * turn(a, b, d) < 0 && turn(c, d, a) * turn(c, d, b) < 0 && return 0.0
        best = min(best, EdgeClassify._dist_point_seg(a..., c, d), EdgeClassify._dist_point_seg(b..., c, d),
                   EdgeClassify._dist_point_seg(c..., a, b), EdgeClassify._dist_point_seg(d..., a, b))
    end
    return best
end

# For each cluster, the distances from its center to the nearest other center and from its
# hull to the nearest other hull, among the clusters of the same group (dataset). NaN
# without another cluster.
function _nearest_cluster(center::Vector{NTuple{2,Float64}}, hulls, group)
    n = length(center)
    reach = [isempty(h) ? NaN : maximum(p -> hypot((p .- c)...), h) for (h, c) in zip(hulls, center)]
    c2c = fill(NaN, n); e2e = fill(NaN, n)
    for j in 1:n
        near_c = near_e = Inf
        for k in 1:n
            (k == j || group[k] != group[j] || isempty(hulls[j]) || isempty(hulls[k])) && continue
            d = hypot((center[j] .- center[k])...)
            near_c = min(near_c, d)
            # No two points of the hulls are closer than d less both reaches.
            d - reach[j] - reach[k] < near_e && (near_e = min(near_e, _hull_distance(hulls[j], hulls[k])))
        end
        isfinite(near_c) && (c2c[j] = near_c; e2e[j] = near_e)
    end
    return c2c, e2e
end

# ---------------------------------------------------------------------------
# ClusterBoundaryStatisticsInfo
# ---------------------------------------------------------------------------

"""
    ClusterBoundaryStatisticsInfo

Result returned as the second element of [`boundary_statistics`](@ref).

Every field below is a `Vector` in the same order as `cluster_keys` (one
entry per cluster), except `min_c2c_dist`, `min_e2e_dist`, and `elapsed_s`,
which are single numbers.

# Identity
- `n_clusters::Int`: number of clusters for which statistics were computed.
- `cluster_keys::Vector{Tuple{Int,Int}}`: sorted `(dataset, cluster_id)` key
  for each entry — identical ordering to the `ClusterBoundaryInfo` input.

# Outlines
Closed rings of indices into the cluster's own points, in the order they have in the SMLD:
- `indices::Vector{Vector{Int}}`: the outline at `binfo.shrink`.
- `indicesConvex::Vector{Vector{Int}}`: the convex hull (`shrink = 0`).
- `indicesTight::Vector{Vector{Int}}`: the tightest outline (`shrink = 1`).

# Area / perimeter (μm² / μm)
- `area`, `perimeter`: of the outlines in `binfo`.
- `areaConvex`, `perimeterConvex`: of the convex hull.
- `areaTight`, `perimeterTight`: of the tightest outline.
`NaN` for points on one line or in one place. An outline runs through the outermost points,
so its area is below that of the region the points fill: for points spread evenly over a
disc, the hull has 90% of the area with 200 points and 97% with 1000.

# Shape descriptors (dimensionless)
- `equiv_radius = sqrt(area / π)`, the radius of a disc of that area (µm).
- `compactness = 4π·area / perimeter²` (1 for a circle, 0 for a line segment).
- `circularity = 4π·areaTight / perimeterConvex²` (1 for a circle; relatively
  insensitive to irregular boundaries).
- `convexity = perimeterConvex / perimeterTight` (1 for a convex cluster, below 1 for an
  irregular outline).
- `solidity = areaTight / areaConvex` (1 for a convex cluster, below 1 for an irregular
  outline; voids inside the cluster are not subtracted).
All four are at most 1.

# Point counts and spacing
- `center::Vector{Tuple{Float64,Float64}}`: (x, y) centroid of each cluster's
  member points, μm.
- `n_pts_per_cluster::Vector{Int}`: number of member points per cluster.
- `n_pts_per_area::Vector{Float64}`: `n_pts_per_cluster / area` (µm⁻²).
- `sigma_actual::Vector{Float64}`: standard deviation of the member positions about
  `center`, per axis: `sqrt((var(x) + var(y)) / 2)`, which is σ for a Gaussian cluster
  (µm). `NaN` for one point.
- `cluster_width::Vector{Float64}`: largest distance between two members (µm).
- `nn_within_clusters::Vector{Vector{Float64}}`: nearest same-cluster-neighbor
  distance for each member point (length == `n_pts_per_cluster[j]`); empty
  for clusters with < 2 points.

# Inter-cluster distances (μm)
- `min_c2c_dists::Vector{Float64}`: for each cluster, the distance from its center to the
  nearest other center.
- `min_e2e_dists::Vector{Float64}`: for each cluster, the shortest distance from its convex
  hull to another one, 0 when they overlap.
- `min_c2c_dist::Float64`, `min_e2e_dist::Float64`: the smallest of each.
With `binfo.per_dataset = true` only clusters of the same dataset are compared. `NaN`
without another cluster.

# Dataset-level summary
- `n_locs_in::Int`, `n_clustered::Int`, `n_noise::Int`: all, clustered and noise emitters
  in the SMLD.
- `algorithm::Symbol`: the `algorithm` keyword (`:unknown` if omitted).
- `shrink::Float64`: `binfo.shrink`.

- `elapsed_s::Float64`: wall-clock time in seconds.

# Accessing statistics
```julia
# By sorted position (1-indexed):
j = 2
println("Area = ", sinfo.area[j], " μm², compactness = ", sinfo.compactness[j])

# By (dataset, cluster_id) key:
j = findfirst(==((1, 3)), sinfo.cluster_keys)
println("Area = ", sinfo.area[j])
```

See also: [`boundary_statistics`](@ref), [`ClusterBoundaryInfo`](@ref).
"""
struct ClusterBoundaryStatisticsInfo <: SMLMData.AbstractSMLMInfo
    n_clusters::Int
    cluster_keys::Vector{Tuple{Int,Int}}
    area::Vector{Float64}
    perimeter::Vector{Float64}
    indices::Vector{Vector{Int}}
    indicesConvex::Vector{Vector{Int}}
    indicesTight::Vector{Vector{Int}}
    areaConvex::Vector{Float64}
    areaTight::Vector{Float64}
    perimeterConvex::Vector{Float64}
    perimeterTight::Vector{Float64}
    center::Vector{Tuple{Float64,Float64}}
    equiv_radius::Vector{Float64}
    compactness::Vector{Float64}
    circularity::Vector{Float64}
    convexity::Vector{Float64}
    solidity::Vector{Float64}
    n_pts_per_cluster::Vector{Int}
    n_pts_per_area::Vector{Float64}
    sigma_actual::Vector{Float64}
    cluster_width::Vector{Float64}
    min_c2c_dists::Vector{Float64}
    min_e2e_dists::Vector{Float64}
    min_c2c_dist::Float64
    min_e2e_dist::Float64
    nn_within_clusters::Vector{Vector{Float64}}
    n_locs_in::Int
    n_clustered::Int
    n_noise::Int
    algorithm::Symbol
    shrink::Float64
    elapsed_s::Float64
end

function Base.show(io::IO, info::ClusterBoundaryStatisticsInfo)
    print(io, "ClusterBoundaryStatisticsInfo(",
          info.n_clusters, " clusters, ",
          round(info.elapsed_s * 1e3, digits = 1), " ms)")
end

"""
    boundary_statistics(smld, binfo::ClusterBoundaryInfo; algorithm = :unknown)
        -> (smld, ClusterBoundaryStatisticsInfo)

Size, shape and spacing statistics of every cluster outlined in `binfo`; see
[`ClusterBoundaryStatisticsInfo`](@ref).

`smld` is the labeled SMLD that `binfo` was made from ([`boundary_clusters`](@ref)). It is not
changed, and the same object is returned. `ArgumentError` when its clusters do not have the
outlines in `binfo`, for example after clustering again with other settings. `algorithm` is recorded in the result, typically `info.algorithm` of the `cluster`
call.

# Example
```julia
(smld_out, info) = cluster(smld, DBSCANConfig(eps_nm = 50.0, min_points = 5))
(_, binfo) = boundary_clusters(smld_out, BoundaryClustersConfig())
(_, sinfo) = boundary_statistics(smld_out, binfo; algorithm = info.algorithm)
sinfo.area          # µm², one value per cluster
sinfo.compactness
```
"""
function boundary_statistics(smld::SMLMData.BasicSMLD, binfo::ClusterBoundaryInfo;
                             algorithm::Symbol = :unknown)
    t0 = time_ns()
    groups = _group_emitter_indices(smld.emitters, binfo.per_dataset)
    keys_ = binfo.cluster_keys
    other_smld() = throw(ArgumentError(
        "boundary_statistics: the clusters of the SMLD do not have the outlines in binfo; pass " *
        "the SMLD that boundary_clusters was given."))
    (length(groups) == length(keys_) && all(in(keys(groups)), keys_)) || other_smld()
    points = [NTuple{2,Float64}[(e.x, e.y) for e in view(smld.emitters, groups[key])] for key in keys_]
    outline(P, shrink) = boundary_cluster(first.(P), last.(P); shrink = shrink)
    indices = [outline(P, binfo.shrink) for P in points]
    rings = [P[ring] for (P, ring) in zip(points, indices)]
    all(first.(rings[j]) == binfo.boundaries_x[j] && last.(rings[j]) == binfo.boundaries_y[j]
        for j in eachindex(rings)) || other_smld()
    indicesConvex = [outline(P, 0) for P in points]
    indicesTight = [outline(P, 1) for P in points]
    hulls = [P[ring] for (P, ring) in zip(points, indicesConvex)]

    ap = _area_perimeter.(rings)
    ap_convex = _area_perimeter.(hulls)
    ap_tight = [_area_perimeter(P[ring]) for (P, ring) in zip(points, indicesTight)]
    area, perimeter = first.(ap), last.(ap)
    areaConvex, perimeterConvex = first.(ap_convex), last.(ap_convex)
    areaTight, perimeterTight = first.(ap_tight), last.(ap_tight)

    center = NTuple{2,Float64}[(mean(first, P), mean(last, P)) for P in points]
    n_pts = length.(points)
    # The two farthest points of a cluster are corners of its hull.
    width = Float64[maximum(hypot((p .- q)...) for p in h, q in h) for h in hulls]
    min_c2c_dists, min_e2e_dists = _nearest_cluster(center, hulls, first.(keys_))
    smallest(v) = minimum(filter(!isnan, v); init = Inf) |> m -> isfinite(m) ? m : NaN

    info = ClusterBoundaryStatisticsInfo(
        length(keys_), keys_, area, perimeter, indices, indicesConvex, indicesTight,
        areaConvex, areaTight, perimeterConvex, perimeterTight,
        center,
        sqrt.(area ./ π),
        4π .* area ./ perimeter .^ 2,
        4π .* areaTight ./ perimeterConvex .^ 2,
        perimeterConvex ./ perimeterTight,
        areaTight ./ areaConvex,
        n_pts,
        n_pts ./ area,
        Float64[sqrt((var(first.(P)) + var(last.(P))) / 2) for P in points],
        width,
        min_c2c_dists, min_e2e_dists, smallest(min_c2c_dists), smallest(min_e2e_dists),
        _nn_within.(points),
        length(smld.emitters), sum(n_pts; init = 0), count(e -> e.id == 0, smld.emitters),
        algorithm, binfo.shrink, (time_ns() - t0) / 1e9,
    )
    return smld, info
end
