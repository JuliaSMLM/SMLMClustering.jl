# Shared internal helpers — coordinate extraction, distance computation,
# dataset grouping, cluster-label compaction, and output SMLD construction.
# Loaded before backend files; all functions are package-private (underscore prefix).

# Build a d×n coordinate matrix in microns from a vector of emitters.
# d = 2 when use_3d=false; d = 3 when use_3d=true (requires :z property).
# Every backend reads its coordinates here, and they are checked here
# (_check_coords, below).
function _coords_matrix(emitters::AbstractVector{<:SMLMData.AbstractEmitter}, use_3d::Bool)
    n = length(emitters)
    if use_3d
        isempty(emitters) || hasproperty(first(emitters), :z) ||
            error("use_3d=true requires 3D emitters (e.g. Emitter3DFit); got $(eltype(emitters)).")
        X = Matrix{Float64}(undef, 3, n)
        @inbounds for i in 1:n
            e = emitters[i]
            X[1, i] = e.x
            X[2, i] = e.y
            X[3, i] = e.z
        end
    else
        X = Matrix{Float64}(undef, 2, n)
        @inbounds for i in 1:n
            e = emitters[i]
            X[1, i] = e.x
            X[2, i] = e.y
        end
    end
    return _check_coords(X)
end

# Whether the half-range of v is at most 1e150, decided exactly: halves first (no
# overflow), and exact rational arithmetic when the rounded half-range lands on the
# bound itself.
function _halfrange_ok(v)
    lo, hi = extrema(v)
    d = hi / 2 - lo / 2
    R(x) = Rational{BigInt}(x)
    return d < 1e150 || (d == 1e150 && R(hi) - R(lo) <= 2 * R(1e150))
end

# The coordinates every neighbor search accepts: finite, and at most 1e150 from the
# middle of their range on each axis, so no squared distance overflows. Otherwise
# NearestNeighbors has no answer: for an Inf coordinate on Julia 1.10 it returns
# invalid neighbor indices (the kNN graph of MRFDensityClusterConfig wrote through
# them, crashing Julia), and when a squared distance overflows it leaves neighbor
# slots unfilled. The matrix form (one row per axis) returns X; the second form takes
# one iterable of Float64 values per axis. Neither copies the coordinates (a few
# bytes may be allocated, more in the exact check at the bound itself).
_coords_ok(v) = isempty(v) || (all(isfinite, v) && _halfrange_ok(v))
_coords_error() = ArgumentError(
    "coordinates must be finite and at most 1e150 from the middle of their range on " *
    "each axis; remove localizations with a NaN, Inf or far-outlying coordinate first.")
function _check_coords(X::AbstractMatrix{Float64})
    all(k -> _coords_ok(view(X, k, :)), axes(X, 1)) || throw(_coords_error())
    return X
end
function _check_coords(axes_values...)
    all(_coords_ok, axes_values) || throw(_coords_error())
    return nothing
end

# Every KD-tree in the package is built here, from checked coordinates.
_kdtree(X::AbstractMatrix{Float64}) = NearestNeighbors.KDTree(_check_coords(X))

# Every nearest-neighbor search in the package is made here: the k points of the tree
# nearest to x (one point, or a matrix with a point per column), nearest first, as indices
# and distances. With `skip`, points j for which skip(j) is true are left out.
# NearestNeighbors 0.4 sorts when asked and takes `skip` as an argument; version 1 always
# sorts and has a FilteredTree instead.
if pkgversion(NearestNeighbors) < v"1"
    _knn(tree, x, k) = NearestNeighbors.knn(tree, x, k, true)
    _knn(skip, tree, x, k) = NearestNeighbors.knn(tree, x, k, true, skip)
else
    _knn(tree, x, k) = NearestNeighbors.knn(tree, x, k)
    _knn(skip, tree, x, k) = NearestNeighbors.knn(NearestNeighbors.FilteredTree(!skip, tree), x, k)
end

# Symmetric n×n pairwise Euclidean distance matrix from a d×n column-major matrix.
# Summed from coordinate differences: Distances.pairwise computes |a|² + |b|² − 2a·b,
# which loses a short distance between points far from zero.
function _pairwise_distances(X::Matrix{Float64})
    n = size(X, 2)
    D = zeros(n, n)
    for j in 1:n, i in 1:(j - 1)
        D[i, j] = D[j, i] = sqrt(sum(abs2(X[k, i] - X[k, j]) for k in axes(X, 1)))
    end
    return D
end

# Group emitter indices by dataset: group d holds dataset d, for every d in 1:n_datasets (the
# numbers SMLMData gives them), and
# is empty when the dataset has no emitters, so that a vector with one entry per group can be
# read by dataset number. When per_dataset=false, returns a single all-indices group so
# downstream code can always iterate `for idxs in groups`.
function _group_by_dataset(smld::SMLMData.BasicSMLD, per_dataset::Bool)
    n = length(smld.emitters)
    per_dataset || return [collect(1:n)]
    buckets = Dict{Int,Vector{Int}}(d => Int[] for d in 1:smld.n_datasets)
    @inbounds for (i, e) in pairs(smld.emitters)
        push!(get!(() -> Int[], buckets, e.dataset), i)
    end
    [buckets[k] for k in sort!(collect(keys(buckets)))]
end

# Given raw component sizes indexed by 1..k_raw, produce a compact label map
# (raw → final id, or 0 for below-threshold components), push kept sizes onto
# `cluster_sizes`, and return (label_map, n_added). The label_map is local to
# the current group so per-dataset namespaces stay separate (V3).
function _compact_relabel!(cluster_sizes::Vector{Int},
                           raw_counts::Vector{Int},
                           min_points::Int)
    k_raw = length(raw_counts)
    label_map = zeros(Int, k_raw)
    k_local = 0
    added = 0
    @inbounds for (orig, cnt) in enumerate(raw_counts)
        if cnt >= min_points
            k_local += 1
            label_map[orig] = k_local
            push!(cluster_sizes, cnt)
            added += cnt
        end
    end
    label_map, added
end

# Build the output SMLD, honoring `remove_unclustered` by dropping emitters
# with `id == 0`. Camera, frame/dataset counts, and metadata are preserved
# from the input SMLD; the metadata Dict is the output's own.
function _build_output(smld::SMLMData.BasicSMLD, remove_unclustered::Bool)
    out_emitters = remove_unclustered ?
        [e for e in smld.emitters if e.id != 0] :
        smld.emitters
    SMLMData.BasicSMLD(out_emitters, smld.camera, smld.n_frames,
                       smld.n_datasets, copy(smld.metadata))
end

# Per-emitter Voronoi cell areas (μm²) for a vector of 2D emitters.
# Returns `(areas, edges)`, the first two results of _voronoi_cell_areas: a Vector{Float64}
# of length n in the same order as `emitters`, and the pairs whose clipped cells share a side.
#
# Behavior:
# - n < 3: returns `(fill(NaN, n), nothing)` — no tessellation possible.
# - coordinates not finite or out of range (_check_coords): `ArgumentError`, checked
#   first, so two failed fits at (NaN, NaN) are not reported as duplicates.
# - duplicate (x,y): raises `ArgumentError` before triangulation (mirrors
#   `VoronoiConfig`'s guard: coincident generators have no cell between them).
# - points on or near one line, or coordinates out of range: `ArgumentError` from
#   `_voronoi_cell_areas` (below).
# - 3D not supported here; this helper is 2D-only (DelaunayTriangulation.jl
#   limitation, V7). Callers must validate `use_3d == false` upstream.
#
# Cells are clipped to the convex hull (_voronoi_cell_areas) so every generator
# has a finite area; hull cells are smaller than their infinite-plane area (V8
# boundary-handling caveat).
function _voronoi_areas(emitters::AbstractVector{<:SMLMData.AbstractEmitter})
    n = length(emitters)
    if n < 3
        return (fill(NaN, n), nothing)
    end
    pts = [(emitters[j].x, emitters[j].y) for j in 1:n]  # μm
    _check_coords((Float64(p[1]) for p in pts), (Float64(p[2]) for p in pts))  # before duplicates
    _has_coincident(pts) &&
        throw(ArgumentError(
            "Voronoi-density helper: group of $n points contains duplicate " *
            "(x,y) coordinates; deduplicate input localizations before " *
            "calling this backend."))
    return _voronoi_cell_areas(pts)[1:2]
end

# True when two of the points coincide as the Float64 values the cells are computed
# from. Coordinates compare as numbers, so 0.0 and -0.0 are the same coordinate
# (`unique` alone, which uses isequal, keeps both). NaN is not a valid coordinate.
_has_coincident(pts) =
    length(unique(p -> (Float64(p[1]) + 0.0, Float64(p[2]) + 0.0), pts)) < length(pts)

# Clipped Voronoi cell areas (μm²) of distinct 2D points, the pairs of points whose
# clipped cells share a side, as sorted edges (i, j), i < j, and the Delaunay
# triangulation they come from (its coordinates are shifted and scaled, see below).
#
# The pairs are the Delaunay edges without those whose shared side lies outside the
# convex hull. Along a straight border of the data (the edge of a field of view) the
# triangulation has long thin triangles that join points micrometers apart; their cells
# meet only outside the hull, and as neighbors they merged separate clusters. Cells that
# meet in a single point (points on a grid) share no side.
#
# Each cell is computed directly (_clipped_cell_area!): the convex hull cut by the
# perpendicular bisector toward each Delaunay neighbor. The Delaunay neighbors are
# exactly the generators whose bisectors bound the cell, and DelaunayTriangulation
# finds them with exact predicates. Its own clipped tessellation (`voronoi(tri;
# clip = true)`) is not used, because it is not reliable (DelaunayTriangulation
# 1.7.0): for the four corners of an axis-aligned rectangle it leaves one cell out
# (so `get_area` threw `KeyError`) and halves two others; for points on a circle it
# can throw; small cells at a hull corner can get too little area or none; and each
# area was summed from absolute coordinates, so a small cell far from zero lost
# digits (a 1e-6 µm² cell 50 mm from zero came out 43% too large).
#
# Coordinates are promoted to Float64. Points whose bounding box lies far from zero,
# relative to its size, are shifted to center it on the origin (_exact_shift), which
# loses nothing, and then scaled by a power of two (below), which loses nothing
# either. The cells are cut in these coordinates, each cell's area is summed around
# the cell's own center when that shift is exact (_shoelace), so a small cell far
# from zero keeps its digits, and the area is scaled back. (In 0.4.3, 10 nm cells
# were wrong by about 1% at 1 cm from zero, and by up to 100% at 10 cm.)
#
# The triangulation needs more care. DelaunayTriangulation's predicates are exact,
# but it keeps a representative point inside the triangulation in rounded arithmetic
# and walks from it to place points outside the current hull, and it takes any first
# triangle with area at most sqrt(eps) (absolute) as flat and rotates its insertion
# order away from it. On groups that lie close to a line, from random insertion orders
# (0.4.3), it then missed edges (cells up to 80 times too large), threw, or did not
# finish, about half the time for noise-free lines. So it is given the shifted points
# scaled by a power of two so that the group's span (the longer side of its bounding
# box) is in [1, 2) (exact, and the same for every translation of the group), an
# insertion order that starts from the widest triangle it can find
# (_wide_start_order) with a local random number generator (results neither depend
# on nor advance the global one), and only groups whose widest triangle is clearly
# not flat: a group that lies on one line, or within about 1e-8 to 1e-7 of its span
# of one, has no cells worth the name and raises ArgumentError. Its final
# recomputation of a representative point is skipped
# (`recompute_representative_points = false`): nothing here uses that point, and on a
# long thin hull it took seconds. Exactly coincident points are rejected by the
# callers.
#
# Coordinates (converted to Float64 first) must be finite and at most 1e150 from the
# middle of the group's range on each axis, so every difference stays finite, and each
# nonzero coordinate at least 2^-200 once scaled, which is 2^-201 to 2^-200 of the span
# (the triangulation's predicates multiply four of them); anything else raises
# ArgumentError. Zeros are made +0.0, so the sign of a zero changes nothing.
#
# Limit: the cut points are rounded at the scale of the hull, so a cell w wide in a
# group of span L carries a relative area error of about 1e-16·L/w, up to a few
# times that: a few parts in 1e9 for a cell 1 nm wide in a field 1 cm across, and
# only cells far thinner than any real spacing of localizations come out wrong. The
# cost is O(n·h) for h hull corners: every cell starts from the hull.
function _voronoi_cell_areas(pts::AbstractVector)
    DT = DelaunayTriangulation
    xs = [Float64(p[1]) for p in pts]; ys = [Float64(p[2]) for p in pts]
    range_error() = ArgumentError(
        "Voronoi cells: coordinates must be finite, at most 1e150 from the middle of " *
        "the group's range on each axis, and either zero or not smaller than about " *
        "2^-200 of the group's span.")
    # Half the range of each axis at most 1e150, decided exactly (_halfrange_ok).
    (all(isfinite, xs) && all(isfinite, ys) && _halfrange_ok(xs) && _halfrange_ok(ys)) ||
        throw(range_error())
    cx = _exact_shift(xs); cy = _exact_shift(ys)
    local_pts = [(x - cx, y - cy) for (x, y) in zip(xs, ys)]
    xlo, xhi = extrema(first, local_pts); ylo, yhi = extrema(last, local_pts)
    # Scale by 2^-e with ldexp (2.0^-e overflows for a span below 2^-1023); exact, since an
    # accepted nonzero coordinate stays far above the subnormal range.
    e = exponent(max(xhi - xlo, yhi - ylo))
    Q = [(ldexp(x, -e) + 0.0, ldexp(y, -e) + 0.0) for (x, y) in local_pts]  # span in [1, 2)
    small_ok(v, q) = v == 0 || abs(q) >= 2.0^-200                # a nonzero v must not vanish
    all(m -> small_ok(local_pts[m][1], Q[m][1]) && small_ok(local_pts[m][2], Q[m][2]),
        eachindex(Q)) || throw(range_error())
    rng = Random.Xoshiro(0)
    order = _wide_start_order(Q, rng)
    abs(AdaptivePredicates.orient2(Q[order[1]], Q[order[2]], Q[order[3]])) / 2 <= 2 * sqrt(eps()) &&
        throw(ArgumentError(
            "Voronoi cells: the $(length(pts)) points of a group lie on a straight line, or " *
            "closer to one than about 1e-8 to 1e-7 of their span, so their cells cannot be computed."))
    tri = DT.triangulate(Q; insertion_order = order, rng = rng,
                         recompute_representative_points = false)
    # The cells are cut in the same scaled coordinates (scaling by a power of two is
    # exact) and each area is scaled back, so a group of any span in range keeps
    # its digits.
    hull = [(v, 0) for v in _hull_corners([Q[v] for v in DT.get_convex_hull_vertices(tri)[1:(end - 1)]])]
    a = _CellSide[]; b = _CellSide[]                                            # clip buffers
    # Areas are scaled back by dividing by s twice, not with ldexp, whose subnormal
    # results are not always correctly rounded; s is Inf for a span below 2^-1023,
    # whose areas round to 0.0 anyway.
    s = 2.0^(-e)
    areas = Vector{Float64}(undef, length(Q))
    edges = Tuple{Int,Int}[]
    for j in eachindex(Q)
        cell = _clipped_cell!(a, b, hull, Q, tri, j)
        areas[j] = abs(_shoelace([v[1] for v in cell])) / s / s
        for (i, (v, k)) in pairs(cell)                 # k: the point across the side from v
            w = cell[mod1(i + 1, length(cell))][1]
            # Longer than rounding (the span is 1 to 2), so the pairs do not depend on it.
            k > 0 && hypot(w[1] - v[1], w[2] - v[2]) > 1e-12 && push!(edges, minmax(j, k))
        end
    end
    return (areas, unique!(sort!(edges)), tri)
end

# An insertion order for DelaunayTriangulation that starts from a wide triangle: a
# base from two farthest-point passes (the point farthest from the lowest point,
# then the point farthest from that one), and the point farthest from the base's
# line (largest |orient2|); the rest follow, sorted by point and then shuffled by
# `rng`. Ties go to the smaller point (x, then y), so the whole order depends only on
# the set of points, not on the order they come in (on cocircular points, such as a
# grid, the order picks which valid diagonal the triangulation uses).
# DelaunayTriangulation builds its first triangle from the first three points; from
# a nearly flat one, its rounded representative point can fall outside (see
# _voronoi_cell_areas).
function _wide_start_order(P::Vector{NTuple{2,Float64}}, rng)
    n = length(P)
    d2(a, b) = (a[1] - b[1])^2 + (a[2] - b[2])^2
    farthest(f) = argmax(m -> (f(P[m]), -P[m][1], -P[m][2]), 1:n)
    i0 = argmin(m -> P[m], 1:n)
    j = farthest(v -> d2(v, P[i0]))
    i = farthest(v -> d2(v, P[j]))
    k = farthest(v -> abs(AdaptivePredicates.orient2(P[i], P[j], v)))
    rest = sort!([m for m in 1:n if m != i && m != j && m != k]; by = m -> P[m])
    return [i; j; k; rest[Random.randperm(rng, length(rest))]]
end

# The corners of a convex hull given with its vertices in order (the hull list
# repeats no vertex): each vertex that lies exactly on the line through its two
# neighbors is dropped (AdaptivePredicates.orient2). DelaunayTriangulation lists
# points on hull edges as hull vertices; the polygon is the same without them, and
# cutting it costs less.
function _hull_corners(ring::Vector{NTuple{2,Float64}})
    n = length(ring)
    turns(i) = AdaptivePredicates.orient2(ring[mod1(i - 1, n)], ring[i], ring[mod1(i + 1, n)]) != 0
    return [ring[i] for i in 1:n if turns(i)]
end

# The center of the coordinates' range when the range lies far from zero (its
# half-width below a third of the center's magnitude), else 0. Then every x is
# within a factor 2 of the center, so x − center is exact (Sterbenz's lemma): the
# shift loses nothing and keeps distinct points distinct.
function _exact_shift(v)
    lo, hi = extrema(v)
    c = lo / 2 + hi / 2                    # halves first: no overflow near floatmax
    return hi / 2 - lo / 2 < abs(c) / 3 ? c : 0.0
end

# A corner of a cell, and the point whose bisector the side from it to the next corner
# lies on (0 for a side of the hull).
const _CellSide = Tuple{NTuple{2,Float64},Int}

# The Voronoi cell of pts[j] clipped to the convex hull: the hull polygon cut by the
# bisector toward each Delaunay neighbor of j in `tri`. The hull is only read; the cuts
# alternate between the two buffers `a` and `b`, one of which is returned.
function _clipped_cell!(a::Vector{_CellSide}, b::Vector{_CellSide}, hull::Vector{_CellSide},
                        pts::Vector{NTuple{2,Float64}}, tri, j::Int)
    DT = DelaunayTriangulation
    p = pts[j]
    poly = hull
    for k in DT.get_neighbours(tri, j)
        DT.is_ghost_vertex(k) && continue
        out = poly === a ? b : a
        _clip_to_bisector!(out, poly, p, pts[k], k)
        poly = out
        isempty(poly) && break
    end
    return poly
end

# Write into `out` the part of the convex polygon `poly` closer to p than to q = pts[k]
# (Sutherland–Hodgman against the perpendicular bisector of p and q). The side test
# is (v − p)·n − |n|²/2 with n = q − p, which needs no rounded midpoint. A cut point
# is placed from the edge's endpoint nearer the bisector, so its rounding is set by
# that short step and not by the edge's length.
function _clip_to_bisector!(out::Vector{_CellSide}, poly::Vector{_CellSide},
                            p::NTuple{2,Float64}, q::NTuple{2,Float64}, k::Int)
    nx, ny = q[1] - p[1], q[2] - p[2]
    half = (nx * nx + ny * ny) / 2
    side(v) = ((v[1] - p[1]) * nx + (v[2] - p[2]) * ny) - half   # ≤ 0: closer to p
    step(u, v, t) = (u[1] + t * (v[1] - u[1]), u[2] + t * (v[2] - u[2]))
    empty!(out)
    n = length(poly)
    n == 0 && return out
    f1 = side(poly[1][1])
    (a, ka), fa = poly[1], f1
    for i in 1:n
        b, kb = poly[i == n ? 1 : i + 1]
        fb = i == n ? f1 : side(b)
        fa <= 0 && push!(out, (a, fa == 0 && fb > 0 ? k : ka))
        if (fa < 0 && fb > 0) || (fa > 0 && fb < 0)
            cut = abs(fa) <= abs(fb) ? step(a, b, fa / (fa - fb)) : step(b, a, fb / (fb - fa))
            push!(out, (cut, fa < 0 ? k : ka))      # leaving p's side, the bisector is the side
        end
        a, ka, fa = b, kb, fb
    end
    return out
end

# Signed shoelace area of a ring. A ring far from zero, relative to its size, is
# shifted exactly to a local origin first (_exact_shift), so its coordinates do
# not cancel; a ring near zero is summed as it is.
function _shoelace(ring::AbstractVector{NTuple{2,Float64}})
    n = length(ring)
    n < 3 && return 0.0
    cx = _exact_shift(v[1] for v in ring); cy = _exact_shift(v[2] for v in ring)
    s = 0.0
    @inbounds for i in 1:n
        j = i == n ? 1 : i + 1
        s += (ring[i][1] - cx) * (ring[j][2] - cy) - (ring[j][1] - cx) * (ring[i][2] - cy)
    end
    return s / 2
end

# Even-odd (ray-casting) point-in-polygon test for a closed 2D polygon given as a
# vector of (x, y) vertices. Shared by EdgeClassify (boundary classification) and
# the Hopkins backend (region-restricted reference sampling).
function _point_in_polygon(qx::Float64, qy::Float64,
                           verts::Vector{NTuple{2,Float64}})
    n = length(verts); inside = false; j = n
    @inbounds for i in 1:n
        ix, iy = verts[i]; jx, jy = verts[j]
        if (iy > qy) != (jy > qy)
            xint = (jx - ix) * (qy - iy) / (jy - iy) + ix
            qx < xint && (inside = !inside)
        end
        j = i
    end
    return inside
end
