"""
Internal geometry helpers for `EdgeClassify`: FOV truncation, multi-K
density, alpha-shape boundary loops, polygon point-in / distance.
"""

# ---- FOV truncation ----------------------------------------------------------

function _truncated_sides(x_um, y_um, fov_um::NTuple{4,Float64}, tol_um::Float64)
    xmn, xmx = extrema(x_um); ymn, ymx = extrema(y_um)
    fxmin, fxmax, fymin, fymax = fov_um
    return (L = (xmn - fxmin) <= tol_um,
            R = (fxmax - xmx) <= tol_um,
            B = (ymn - fymin) <= tol_um,
            T = (fymax - ymx) <= tol_um)
end

# ---- Multi-K density ---------------------------------------------------------

function _knn_K_density(X::AbstractMatrix{Float64}, K::Int, tree)
    n = size(X, 2)
    _, dists = _knn(tree, X, K + 1)
    rho = Vector{Float64}(undef, n)
    inv_pi = 1 / π
    @inbounds for i in 1:n
        d = dists[i][end]
        rho[i] = (K - 1) * inv_pi / (d * d)
    end
    return rho
end

# `k_list` is any iterable of integers (Tuple or Vector). An empty `k_list`
# disables the gate (returns all-true, no k-NN) — used by the kde_valley path.
# Each K is clamped to n_total-1 so small clouds don't throw on knn(K+1).
function _cell_mask(X::Matrix{Float64}, k_list, rho_thresh::Float64)
    n_total = size(X, 2)
    (isempty(k_list) || n_total <= 1) && return trues(n_total)
    tree = _kdtree(X)
    mask = trues(n_total)
    for K in k_list
        Keff = min(Int(K), n_total - 1)
        Keff >= 1 || continue
        rho = _knn_K_density(X, Keff, tree)
        @inbounds for i in 1:n_total
            rho[i] >= rho_thresh || (mask[i] = false)
        end
    end
    return mask
end

# ---- Alpha-shape, boundary tracing, polygon geometry -------------------------

# Circumradius of a triangle. A triangle far from zero, relative to its size, is
# shifted exactly to a local origin first (_exact_shift): from absolute coordinates
# the squared terms cancel and the radius loses digits. Near zero it is computed
# as it is.
function _circumradius(p1, p2, p3)
    sx = _exact_shift((p1[1], p2[1], p3[1])); sy = _exact_shift((p1[2], p2[2], p3[2]))
    ax, ay = p1[1] - sx, p1[2] - sy
    bx, by = p2[1] - sx, p2[2] - sy
    cx, cy = p3[1] - sx, p3[2] - sy
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    abs(d) < 1e-30 && return Inf
    a2 = ax^2 + ay^2; b2 = bx^2 + by^2; c2 = cx^2 + cy^2
    ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
    uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    return hypot(ux - ax, uy - ay)
end

# Boundary rings of a set of counterclockwise triangles, as vertex-index rings with the
# triangles on their left (outlines counterclockwise, the borders of voids clockwise).
# A directed triangle edge a→b is a boundary edge when no triangle holds b→a. Each ring
# goes once around one connected piece of the empty space, on its right. Where parts of
# the set meet at a vertex, the ring turns through the empty wedge it arrived along to
# the next boundary edge: parts that touch are connected there, and the space they
# enclose between them is a void. So rings never cross, and they do not depend on the
# order of the points.
function _trace_boundary_loops(triangles::Vector{NTuple{3,Int}}, points)
    sides(t) = ((t[1], t[2]), (t[2], t[3]), (t[3], t[1]))
    held = Set(e for t in triangles for e in sides(t))
    out = Dict{Int,Vector{Int}}()                    # vertex → ends of its boundary edges
    for (a, b) in held
        (b, a) in held || push!(get!(out, a, Int[]), b)
    end
    # Whether v→w1 comes before v→w2, turning counterclockwise from v→u (exact).
    function before(u, v, w1, w2)
        o(a, b) = AdaptivePredicates.orient2(points[v], points[a], points[b])
        half(w) = (s = o(u, w); s > 0 ? 1 : s == 0 ? 2 : 3)
        h1, h2 = half(w1), half(w2)
        return h1 != h2 ? h1 < h2 : o(w1, w2) > 0
    end
    used = Set{Tuple{Int,Int}}()
    loops = Vector{Vector{Int}}()
    for t in triangles, e in sides(t)
        ((e[2], e[1]) in held || e in used) && continue
        loop = Int[]
        while !(e in used)
            push!(used, e)
            push!(loop, e[1])
            u, v = e
            e = (v, reduce((w1, w2) -> before(u, v, w2, w1) ? w2 : w1, out[v]))
        end
        push!(loops, loop)
    end
    return loops
end

# The rings of the triangles in `kept` as coordinates, largest area first; ties go to
# the lexicographically smallest vertex, so equal-area loops cannot reorder across runs
# or Julia versions.
function _boundary_polygons(points, kept::Vector{NTuple{3,Int}})
    polys = [[points[v] for v in loop] for loop in _trace_boundary_loops(kept, points)]
    return sort!(polys; by = p -> (-abs(_polygon_area(p)), minimum(p)), alg = MergeSort)
end

# Signed shoelace area. A polygon far from zero, relative to its size, is shifted
# exactly to a local origin first (_exact_shift); near zero it is summed as it is.
function _polygon_area(verts::Vector{NTuple{2,Float64}})
    n = length(verts)
    cx = n == 0 ? 0.0 : _exact_shift(v[1] for v in verts)
    cy = n == 0 ? 0.0 : _exact_shift(v[2] for v in verts)
    s = 0.0
    @inbounds for i in 1:n
        j = i == n ? 1 : i + 1
        s += (verts[i][1] - cx) * (verts[j][2] - cy) - (verts[j][1] - cx) * (verts[i][2] - cy)
    end
    return s / 2
end

"""
    _alpha_shape_loops(X, alpha_um) -> Vector{Vector{NTuple{2,Float64}}}

Compute alpha-shape boundary loops on a 2×N point matrix `X`. Returns a
vector of closed-loop vertex sequences, sorted by `abs(polygon_area)`
descending. The first entry is the outer mosaic boundary; subsequent
entries are other parts and the borders of holes.
"""
function _alpha_shape_loops(X::Matrix{Float64}, alpha_um::Float64)
    n = size(X, 2)
    points = [(X[1, i], X[2, i]) for i in 1:n]
    triangles = _delaunay_triangles(X)
    # Degenerate guard: <3 distinct points (or all-collinear) ⇒ no triangles ⇒
    # empty loops; the caller raises a clean error.
    isempty(triangles) && return Vector{Vector{NTuple{2,Float64}}}()
    kept = [t for t in triangles if
            _circumradius(points[t[1]], points[t[2]], points[t[3]]) <= alpha_um]
    return _boundary_polygons(points, kept)
end

# ---- Perpendicular distance to polygon ---------------------------------------
# (`_point_in_polygon` is a shared helper in src/utils.jl, imported by this module.)

function _dist_to_polygon(qx::Float64, qy::Float64,
                          verts::Vector{NTuple{2,Float64}})
    n = length(verts); best = Inf
    @inbounds for i in 1:n
        j = i == n ? 1 : i + 1
        ax_, ay_ = verts[i]; bx_, by_ = verts[j]
        dx = bx_ - ax_; dy = by_ - ay_
        len2 = dx*dx + dy*dy
        if len2 == 0
            d = hypot(qx - ax_, qy - ay_)
        else
            t = ((qx - ax_) * dx + (qy - ay_) * dy) / len2
            t = clamp(t, 0.0, 1.0)
            cx = ax_ + t * dx; cy = ay_ + t * dy
            d = hypot(qx - cx, qy - cy)
        end
        d < best && (best = d)
    end
    return best
end

# ---- multi-cell pipeline helpers ---------------------------------------------

# Per-point k-th nearest-neighbor distance over a 2×N point set — the empirical
# local inter-point spacing (∝ 1/√ρ). `k` is clamped to n-1 for tiny clouds.
function _knn_distances(X::Matrix{Float64}, k::Int)
    n = size(X, 2)
    keff = min(k, n - 1)
    keff < 1 && return zeros(n)
    tree = _kdtree(X)
    _, dists = _knn(tree, X, keff + 1)
    return Float64[d[end] for d in dists]
end

# Middle of three values.
_median3(a, b, c) = a > b ? (b > c ? b : (a > c ? c : a)) : (a > c ? a : (b > c ? c : b))

# Multi-scale (per-triangle) alpha-shape loops. Each triangle's circumradius cap is
# `min(scale × median(k-NN of its 3 vertices), cap_um)` — the intersection of a LOCAL
# adaptive α (the scale×median term: SHRINKS where dense to carve real concavities,
# GROWS where sparse to bridge inter-clump gaps) with a CONSERVATIVE per-cell envelope
# `cap_um`. Because it is a min(), it can only remove triangles from the pure-local
# shape, never add bridges: the envelope rejects far-reaching low-density-noise
# protrusions (local α blows up at isolated noise but is capped), while a loose enough
# `cap_um` still lets a diffuse background coalesce. `kdist` is the per-point k-NN
# distance over the same point set `X`.
function _local_alpha_shape_loops(X::Matrix{Float64}, kdist::Vector{Float64},
                                  scale::Float64, cap_um::Float64)
    n = size(X, 2)
    points = [(X[1, i], X[2, i]) for i in 1:n]
    triangles = _delaunay_triangles(X)
    isempty(triangles) && return Vector{Vector{NTuple{2,Float64}}}()
    kept = [t for t in triangles if _circumradius(points[t[1]], points[t[2]], points[t[3]]) <=
            min(scale * _median3(kdist[t[1]], kdist[t[2]], kdist[t[3]]), cap_um)]
    return _boundary_polygons(points, kept)
end

# Relative-density gate: of cell indices `idx`, keep those whose neighbor count
# within `r_um` is at least `frac × median(count)`. Removes isolated outlier
# whiskers without erasing genuine low-density cells: the cutoff is relative to the
# median of the cell, so it scales with its density. Cells are the groups connected by
# steps of at most `r_um` whose area is at least `min_cell_frac` of the largest; a smaller
# group cannot become a cell of the mask and is judged by the median of the field. `frac <= 0`
# disables the gate.
function _relative_core_filter(x::Vector{Float64}, y::Vector{Float64}, idx::Vector{Int},
                               r_um::Float64, frac::Float64, min_cell_frac::Float64)
    (frac <= 0 || length(idx) < 3) && return idx
    m = length(idx)
    X = Matrix{Float64}(undef, 2, m)
    @inbounds for k in 1:m
        X[1, k] = x[idx[k]]; X[2, k] = y[idx[k]]
    end
    tree = _kdtree(X)
    cnt = zeros(Int, m)
    group = zeros(Int, m)
    n_groups = 0
    for first_member in 1:m
        group[first_member] == 0 || continue
        group[first_member] = n_groups += 1
        members = [first_member]
        for k in members                  # grows while it is walked
            near = NearestNeighbors.inrange(tree, view(X, :, k), r_um)
            cnt[k] = length(near) - 1
            for j in near
                group[j] == 0 && (group[j] = n_groups; push!(members, j))
            end
        end
    end
    # One localization among c within r_um stands for the share 1/c of that disc's area.
    area = zeros(n_groups)
    for k in 1:m
        area[group[k]] += 1 / (cnt[k] + 1)
    end
    cells = findall(>=(min_cell_frac * maximum(area)), area)
    thr = fill(frac * median(cnt), n_groups)
    if length(cells) > 1
        for g in cells
            thr[g] = frac * median(cnt[group .== g])
        end
    end
    return Int[idx[k] for k in 1:m if cnt[k] >= thr[group[k]]]
end

# A boundary segment a→b is a field-of-view CUT (not a real membrane) when BOTH
# endpoints sit within `tol` of the same FOV side AND that side is actually
# truncated (`sides`). Gating on `sides` prevents a real cell edge that merely runs
# near a non-truncated FOV border from being mistaken for a cut. `<= tol` so an
# exact-edge tolerance of 0 still matches points lying on the edge.
function _seg_on_fov_edge(a::NTuple{2,Float64}, b::NTuple{2,Float64},
                          fov::NTuple{4,Float64}, tol::Float64,
                          sides::NamedTuple)
    fxmin, fxmax, fymin, fymax = fov
    (sides.L && abs(a[1] - fxmin) <= tol && abs(b[1] - fxmin) <= tol) && return true
    (sides.R && abs(a[1] - fxmax) <= tol && abs(b[1] - fxmax) <= tol) && return true
    (sides.B && abs(a[2] - fymin) <= tol && abs(b[2] - fymin) <= tol) && return true
    (sides.T && abs(a[2] - fymax) <= tol && abs(b[2] - fymax) <= tol) && return true
    return false
end

# Distance from a query point to segment a→b.
function _dist_point_seg(qx::Float64, qy::Float64,
                         a::NTuple{2,Float64}, b::NTuple{2,Float64})
    dx = b[1] - a[1]; dy = b[2] - a[2]
    len2 = dx * dx + dy * dy
    len2 == 0 && return hypot(qx - a[1], qy - a[2])
    t = clamp(((qx - a[1]) * dx + (qy - a[2]) * dy) / len2, 0.0, 1.0)
    return hypot(qx - (a[1] + t * dx), qy - (a[2] + t * dy))
end

# Distance from (qx,qy) to the nearest segment of a single ring that is NOT on a
# truncated FOV edge. Returns Inf when every segment lies on a FOV edge (no real
# membrane there).
function _dist_to_ring_excl_fov(qx::Float64, qy::Float64,
                                ring::Vector{NTuple{2,Float64}},
                                fov::NTuple{4,Float64}, tol::Float64,
                                sides::NamedTuple)
    m = length(ring)
    m < 2 && return Inf
    best = Inf
    @inbounds for i in 1:m
        a = ring[i]; b = ring[i == m ? 1 : i + 1]
        _seg_on_fov_edge(a, b, fov, tol, sides) && continue
        d = _dist_point_seg(qx, qy, a, b)
        d < best && (best = d)
    end
    return best
end
