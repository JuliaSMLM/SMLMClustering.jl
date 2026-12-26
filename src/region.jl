"""
Reusable polygon-region types for SMLM masks: a cell footprint as an outer ring
plus optional internal holes, and a multi-cell mask as a vector of those. Shared
by `EdgeClassify` (the published mask) and `Hopkins` (the observation window).
Pure Julia — point-in-region reuses `_point_in_polygon` (utils.jl); no geometry
dependencies. A `GeometryBasics` bridge is provided as an optional package
extension (loaded only if the user has GeometryBasics).
"""

"""
    CellPolygon(outer, holes = [])

One cell's footprint: an `outer` boundary ring (a `Vector` of `(x, y)` µm tuples,
stored open / not repeating the first vertex) plus optional internal `holes`
(each a ring). `holes` is empty unless the mask was built with
`keep_internal = true`.
"""
struct CellPolygon
    outer::Vector{NTuple{2,Float64}}
    holes::Vector{Vector{NTuple{2,Float64}}}
end
CellPolygon(outer::Vector{NTuple{2,Float64}}) =
    CellPolygon(outer, Vector{NTuple{2,Float64}}[])

"""
    MultiCellMask

`Vector{CellPolygon}` — the edge mask of a field of view: one `CellPolygon` per
distinct cell. Returned by `classify_emitters` (`info.cells` /
`metadata["edge_cells"]`) and accepted as a Hopkins observation window. Cells are
ordered largest-first, so `mask[1]` is the dominant cell.
"""
const MultiCellMask = Vector{CellPolygon}

# Shoelace area magnitude of a ring (see _shoelace).
function _ring_area(ring::AbstractVector{NTuple{2,Float64}})
    return abs(_shoelace(ring))
end

# True when every vertex of the finite ring lies on one line, decided exactly, so a
# degenerate ring is recognized whatever its rounded area comes out as. The line is
# taken through the first vertex and the vertex farthest from it (largest coordinate
# difference, no squares to underflow); any second point on the line decides.
function _collinear(ring::AbstractVector{NTuple{2,Float64}})
    a = ring[1]
    b = argmax(v -> max(abs(v[1] - a[1]), abs(v[2] - a[2])), ring)
    b == a && return true                                   # every vertex the same
    return all(v -> _orient_is_zero(a, b, v), ring)
end

# Whether orient2(a, b, c) is exactly zero, for any finite coordinates.
# AdaptivePredicates.orient2 is exact unless its products overflow or underflow:
# - a finite result of magnitude at least 2^-900 cannot come from those, so it
#   decides (nonzero);
# - a zero is exact when every coordinate and every coordinate difference it uses is
#   zero or between 2^-400 and 2^500, since then its products and their error terms
#   stay between about 2^-904 and 2^1000 and are multiples of 2^-1008, far above the
#   subnormal step 2^-1074, so nothing overflows or is rounded away (localization
#   coordinates always qualify);
# - anything else (a tiny or non-finite result, or a zero at extreme range) is
#   decided in exact rational arithmetic.
function _orient_is_zero(a::NTuple{2,Float64}, b::NTuple{2,Float64}, c::NTuple{2,Float64})
    (c == a || c == b) && return true
    o = AdaptivePredicates.orient2(a, b, c)
    isfinite(o) && abs(o) >= 2.0^-900 && return false
    safe(v) = v == 0 || 2.0^-400 <= abs(v) <= 2.0^500
    o == 0 && all(safe, (a[1], a[2], b[1], b[2], c[1], c[2],
                         a[1] - c[1], a[2] - c[2], b[1] - c[1], b[2] - c[2])) && return true
    R(x) = Rational{BigInt}(x)
    return (R(b[1]) - R(a[1])) * (R(c[2]) - R(a[2])) == (R(b[2]) - R(a[2])) * (R(c[1]) - R(a[1]))
end

# Split a closed vertex ring into SIMPLE sub-rings at any repeated vertex (a
# self-touching figure-8 boundary → its separate lobes). A repeated coordinate is
# a pinch point; each maximal repeat-free span of ≥ 3 vertices becomes a sub-ring.
function _split_simple(loop::AbstractVector{NTuple{2,Float64}})
    subs = Vector{Vector{NTuple{2,Float64}}}()
    path = NTuple{2,Float64}[]
    pos = Dict{NTuple{2,Float64},Int}()
    @inbounds for v in loop
        idx = get(pos, v, 0)
        if idx != 0
            sub = path[idx:end]
            length(sub) >= 3 && push!(subs, copy(sub))
            for k in (idx + 1):length(path)
                delete!(pos, path[k])
            end
            resize!(path, idx)
        else
            push!(path, v)
            pos[v] = length(path)
        end
    end
    length(path) >= 3 && push!(subs, copy(path))
    return subs
end

# A point strictly inside a simple ring: on the horizontal line midway across the
# widest gap between vertex heights (so through no vertex), the middle of the widest
# stretch inside the ring. Nesting is tested with it and not with vertices, which can
# lie on the other ring where a void touches an outline.
function _interior_point(ring::Vector{NTuple{2,Float64}})
    ys = sort!(unique(last.(ring)))
    k = argmax(diff(ys))
    y = ys[k] / 2 + ys[k + 1] / 2
    y < ys[k + 1] || (y = ys[k])          # adjacent floating-point heights: no value between
    xs = Float64[]
    n = length(ring)
    for i in 1:n
        (x1, y1), (x2, y2) = ring[i], ring[i == n ? 1 : i + 1]
        (y1 > y) != (y2 > y) && push!(xs, (x2 - x1) * (y - y1) / (y2 - y1) + x1)
    end
    sort!(xs)
    i = argmax(i -> xs[i + 1] - xs[i], 1:2:(length(xs) - 1))
    return (xs[i] / 2 + xs[i + 1] / 2, y)
end

"""
    build_mask(loops; keep_internal = false, min_cell_frac = 1/3, min_hole_frac = 0) -> MultiCellMask

Assemble a [`MultiCellMask`](@ref) from raw alpha-shape boundary `loops` (closed
vertex rings):

1. **Split** each loop into simple sub-rings at self-touch / shared vertices.
2. **Nest** by depth (how many other rings contain it; rings may touch but not
   cross): even depth ⇒ a cell outer, odd depth ⇒ an internal region (a real void
   *or* a pinch-enclosed region).
3. **Group** each cell outer with the internal regions directly inside it — only
   when `keep_internal = true`; otherwise cells are solid (`holes` empty). With
   `min_hole_frac > 0`, holes smaller than `min_hole_frac × (that cell's outer area)`
   are dropped (filled back into the interior), so only real voids above that scale
   survive — sub-cell texture such as inter-cluster gaps no longer fragments the cell.
   Whatever lies inside a filled region is part of the cell around it, not a cell.
4. **Drop debris**: remove any cell whose outer area is below
   `min_cell_frac × (largest cell area)`; `min_cell_frac = 0` keeps everything.

Cells are returned largest-first.
"""
function build_mask(loops::AbstractVector; keep_internal::Bool = false,
                    min_cell_frac::Real = 1//3, min_hole_frac::Real = 0)
    (0 <= min_cell_frac < 1) ||
        throw(ArgumentError("min_cell_frac must be in [0,1); got $min_cell_frac"))
    (0 <= min_hole_frac < 1) ||
        throw(ArgumentError("min_hole_frac must be in [0,1); got $min_hole_frac"))
    simple = Vector{Vector{NTuple{2,Float64}}}()
    for L in loops
        for s in _split_simple(L)
            # Public-API guards (the internal pipeline never emits these): reject
            # non-finite coordinates, and drop degenerate rings (< 3 vertices, all on
            # one line, or zero signed area) that cannot bound a cell.
            length(s) >= 3 || continue
            all(p -> isfinite(p[1]) && isfinite(p[2]), s) ||
                throw(ArgumentError("build_mask: ring has non-finite coordinates"))
            (abs(_ring_area(s)) > 0 && !_collinear(s)) || continue
            push!(simple, s)
        end
    end
    isempty(simple) && return CellPolygon[]
    n = length(simple)
    area = _ring_area.(simple)
    inner = _interior_point.(simple)
    # The rings that ring i lies inside.
    around = [[j for j in 1:n if area[i] < area[j] && _point_in_polygon(inner[i]..., simple[j])]
              for i in 1:n]
    depth = length.(around)
    # Holes below min_hole_frac × their cell's outer area are filled: this separates real
    # internal voids (kept) from sub-cell texture like inter-cluster gaps carved by the
    # adaptive α-shape. Without keep_internal every hole is filled.
    kept_holes = [Int[] for _ in 1:n]
    filled = falses(n)
    for j in 1:n
        isodd(depth[j]) || continue
        k = findfirst(i -> depth[i] == depth[j] - 1, around[j])
        if k !== nothing && keep_internal && area[j] >= min_hole_frac * area[around[j][k]]
            push!(kept_holes[around[j][k]], j)
        else
            filled[j] = true
        end
    end
    cells = CellPolygon[]
    for i in 1:n
        (iseven(depth[i]) && !any(j -> filled[j], around[i])) || continue
        push!(cells, CellPolygon(simple[i], simple[kept_holes[i]]))
    end
    isempty(cells) && return cells
    maxa = maximum(_ring_area(c.outer) for c in cells)
    if min_cell_frac > 0 && maxa > 0
        thr = min_cell_frac * maxa
        cells = [c for c in cells if _ring_area(c.outer) >= thr]
    end
    sort!(cells; by = c -> -_ring_area(c.outer))
    return cells
end

"""
    in_region(x, y, mask::MultiCellMask) -> Bool

True when `(x, y)` lies in any cell of `mask`: inside a cell's outer ring and not
inside one of that cell's holes. A point on a ring belongs to the cell: the rings run
through emitters, which are part of the cell they outline.
"""
function in_region(x::Real, y::Real, mask::AbstractVector{CellPolygon})
    p = (Float64(x), Float64(y))
    return any(cell -> _in_cell(p, cell), mask)
end

function _in_cell(p::NTuple{2,Float64}, cell::CellPolygon)
    return _on_ring(p, cell.outer) || any(h -> _on_ring(p, h), cell.holes) ||
        (_point_in_polygon(p..., cell.outer) && !any(h -> _point_in_polygon(p..., h), cell.holes))
end

# Whether p lies exactly on an edge of the ring (ray casting answers either way there).
function _on_ring(p::NTuple{2,Float64}, ring::Vector{NTuple{2,Float64}})
    a = ring[end]
    for b in ring
        if min(a[1], b[1]) <= p[1] <= max(a[1], b[1]) && min(a[2], b[2]) <= p[2] <= max(a[2], b[2]) &&
           iszero(AdaptivePredicates.orient2(a, b, p))
            return true
        end
        a = b
    end
    return false
end

"""
    region_area(mask::MultiCellMask) -> Float64

Total occupied area in µm²: Σ cell outer areas − Σ hole areas.
"""
function region_area(mask::AbstractVector{CellPolygon})
    a = 0.0
    @inbounds for cell in mask
        a += _ring_area(cell.outer)
        for h in cell.holes
            a -= _ring_area(h)
        end
    end
    return a
end
