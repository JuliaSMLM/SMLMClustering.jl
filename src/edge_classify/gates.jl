"""
Internal: density gates. The multi-K k-NN cell mask lives in `geometry.jl`
(`_cell_mask`); this file holds the KDE-valley gate used by `KdeValleyConfig`.
"""

# Continuous Gaussian-KDE density at each point (fixed bandwidth `sigma`, µm).
# Per-point range query: memory-safe on dense clouds. At a straight cell edge the
# estimate is about half the interior density. Self-contribution subtracted.
function _kde_density(X::AbstractMatrix{Float64}, tree, sigma::Float64;
                      rmax_sigma::Float64 = 3.0)
    n = size(X, 2)
    rho = zeros(n)
    inv2s2 = 1 / (2 * sigma^2)
    rmax = rmax_sigma * sigma
    pt = zeros(2)
    for i in 1:n
        pt[1] = X[1, i]; pt[2] = X[2, i]
        idx = NearestNeighbors.inrange(tree, pt, rmax)
        s = 0.0
        @inbounds for j in idx
            d2 = (X[1, i] - X[1, j])^2 + (X[2, i] - X[2, j])^2
            s += exp(-d2 * inv2s2)
        end
        rho[i] = (s - 1.0) / (2 * pi * sigma^2)   # subtract self
    end
    return rho
end

# Left base and peak of the dominant (cell) mode: scan left from the global peak of the
# smoothed log-density histogram to the first bin below `floorfrac` of the peak.
function _kde_leftbase(vals::AbstractVector{<:Real}; nbins::Int = 140,
                       floorfrac::Float64 = 0.05, smooth::Int = 4)
    lo, hi = extrema(vals)
    lo == hi && return lo, lo
    edges = collect(range(lo, hi, length = nbins + 1))
    centers = (edges[1:end-1] .+ edges[2:end]) ./ 2
    h = zeros(Int, nbins)
    for v in vals
        b = clamp(searchsortedlast(edges, v), 1, nbins)
        h[b] += 1
    end
    hs = [Statistics.mean(@view h[max(1, i - smooth):min(nbins, i + smooth)]) for i in 1:nbins]
    pk = argmax(hs)
    thr = floorfrac * hs[pk]
    i = pk
    while i > 1 && hs[i] >= thr
        i -= 1
    end
    return centers[i], centers[pk]
end

# Binary dilate (`dilate=true`) / erode (`dilate=false`) by a square element of radius `r`.
function _morph(g::AbstractMatrix{Bool}, r::Int, dilate::Bool)
    nx, ny = size(g)
    out = falses(nx, ny)
    for i in 1:nx, j in 1:ny
        g[i, j] || continue
        if dilate
            for di in -r:r, dj in -r:r
                ii = i + di; jj = j + dj
                (1 <= ii <= nx && 1 <= jj <= ny) && (out[ii, jj] = true)
            end
        else
            ok = true
            for di in -r:r, dj in -r:r
                ii = i + di; jj = j + dj
                (!(1 <= ii <= nx && 1 <= jj <= ny) || !g[ii, jj]) && (ok = false)
            end
            out[i, j] = ok
        end
    end
    return out
end

# Raster extent: data extrema, but CLAMPED to the FOV expanded by one FOV-width.
# A no-op for cells inside the field (extrema unchanged → bit-for-bit parity),
# but caps a far-outlier localization from sizing the grid to tens of GB. Points
# beyond the clamped range fall onto the edge bin (via the bx/by clamp below).
function _raster_bounds(vs::AbstractVector{Float64}, lo_fov::Float64, hi_fov::Float64)
    m = hi_fov - lo_fov
    lo = lo_fov - m; hi = hi_fov + m
    a, b = extrema(vs)
    return clamp(a, lo, hi), clamp(b, lo, hi)
end

# Footprint of the kept cell points: rasterize → dilate-seal thin necks → flood-fill
# enclosed holes from the grid border. Returns a per-point in-footprint mask.
function _footprint_fill(xs::Vector{Float64}, ys::Vector{Float64},
                         cell_mask::AbstractVector{Bool}, fov::NTuple{4,Float64};
                         bin::Float64 = 0.2, closing::Int = 3)
    x0, x1 = _raster_bounds(xs, fov[1], fov[2])
    y0, y1 = _raster_bounds(ys, fov[3], fov[4])
    # The raster spans the localizations, clamped to the field of view widened by its
    # width on each side (_raster_bounds); refuse one too large to allocate before
    # converting its size to Int.
    nxf = max(1.0, ceil((x1 - x0) / bin) + 1); nyf = max(1.0, ceil((y1 - y0) / bin) + 1)
    # 2^26 bins already take about 1.5 GB in the flood fill below.
    nxf * nyf <= 2.0^26 || throw(ArgumentError(
        "KdeValleyConfig: the footprint raster over the localizations would need more " *
        "than 2^26 bins of $(bin) µm; use a smaller fov_um or a larger footprint_bin_um."))
    nx = Int(nxf); ny = Int(nyf)
    # Clamp before converting to Int: a point far outside the field of view has a bin
    # number beyond Int's range.
    bx(x) = Int(clamp(floor((x - x0) / bin) + 1, 1, nx))
    by(y) = Int(clamp(floor((y - y0) / bin) + 1, 1, ny))
    occ = falses(nx, ny)
    @inbounds for i in eachindex(xs)
        cell_mask[i] && (occ[bx(xs[i]), by(ys[i])] = true)
    end
    dil = _morph(occ, closing, true)
    seen = falses(nx, ny)
    stk = Tuple{Int,Int}[]
    for i in 1:nx, j in (1, ny)
        (!dil[i, j] && !seen[i, j]) && (seen[i, j] = true; push!(stk, (i, j)))
    end
    for j in 1:ny, i in (1, nx)
        (!dil[i, j] && !seen[i, j]) && (seen[i, j] = true; push!(stk, (i, j)))
    end
    while !isempty(stk)
        (i, j) = pop!(stk)
        for (di, dj) in ((1, 0), (-1, 0), (0, 1), (0, -1))
            ii = i + di; jj = j + dj
            (1 <= ii <= nx && 1 <= jj <= ny && !dil[ii, jj] && !seen[ii, jj]) &&
                (seen[ii, jj] = true; push!(stk, (ii, jj)))
        end
    end
    fp = occ .| ((.!seen) .& (.!dil))
    return BitVector([fp[bx(xs[i]), by(ys[i])] for i in eachindex(xs)])
end

# Density cutoff of the cell: the left base of its mode, at most half the mode's density when
# there is next to nothing around the cell.
# At a straight edge half of the circle around a point is empty, so the density there is half
# the interior's. With an empty or nearly empty surrounding the left base can lie above that,
# and the cap keeps the rim. Surroundings raise the density at the edge above half, and the cap
# would put the outline outside the cell. Their density is the lower quartile of the densities
# below a fifth of the cell's, which the few points beside the rim hardly raise; they count from
# 1/50 of the cell's density on, if more than one localization in 1000 is below that fifth. At a
# square corner a quarter is left, and so is at the edge of a second cell with half the density.
function _kde_cutoff(rho::Vector{Float64}, cfg::KdeValleyConfig)
    base, peak = _kde_leftbase(log10.(rho .+ 1.0);
                               nbins = cfg.valley_nbins,
                               floorfrac = cfg.valley_floorfrac,
                               smooth = cfg.valley_smooth)
    rho_base = 10^base - 1.0
    rho_cell = 10^peak - 1.0
    low = filter(<(rho_cell / 5), rho)
    if length(low) > length(rho) / 1000 && Statistics.quantile(low, 0.25) >= rho_cell / 50
        return rho_base
    end
    return min(rho_base, rho_cell / 2)
end

# Stages 1–2 of kde_valley: KDE-valley density gate + footprint fill on the
# ORIGINAL cloud. Returns the per-point in-footprint mask handed to the polygon core.
function _kde_valley_footprint(x::Vector{Float64}, y::Vector{Float64},
                               cfg::KdeValleyConfig, fov::NTuple{4,Float64})
    n = length(x)
    X = Matrix{Float64}(undef, 2, n)
    @inbounds for i in 1:n
        X[1, i] = x[i]; X[2, i] = y[i]
    end
    tree = _kdtree(X)
    sigma = cfg.sigma_nm / 1000          # nm → µm
    rho = _kde_density(X, tree, sigma; rmax_sigma = cfg.rmax_sigma)
    cell_mask = rho .>= _kde_cutoff(rho, cfg)
    return _footprint_fill(x, y, cell_mask, fov;
                           bin = cfg.footprint_bin_um,
                           closing = cfg.footprint_closing_px)
end
