# `ClusterPlotConfig` is core (no plotting deps); `plot_clusters`'s real
# implementation lives in `SMLMClusteringFiguresExt` (loads when both
# `CairoMakie` and `SMLMRender` are present) — mirroring the edge-classify
# report/plot split in `src/viz.jl`.

## ─────────────────────────────────────────────────────────────────────────────
## Cluster-visualization subroutine
## ─────────────────────────────────────────────────────────────────────────────

"""
    ClusterPlotConfig(; pixel_size_nm = 10.0, boundaries = nothing, filename = nothing, ...)

Configuration for [`plot_clusters`](@ref); every field has a default. The rendered image
has `(span / pixel_size_nm)²` pixels, so a small `pixel_size_nm` is for a small region.
"""
Base.@kwdef struct ClusterPlotConfig <: SMLMData.AbstractSMLMConfig
    # ── background render ──────────────────────────────────────────
    pixel_size_nm   :: Float64  = 10.0      # rendered pixel size (nm); smaller = finer detail
    colormap        :: Symbol   = :inferno  # colormap applied to the Gaussian density image
    scalebar        :: Bool     = false     # draw a physical scale bar on the rendered image
    scalebar_length :: Float64  = 1.0       # μm — explicit length
    render_strategy :: Any      = nothing   # background rendering strategy; nothing = SMLMRender's GaussianRender()
    color_by        :: Union{Symbol, Nothing} = nothing  # field to color localizations by; :id colors by cluster (with categorical = true and a colormap such as :tab20)
    categorical     :: Bool     = false     # treat color_by field as categorical

    # ── cluster centroid markers ───────────────────────────────────
    show_centroids :: Bool    = true    # draw ×  at each cluster's centroid
    centroid_size  :: Float64 = 12.0    # marker size in screen points
    centroid_color :: Any     = :white  # marker colour (any Makie-compatible colour)
    per_dataset    :: Bool    = true    # as in the `cluster` call; `boundaries.per_dataset` is used when boundaries are given

    # ── boundary-polygon overlay (optional) ───────────────────────
    # Pass the ClusterBoundaryInfo returned by boundary_clusters() to draw
    # each cluster's alpha-shape outline.  nothing = no boundary overlay.
    boundaries    :: Union{ClusterBoundaryInfo, Nothing} = nothing
    boundary_linewidth :: Float64 = 1.0  # outline line width in points
    boundary_color :: Union{Symbol, Nothing} = nothing  # nothing = cycle palette; else fixed color for all boundaries

    # ── output ────────────────────────────────────────────────────
    filename    :: Union{String, Nothing} = nothing  # PNG save path; nothing = skip saving
    figure_size :: Tuple{Int,Int}         = (900, 900)  # figure size in pixels
end

"""
    plot_clusters(smld, smld_out, cfg) -> Figure

Render a Gaussian super-resolution image of `smld` (all localizations) and
overlay cluster indicators derived from `smld_out` (emitter `.id` field).

The rendered image uses SMLMRender's `GaussianRender` strategy (or
`cfg.render_strategy` if set) with the pixel size and colormap specified in
`cfg`.  With `color_by = :id` the image is made from `smld_out`, whose ids are the
clusters; when `smld_out` is empty, `smld` is drawn by density in the default colormap.  Physical μm coordinates are recovered from the emitter data so that
boundary polygons and centroid markers align correctly with the rendered
image.

# Optional boundary overlay
If `cfg.boundaries` is a `ClusterBoundaryInfo` (returned by `boundary_clusters`),
each cluster's boundary polygon is drawn as a coloured closed curve on top of
the image.  Colours cycle through a small qualitative palette.

# Output
Returns the CairoMakie `Figure`.  If `cfg.filename !== nothing` the figure is
also saved to that path (format determined by file extension, e.g. ".png").

Requires the `SMLMClusteringFiguresExt` extension — load BOTH `CairoMakie`
and `SMLMRender` (`using CairoMakie, SMLMRender`).
"""
plot_clusters(args...; kwargs...) = error(
    "plot_clusters requires the SMLMClusteringFiguresExt extension — load BOTH " *
    "CairoMakie and SMLMRender (`using CairoMakie, SMLMRender`).")

# What the figure shows, apart from Makie, so that it can be tested without it.

# The localizations of the image, the field that colors them, and the colormap. Ids are
# cluster labels only in smld_out. When that is empty (nothing was clustered and the noise
# was removed), the input is drawn by density, because its ids are not clusters.
function _plotted(smld, smld_out, cfg::ClusterPlotConfig)
    cfg.color_by === :id || return smld, cfg.color_by, cfg.colormap
    isempty(smld_out.emitters) && return smld, nothing, ClusterPlotConfig().colormap
    return smld_out, :id, cfg.colormap
end

# Mean position of each cluster (µm).
function _cluster_centers(smld_out, cfg::ClusterPlotConfig)
    per_dataset = cfg.boundaries === nothing ? cfg.per_dataset : cfg.boundaries.per_dataset
    E = smld_out.emitters
    groups = sort!(collect(_group_emitter_indices(E, per_dataset)); by = first)
    return NTuple{2,Float64}[(mean(i -> E[i].x, idx), mean(i -> E[i].y, idx)) for (_, idx) in groups]
end

# The range (µm) that n_px pixels of SMLMRender's image cover on one axis. The image starts
# 5 % of the span before the data (the span is at least one pixel) and has whole pixels.
function _image_range(v, n_px::Int, pixel_um::Float64)
    lo, hi = extrema(v)
    start = (lo + hi) / 2 - max(hi - lo, pixel_um) * 0.55
    return (start, start + n_px * pixel_um)
end

function _cluster_plot_title(smld, smld_out)
    n_clustered = count(e -> e.id != 0, smld_out.emitters)       # smld_out can lack the noise
    return "Clusters: $n_clustered / $(length(smld.emitters)) localizations clustered"
end
