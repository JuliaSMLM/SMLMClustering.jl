module SMLMClusteringFiguresExt

using SMLMClustering
using SMLMData
using CairoMakie
using SMLMRender

# ---- class render (SMLMRender) ----------------------------------------------

# class -> single render color
const _CLASS_RENDER = ((:outside, :gray70), (:membrane, :gold), (:interior, :steelblue))

"""
    render_classes(smld, class; extra=[], zoom=20, radius_factor=20, line_width=1,
                   filename=nothing)

SMLMRender circle render of `smld` split by `class` (:outside gray / :membrane gold /
:interior steelblue): each class is a separately-rendered layer (so each
self-normalizes) composed additively onto one shared target. `extra` adds layers
`(mask, color, name)` — e.g. `[(structure_id .!= 0, :red, "structure")]` for a
4-class image; `extra=[]` gives the 3-class default. Saves to `filename` if given;
returns the composed image.

Requires both `CairoMakie` and `SMLMRender` loaded (this `SMLMClusteringFiguresExt`).
"""
function SMLMClustering.render_classes(smld, class::AbstractVector;
        extra = [], zoom = 20, radius_factor = 20, line_width = 1, strategy = nothing,
        normalize_each = true, clip_percentile = 0.995, filename = nothing)
    length(class) == length(smld.emitters) ||
        throw(ArgumentError("class length $(length(class)) ≠ n emitters $(length(smld.emitters))"))
    strat = strategy === nothing ?
        CircleRender(; radius_factor = radius_factor, line_width = line_width,
                     use_localization_precision = true) :
        strategy
    subs = Any[]; cols = Any[]
    for (cl, col) in _CLASS_RENDER
        m = class .== cl
        any(m) || continue
        push!(subs, SMLMData.BasicSMLD(smld.emitters[m], smld.camera, smld.n_frames, smld.n_datasets))
        push!(cols, col)
    end
    for (mask, col, _name) in extra
        m = collect(Bool, mask)
        any(m) || continue
        push!(subs, SMLMData.BasicSMLD(smld.emitters[m], smld.camera, smld.n_frames, smld.n_datasets))
        push!(cols, col)
    end
    isempty(subs) && throw(ArgumentError("render_classes: no emitters to render"))
    # Multi-SMLD overlay: clip+normalize EACH class layer to full brightness then
    # composite. The single-color ManualColorMapping path ignores clip/normalize (which
    # leaves a Gaussian render black) — the overlay path is the right tool for class color.
    (img, _) = render(subs; colors = cols, strategy = strat, zoom = zoom,
                      normalize_each = normalize_each, clip_percentile = clip_percentile)
    filename === nothing || save_image(filename, img)
    return img
end

# ---- CairoMakie overlay + class-fraction panel ------------------------------

const _CLASS_STYLE = ((:interior, (:steelblue, 0.30)),
                      (:membrane, (:orange, 0.85)),
                      (:outside,  (:firebrick, 0.40)))

function _ring!(ax, ring; kwargs...)
    isempty(ring) && return
    px = Float64[p[1] for p in ring]; py = Float64[p[2] for p in ring]
    push!(px, px[1]); push!(py, py[1])
    lines!(ax, px, py; kwargs...)
end

function _overlay(report, path)
    info = report.info
    fig = Figure(size = (900, 900))
    # yreversed: match SMLMRender's image convention (y-down — small y at top row; see
    # SMLMRender physical_to_pixel). CairoMakie's Axis defaults to y-up, which would flip
    # the mask overlay top-to-bottom relative to edge_render and every other SMLM view.
    ax = Axis(fig[1, 1]; title = "edge mask — $(method_name(info.config))",
              aspect = DataAspect(), yreversed = true)
    hidedecorations!(ax); hidespines!(ax)
    legend_elems = MarkerElement[]; legend_labels = Any[]
    for (cl, col) in _CLASS_STYLE
        idx = findall(==(cl), info.class)
        isempty(idx) && continue
        scatter!(ax, report.x_um[idx], report.y_um[idx]; color = col, markersize = 2.0)
        # Legend: solid swatch + label text tinted the class colour, so the words
        # themselves read as the key (col[1] = opaque hue; col[2] = plot alpha, dropped
        # here so the swatch/word stay legible). Only classes present get an entry.
        push!(legend_elems, MarkerElement(; color = col[1], marker = :circle, markersize = 12))
        push!(legend_labels, rich(String(cl); color = col[1]))
    end
    for cell in info.cells
        _ring!(ax, cell.outer; color = :black, linewidth = 2.0)
        for h in cell.holes
            _ring!(ax, h; color = (:black, 0.7), linewidth = 1.2, linestyle = :dash)
        end
    end
    isempty(legend_elems) ||
        axislegend(ax, legend_elems, legend_labels; position = :rt, framevisible = false)
    save(path, fig)
end

function _fractions(report, path)
    fr = report.fractions
    fig = Figure(size = (520, 400))
    ax = Axis(fig[1, 1]; title = "class fractions", ylabel = "fraction",
              xticks = (1:3, ["interior", "membrane", "outside"]))
    barplot!(ax, 1:3, [fr.interior, fr.membrane, fr.outside];
             color = [:steelblue, :orange, :firebrick])
    ylims!(ax, 0, 1)
    save(path, fig)
end

"""
    plot_edge_report(report; output_dir, zoom_overlay=10, zoom_render=20, prefix="edge")
        -> Vector{String}

Write the standard edge-mask figure series into `output_dir`, returning the saved
paths: `<prefix>_render.png` (SMLMRender Gaussian SR at `zoom_render`, colored by
class — interior / membrane / outside — the class image), `<prefix>_overlay.png`
(CairoMakie polygon overlay over class-colored localizations, with a color-coded
class legend keyed to the overlay's own class colors) and
`<prefix>_fractions.png` (class-fraction bar). `zoom_render` sets the render
resolution (e.g. 20 ≈ 5 nm/px for a ~100 nm camera); every localization is drawn as a
Gaussian of σ = 5 nm, whatever the camera; `zoom_overlay` is reserved for
a future render-backed overlay variant. (`render_classes` still supports CircleRender
via its `strategy` kwarg if a per-emitter QC view is wanted ad hoc.)

Requires both `CairoMakie` and `SMLMRender` loaded (this `SMLMClusteringFiguresExt`).
"""
function SMLMClustering.plot_edge_report(report::SMLMClustering.EdgeReport;
        output_dir::AbstractString, zoom_overlay = 10, zoom_render = 20, prefix = "edge")
    mkpath(output_dir)
    paths = String[]
    pg = joinpath(output_dir, "$(prefix)_render.png")            # 5 nm Gaussian SR with edge classes
    SMLMClustering.render_classes(report.smld, report.info.class; zoom = zoom_render,
                                  strategy = GaussianRender(use_localization_precision = false,
                                                            fixed_sigma = 5.0),
                                  clip_percentile = 0.995, filename = pg)
    push!(paths, pg)
    po = joinpath(output_dir, "$(prefix)_overlay.png"); _overlay(report, po); push!(paths, po)
    pf = joinpath(output_dir, "$(prefix)_fractions.png"); _fractions(report, pf); push!(paths, pf)
    return paths
end

# ---- plot_clusters (SMLMClustering cluster/boundary visualization) ---------

function SMLMClustering.plot_clusters(smld     :: BasicSMLD,
                                       smld_out :: BasicSMLD,
                                       cfg      :: ClusterPlotConfig)

    strategy = cfg.render_strategy === nothing ? GaussianRender() : cfg.render_strategy

    # ── 1. Render the Gaussian background image ───────────────────────────────
    # The target holds the data with SMLMRender's margins. It is made here and not in
    # render(), so that the outlines are drawn on exactly the range of the image. From 0.4.8
    # SMLMRender takes the strategy too and shows data narrower than one drawn localization whole.
    shown = SMLMClustering._plotted(smld, smld_out, cfg)
    drawn = hasmethod(create_target_from_smld, Tuple{typeof(shown)}, (:pixel_size, :strategy)) ? (; strategy) : (;)
    target = create_target_from_smld(shown; pixel_size = cfg.pixel_size_nm, drawn...)
    (bg_img, _) = render(shown, RenderConfig(
        strategy        = strategy,
        target          = target,
        colormap        = cfg.colormap,
        scalebar        = cfg.scalebar,
        scalebar_length = cfg.scalebar_length,
        color_by        = cfg.color_by,
        categorical     = cfg.categorical,
    ))

    # ── 2. Physical range of the image ────────────────────────────────────────
    # From the start of the target's range, whole pixels.
    covered(start, n_px) = (start, start + n_px * target.pixel_size / 1000)
    x_range = covered(target.x_range[1], size(bg_img, 2))
    y_range = covered(target.y_range[1], size(bg_img, 1))

    # ── 3. Assemble the figure ────────────────────────────────────────────────
    fig = Figure(size = cfg.figure_size)
    ax  = Axis(fig[1, 1];
        xlabel    = "x (μm)",
        ylabel    = "y (μm)",
        title     = SMLMClustering._cluster_plot_title(smld, smld_out),
        yreversed = true,   # SMLM y increases downward (camera convention)
        aspect    = DataAspect(),
    )

    # Display the rendered image.
    # bg_img has layout [row, col] = [y_pixel, x_pixel].
    # CairoMakie's image! expects data[i,j] at (x[i], y[j]), so we transpose
    # to [col, row] = [x_pixel, y_pixel] before passing.
    # Overlapping circles add up beyond the brightest color, which Makie cannot save, so
    # each channel is limited to 1, as SMLMRender's save_image does.
    limit(c) = typeof(c)(clamp(c.r, 0, 1), clamp(c.g, 0, 1), clamp(c.b, 0, 1))
    image!(ax, x_range, y_range, permutedims(limit.(bg_img), (2, 1)))

    # ── 4. Cluster centroid markers ───────────────────────────────────────────
    if cfg.show_centroids
        centers = Point2f.(SMLMClustering._cluster_centers(smld_out, cfg))
        isempty(centers) || scatter!(ax, centers; marker = :xcross,
                                     markersize = cfg.centroid_size, color = cfg.centroid_color)
    end

    # ── 5. Boundary-polygon overlay (optional) ────────────────────────────────
    if cfg.boundaries !== nothing
        binfo = cfg.boundaries
        # Colors cycle over the clusters.
        palette = cfg.boundary_color !== nothing ? [cfg.boundary_color] :
                  [:cyan, :yellow, :magenta, :lime, :orange, :red, :blue, :white, :pink, :aqua]
        # One plot per color, its outlines separated by NaN, instead of one per cluster.
        for (c, color) in enumerate(palette)
            path = Point2f[]
            for j in c:length(palette):binfo.n_clusters
                append!(path, Point2f.(binfo.boundaries_x[j], binfo.boundaries_y[j]))
                push!(path, Point2f(NaN, NaN))
            end
            isempty(path) || lines!(ax, path; color = color, linewidth = cfg.boundary_linewidth)
        end
    end

    # ── 6. Save to file if a path was provided ────────────────────────────────
    cfg.filename === nothing || save(cfg.filename, fig)
    return fig
end

end # module
