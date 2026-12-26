#!/usr/bin/env julia
# Cluster → outlines → statistics, from the command line.
#
# Clusters an SMLD with DBSCAN, outlines the clusters, prints their statistics, and renders
# them with their outlines. Without --smld it runs on simulated clusters.
#
# Usage:
#   julia --project=examples examples/boundary_cluster_driver.jl --out <results_dir> \
#       [--smld <path.h5>] [--params examples/bc_params.toml]
#
# --smld reads a file saved by SMLMAnalysis, which is not in the examples environment: add
# it first. bc_params.toml lists every setting.

using TOML
using Dates                  # now
using SMLMData                # filter_roi
using SMLMSim                 # simulated clusters
using SMLMClustering          # cluster, boundary_clusters, boundary_statistics, …
using CairoMakie, SMLMRender  # GaussianRender (for the optional plotting block)
using Statistics               # mean, std

const _USAGE = """
usage: boundary_cluster_driver.jl --out DIR [--smld PATH] [--params FILE]
"""

# Used when --params is omitted (no [roi]: the whole field).
const _DEFAULT_PARAMS = Dict{String,Any}(
    "per_dataset"   => true,
    "plotting"      => true,
    "pixel_size_nm" => 5.0,
    "dbscan"        => Dict{String,Any}("eps_nm" => 25.0, "min_points" => 3),
    "boundary"      => Dict{String,Any}("shrink" => 0.5),
    "plot"          => Dict{String,Any}("colormap" => "tab20", "color_by" => "id",
                                         "categorical" => true, "show_centroids" => false),
)

function _parse_args(args)
    out = Dict{String,Any}("smld" => nothing, "out" => nothing, "params" => nothing)
    i = 1
    while i <= length(args)
        a = args[i]
        if a in ("--smld", "--out", "--params")
            i + 1 <= length(args) || error("$a requires a value\n$_USAGE")
            out[a[3:end]] = args[i + 1]; i += 2
        elseif a in ("-h", "--help")
            print(stdout, _USAGE); exit(0)
        else
            error("unknown arg: $a\n$_USAGE")
        end
    end
    out["out"] === nothing && error("--out is required\n$_USAGE")
    return out
end

# Hexamers of 100 nm diameter in a 4 x 4 um field, localized with about 5 nm precision.
function simulated_smld()
    params = StaticSMLMConfig(density = 1.0, σ_psf = 0.13, nframes = 1000, ndatasets = 1)
    (smld, _) = simulate(params; pattern = Nmer2D(n = 6, d = 0.1),
                         molecule = GenericFluor(photons = 1e4, k_off = 50.0, k_on = 1.0),
                         camera = IdealCamera(1:40, 1:40, 0.1))
    return smld
end

function load(path)
    path === nothing && return simulated_smld()
    @eval import SMLMAnalysis
    return @invokelatest SMLMAnalysis.load_smld(path)
end

# Section => Symbol-keyed kwargs, for splatting into a Base.@kwdef config
# constructor (unknown keys raise a clear error from the constructor itself).
_symbol_kwargs(d::AbstractDict) = Dict{Symbol,Any}(Symbol(k) => v for (k, v) in d)

# Print `name`: mean +/- standard error of the mean over the non-NaN entries of `values`.
function print_stat(name::AbstractString, values::AbstractVector{<:Real},
                     units::AbstractString = "")
    valid = filter(!isnan, values)
    if isempty(valid)
        println(name, ": no valid values")
    else
        n = length(valid)
        println(name, ": ", round(mean(valid), digits = 4),
                " +/- ", round(std(valid) / sqrt(n), digits = 4),
                units == "" ? "" : " " * units, "  (n = ", n, ")")
    end
end

# The same for distances to the nearest neighbor, with their standard deviation: two that are
# nearest to each other share one distance, so n of them are not n independent values and a
# standard error from n would be too small.
function print_spread(name::AbstractString, values::AbstractVector{<:Real}, units::AbstractString)
    valid = filter(!isnan, values)
    println(name, ": ", isempty(valid) ? "no valid values" :
            "$(round(mean(valid), digits = 4)) $units, standard deviation " *
            "$(round(std(valid), digits = 4)) $units  (n = $(length(valid)))")
end

function main()
    opts = _parse_args(ARGS)
    raw  = opts["params"] === nothing ? _DEFAULT_PARAMS : TOML.parsefile(opts["params"])

    per_dataset   = get(raw, "per_dataset", true)
    plotting      = get(raw, "plotting", true)
    pixel_size_nm = get(raw, "pixel_size_nm", 5.0)

    date_time = now()

    smld = load(opts["smld"])

    if haskey(raw, "roi")
        roi = raw["roi"]
        smld = filter_roi(smld, (roi["x_min"], roi["x_max"]), (roi["y_min"], roi["y_max"]))
    end

    # ── Clustering (DBSCAN) ───────────────────────────────────────────────
    dbscan_kw = _symbol_kwargs(get(raw, "dbscan", Dict{String,Any}()))
    haskey(dbscan_kw, :per_dataset) || (dbscan_kw[:per_dataset] = per_dataset)
    cfg_dbscan = DBSCANConfig(; dbscan_kw...)
    (smld_out, info_dbscan) = cluster(smld, cfg_dbscan)
    println(smld_out)
    println(info_dbscan)

    # ── Cluster boundaries (alpha-shape) ──────────────────────────────────
    boundary_kw = _symbol_kwargs(get(raw, "boundary", Dict{String,Any}()))
    haskey(boundary_kw, :per_dataset) || (boundary_kw[:per_dataset] = per_dataset)
    cfg_bnd = BoundaryClustersConfig(; boundary_kw...)
    (_, binfo) = boundary_clusters(smld_out, cfg_bnd)
    println(binfo)
    # binfo.boundaries_x[j] / binfo.boundaries_y[j] trace the boundary polygon
    # of cluster binfo.cluster_keys[j] in μm (closed: first point == last point).

    # ── Cluster boundary statistics ───────────────────────────────────────
    (_, sinfo) = boundary_statistics(smld_out, binfo; algorithm = info_dbscan.algorithm)
    println()
    println(sinfo)

    println()
    println("date_time: ", date_time)
    # From the clustering: with remove_unclustered the statistics no longer see the others.
    println("Number of input points: ", info_dbscan.n_locs_in)
    println("Number of clustered points: ", info_dbscan.n_clustered)
    println("Number of unclustered points: ", info_dbscan.n_noise)
    println("Clustering algorithm: ", sinfo.algorithm)
    println("Shrink factor: ", sinfo.shrink)
    println("Number of clusters: ", sinfo.n_clusters)

    print_stat("Area", sinfo.area, "μm²")
    print_stat("Area (convex)", sinfo.areaConvex, "μm²")
    print_stat("Area (tight)", sinfo.areaTight, "μm²")
    print_stat("Perimeter", sinfo.perimeter, "μm")
    print_stat("Perimeter (convex)", sinfo.perimeterConvex, "μm")
    print_stat("Perimeter (tight)", sinfo.perimeterTight, "μm")
    print_stat("Equivalent radius", sinfo.equiv_radius, "μm")
    print_stat("Compactness", sinfo.compactness)
    print_stat("Circularity", sinfo.circularity)
    print_stat("Convexity", sinfo.convexity)
    print_stat("Solidity", sinfo.solidity)
    print_stat("Points per cluster", sinfo.n_pts_per_cluster)
    print_stat("Points per area", sinfo.n_pts_per_area, "1/μm²")
    print_stat("Sigma (per axis, about the center)", sinfo.sigma_actual, "μm")
    print_stat("Cluster width", sinfo.cluster_width, "μm")
    print_spread("Min center-to-center distance", sinfo.min_c2c_dists, "μm")
    println("Min center-to-center distance (overall): ",
            isnan(sinfo.min_c2c_dist) ? "NaN" : round(sinfo.min_c2c_dist, digits = 4), " μm")
    print_spread("Min edge-to-edge distance", sinfo.min_e2e_dists, "μm")
    println("Min edge-to-edge distance (overall): ",
            isnan(sinfo.min_e2e_dist) ? "NaN" : round(sinfo.min_e2e_dist, digits = 4), " μm")
    print_spread("Nearest-neighbor distance (within cluster)",
                 reduce(vcat, sinfo.nn_within_clusters; init = Float64[]), "μm")
    println("Elapsed time: ", round(sinfo.elapsed_s * 1e3, digits = 1), " ms")

    if plotting
        results_dir = abspath(opts["out"])
        mkpath(results_dir)
        stem = opts["smld"] === nothing ? "simulated" : splitext(basename(opts["smld"]))[1]

        plot_kw = _symbol_kwargs(get(raw, "plot", Dict{String,Any}()))
        for sym in (:colormap, :color_by, :boundary_color)
            haskey(plot_kw, sym) && (plot_kw[sym] = Symbol(plot_kw[sym]))
        end
        plot_kw[:pixel_size_nm] = pixel_size_nm

        # ── Cluster visualization ───────────────────────────────────────────
        png_path = joinpath(results_dir, stem * "_Gaussian_clusters.png")
        plot_cfg = ClusterPlotConfig(; plot_kw..., boundaries = binfo, filename = png_path)
        t_plot = @elapsed fig = plot_clusters(smld, smld_out, plot_cfg)
        println("plot_clusters: ", round(t_plot, digits = 3), " s")

        # ── Cluster visualization (fixed-sigma "dot" render) ────────────────
        png_path2 = joinpath(results_dir, stem * "_dot_clusters.png")
        plot_cfg2 = ClusterPlotConfig(
            pixel_size_nm   = pixel_size_nm,
            colormap        = :inferno,
            render_strategy = GaussianRender(use_localization_precision = false,
                                              fixed_sigma = 1.0),
            boundaries      = binfo,
            boundary_color  = :white,
            show_centroids  = false,
            filename        = png_path2,
        )
        t_plot2 = @elapsed fig2 = plot_clusters(smld, smld_out, plot_cfg2)
        println("plot_clusters (dot): ", round(t_plot2, digits = 3), " s")
    end
end

main()
