"""
    SMLMClustering

Clustering and spatial-statistic backends for single-molecule localization
microscopy (SMLM) data, operating on `SMLMData.BasicSMLD` emitters.

Three verbs, each dispatched on a concrete config type:

- `cluster` — labeling backends (DBSCAN, HDBSCAN, hierarchical, Voronoi/SR-Tesseler,
  MRF density-regime, point-hysteresis) that write a cluster id onto each
  `emitter.id` (`0` = noise, `1..K` = clusters).
- `cluster_statistics` — read-only spatial statistics (Hopkins clustering tendency,
  Voronoi per-emitter density, local-contrast feature).
- `classify_emitters` — edge / membrane / interior classification.

`boundary_clusters`, `boundary_statistics` and `plot_clusters` outline, measure and draw the
clusters that `cluster` labeled.

# Entry point
```julia
(smld_out, info) = cluster(smld, cfg)
```

where `cfg` is a concrete `AbstractClusterConfig` subtype supplied by one of the
backends. See the documentation for the full method catalog.
"""
module SMLMClustering

using SMLMData
using Clustering
using DelaunayTriangulation
import AdaptivePredicates
using NearestNeighbors
using Random
using Statistics: mean, var

export AbstractClusterConfig, ClusterInfo, cluster,
       DBSCANConfig, PrecisionDBSCANConfig,
       HDBSCANConfig, HierarchicalConfig, VoronoiConfig,
       MRFDensityClusterConfig, calibrate_regime_gaussians,
       calibrate_regime_thresholds,
       PointHysteresisConfig,
       AbstractStatisticsConfig, ClusterStatisticsInfo, cluster_statistics,
       HopkinsConfig, VoronoiDensityConfig, LocalContrastFeature,
       CellPolygon, MultiCellMask, build_mask, in_region, region_area,
       boundary_cluster, BoundaryClustersConfig, ClusterBoundaryInfo,
       boundary_clusters,
       ClusterBoundaryStatisticsInfo, boundary_statistics,
       ClusterPlotConfig, plot_clusters

include("types.jl")
include("utils.jl")
include("region.jl")
include("backends/dbscan.jl")
include("backends/precision_dbscan.jl")
include("backends/hdbscan.jl")
include("backends/hierarchical.jl")
include("backends/voronoi.jl")
include("backends/hopkins.jl")
include("backends/voronoi_density.jl")
include("backends/local_contrast.jl")
include("backends/mrf_density.jl")
include("backends/point_hysteresis.jl")

include("edge_classify/EdgeClassify.jl")
using .EdgeClassify: classify_emitters,
                     AbstractEdgeClassifyConfig,
                     OuterPolygonConfig, KdeValleyConfig,
                     EdgeClassifyInfo, LoopDiagnostic,
                     in_cell, interior_mask, interior_fraction, method_name, write_edge_artifacts,
                     compute_concavity_metric, ConcavityMetricReport
export classify_emitters,
       AbstractEdgeClassifyConfig,
       OuterPolygonConfig, KdeValleyConfig,
       EdgeClassifyInfo, LoopDiagnostic,
       in_cell, interior_mask, interior_fraction, method_name, write_edge_artifacts,
       compute_concavity_metric, ConcavityMetricReport

include("boundary/boundary.jl")              # uses EdgeClassify's triangulation
include("boundary/boundary_statistics.jl")
include("boundary/plot_clusters.jl")

include("viz.jl")   # edge-mask report (core) + figure stubs (methods in ext/)
export EdgeReport, compute_edge_report, write_edge_report,
       plot_edge_report, render_classes, class_codes

end
