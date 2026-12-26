```@meta
CurrentModule = SMLMClustering
```

# Cluster outlines and statistics

These functions work on the result of [`cluster`](@ref): `boundary_clusters` outlines every
labeled cluster, `boundary_statistics` measures the outlined clusters, and `plot_clusters`
draws them over a rendered image. Labels are read from `emitter.id`, so any labeling backend
can come before them.

```julia
using SMLMClustering

smld_out, info = cluster(smld, DBSCANConfig(eps_nm = 50.0, min_points = 5))
_, binfo = boundary_clusters(smld_out, BoundaryClustersConfig(shrink = 0.5))
_, sinfo = boundary_statistics(smld_out, binfo; algorithm = info.algorithm)

binfo.boundaries_x[1], binfo.boundaries_y[1]   # outline of the first cluster (µm), closed
sinfo.area                                     # µm², one value per cluster
sinfo.min_e2e_dists                            # distance to the nearest other cluster (µm)
```

## The outline

[`boundary_cluster`](@ref) outlines one set of points, like MATLAB's `boundary(x, y, shrink)`.
It keeps the Delaunay triangles whose circumradius is at most an alpha radius (an alpha
shape; Edelsbrunner et al. 1983) and returns the outer ring. `shrink` places the alpha radius
between two ends:

- `shrink = 0` keeps every triangle, which gives the convex hull;
- `shrink = 1` takes the smallest radius at which the triangles still form one piece that
  reaches every point.

Between them the alpha radius is a quantile of the triangle radii from that smallest radius
up. The outline therefore always holds the whole cluster, for any `shrink`.

What to expect of the area:

- An outline runs through the outermost points, so its area is below that of the region the
  points fill, more so for few points. For points spread evenly over a disc, the median area
  at `shrink = 0.5` is 61% of the disc with 30 points, 85% with 200 and 94% with 1000.
- A bay in the cluster is followed only when the points are dense enough to show it. For a
  C-shaped cluster at `shrink = 0.5` the outline closes the opening with 30 points and
  follows it with 200.
- Voids are not cut out: a ring-shaped cluster has the area of its outer ring.
- One point far from the rest raises the radius for the whole cluster, because the outline has
  to reach it. `min_points` and `eps_nm` of the clustering decide which points belong.

## Several datasets

`BoundaryClustersConfig(per_dataset = true)` is the default, as for [`cluster`](@ref): ids
restart in each dataset, and `(dataset, id)` names a cluster. When `cluster` was called with
`per_dataset = false`, use `false` here too. Distances between clusters are taken within a
dataset only, unless the datasets were pooled.

## Statistics

[`ClusterBoundaryStatisticsInfo`](@ref) lists every field. In short, per cluster:

| Field | Meaning |
|---|---|
| `area`, `perimeter` | of the outline (µm², µm); also `…Convex` (hull) and `…Tight` (`shrink = 1`) |
| `equiv_radius` | `sqrt(area / π)` (µm) |
| `compactness` | `4π·area / perimeter²` |
| `circularity` | `4π·areaTight / perimeterConvex²` |
| `convexity` | `perimeterConvex / perimeterTight` |
| `solidity` | `areaTight / areaConvex` |
| `center`, `n_pts_per_cluster`, `n_pts_per_area` | mean position (µm), number of points, points per µm² |
| `sigma_actual` | standard deviation about the center, per axis (µm); σ for a Gaussian cluster |
| `cluster_width` | largest distance between two points (µm) |
| `nn_within_clusters` | nearest-neighbor distance of each point within its cluster (µm) |
| `min_c2c_dists`, `min_e2e_dists` | distance to the nearest other cluster, between centers and between hulls (µm) |

The four shape descriptors are 1 for a disc and smaller otherwise. For another convex shape
`convexity` and `solidity` are 1 too, and `compactness` and `circularity` are not: 0.79 for a
square. The tight outline is ragged, so they stay below 1 for a round cluster too, and they scatter: over 20
simulated discs of 5000 points, `convexity` ran from 0.79 to 0.92. Compare clusters of similar
point counts.

A cluster whose points lie on one line or in one place has no area: `area`, `perimeter` and
what follows from them are `NaN`.

## Drawing

`plot_clusters` needs `CairoMakie` and `SMLMRender`:

```julia
using CairoMakie, SMLMRender
fig = plot_clusters(smld, smld_out, ClusterPlotConfig(boundaries = binfo, filename = "clusters.png"))
```

`examples/boundary_cluster_driver.jl` runs the whole chain from the command line, on
simulated clusters or on a saved SMLD.

## References

- Edelsbrunner, H., Kirkpatrick, D. & Seidel, R. "On the shape of a set of points in the
  plane." *IEEE Trans. Inform. Theory* **29**, 551–559 (1983).
- Wooten, Z. T., Yu, C., Court, L. E. & Peterson, C. B. "Predictive modeling using shape
  statistics for interpretable and robust quality assurance of automated contours in
  radiation treatment planning." [PMC10091357](https://pmc.ncbi.nlm.nih.gov/articles/PMC10091357/)
  (the shape descriptors).
