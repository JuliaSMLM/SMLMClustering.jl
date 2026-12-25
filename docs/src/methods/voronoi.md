# Voronoi

Density clustering of 2D SMLM localizations by the area of their Voronoi cells. The idea
comes from SR-Tesseler
([Levet et al., Nature Methods 2015](https://doi.org/10.1038/nmeth.3579)), but the rule is
another one and gives other clusters: see
[Difference from SR-Tesseler](@ref "Difference from SR-Tesseler"). It is a `cluster`
labeling backend selected by dispatch on a `VoronoiConfig`, returning a labeled SMLD and a
`ClusterInfo` with `algorithm = :voronoi`.

![Voronoi density and the clusters of dense cells](../assets/voronoi_density.png)

*Left: per-emitter Voronoi density (bright = dense). Right: dense cells, grouped by
shared cell sides, form the clusters; sparse points (gray) are noise.*

## Concept

Every localization is assigned a Voronoi cell — the region of the plane closer to
that localization than to any other. A small cell means the point sits in a
crowded neighborhood, so **small cell area is a direct proxy for high local
density**. A point is called *dense* when its cell area falls below a threshold
derived from the group mean, and dense points whose cells share a side
are agglomerated into clusters. There is no length scale to calibrate (no `eps`,
no bandwidth): the only knob is a dimensionless density multiplier, which makes
the method parameter-light and calibration-free.

## How it works

For a group of $n$ localizations the backend builds the Delaunay triangulation of
the coordinates and the dual Voronoi tessellation, clipped to the convex hull so
every generator $i$ has a finite cell of area $A_i$. The local density is the
reciprocal of the cell area,

```math
\rho_i = \frac{1}{A_i}.
```

The threshold is taken from the group's **mean cell area**,

```math
\bar{A} = \frac{1}{n} \sum_{i=1}^{n} A_i,
```

and a point is classified as *dense* when its cell is smaller than the mean area
divided by the density multiplier $f$ (`density_factor`):

```math
A_i < \frac{\bar{A}}{f}.
```

Equivalently, in density terms, $\rho_i > f \cdot \bar{A}^{-1}$ — the local
density must exceed $f$ times the density corresponding to the mean area. Larger
$f$ demands a smaller cell (higher density) to qualify, so fewer points pass.

Clusters are then the **connected components of the dense points over neighboring
cells**: starting from each unlabeled dense point, the search walks to dense points
whose clipped cells share a side with it, one component at a time. Cells that would
meet only outside the convex hull are not neighbors; up to 0.4.4 they were, and clusters
along a straight border of the field merged over micrometers. Each raw component whose
size is at least `min_points` becomes a cluster; smaller components are relabeled noise (`id = 0`).
Surviving clusters are renumbered compactly `1..K` within the group.

## Difference from SR-Tesseler

Both methods call a localization dense when its density is above a multiple (2 by default
here) of the mean density, and join dense localizations that are neighbors. They differ in three
steps (SR-Tesseler as read in its
[source code of February 2020](https://github.com/flevet/SR-Tesseler/tree/8ec779c059ab9572a691b0996a3d8f15a3c08e85)):

| step | `VoronoiConfig` | SR-Tesseler |
|---|---|---|
| density of a localization | one over the area of its own cell | localizations in the cell and all neighboring cells, over their summed area |
| mean density | localizations over the area of their convex hull | localizations over the area of the image, or of a chosen region |
| joining | dense cells that share a side | Delaunay triangles that share a side and whose three corners are all dense |

SR-Tesseler also has a smallest area for a cluster, which `VoronoiConfig` does not.

Taking the density over the neighbors evens out the chance differences between single
cells, so the rule of SR-Tesseler finds fewer clusters where there are none. In simulated
fields of 20,000 evenly spread random points it gave 11 clusters and `VoronoiConfig` 145
(both rules run by us on the same cells, with a smallest cluster of 5 points and no smallest
area; the SR-Tesseler program itself was not run). In simulated fields with clusters of 30
points on a background of 10 to 800 points per µm², 3 to 13% of all points were in a cluster
under one rule only. So do not report clusters of `VoronoiConfig` as those of SR-Tesseler.

## Configuration

`VoronoiConfig` is a `Base.@kwdef` struct; every field has a default, so you only
set what you want to change.

| field | default | unit | meaning |
|---|---|---|---|
| `density_factor` | `2.0` | — | density threshold multiplier $f$; a point is dense when its cell area `< mean_area / density_factor`. Higher → stronger density required → fewer dense points. Must be `> 0` |
| `min_points` | `5` | count | minimum cluster size; connected groups smaller than this become noise. Must be `≥ 1` |
| `use_3d` | `false` | bool | must be `false` — 3D Voronoi clustering is not supported (see caveats) |
| `per_dataset` | `true` | bool | cluster within each dataset independently, so `(dataset, id)` uniquely identifies a cluster across a multi-dataset SMLD |
| `remove_unclustered` | `false` | bool | if `true`, drop noise emitters (`id == 0`) from the returned SMLD |

```julia
using SMLMClustering

cfg = VoronoiConfig(
    density_factor     = 2.0,   # density threshold multiplier
    min_points         = 5,     # minimum cluster size
    per_dataset        = true,
    remove_unclustered = false,
)

(smld_out, info) = cluster(smld, cfg)
```

## Output & interpretation

`cluster(smld, cfg)` returns a tuple `(smld_out, info)`:

- `smld_out` — a fresh `BasicSMLD` (the input is **not** mutated; emitters are
  deep-copied). Each emitter's `id` carries its label: `0` for noise, `1..K` for
  clusters. With `remove_unclustered = true`, noise emitters are dropped from
  `smld_out` entirely.
- `info::ClusterInfo` — run summary with `algorithm = :voronoi`. Useful fields:
  `n_locs_in`, `n_clustered` (emitters with `id > 0`), `n_noise` (`id == 0`),
  `n_clusters`, `cluster_sizes` (in cluster-id order, dataset after dataset), and
  `elapsed_s`.

```julia
(smld_out, info) = cluster(smld, VoronoiConfig(density_factor = 2.0))
println("$(info.n_clustered)/$(info.n_locs_in) clustered into $(info.n_clusters) clusters")
```

When `per_dataset = true`, labels are assigned independently per dataset, so a
given `id` only identifies a unique cluster together with its `dataset`.

## Notes & caveats

- **2D only.** Coordinates are taken from each emitter's `(x, y)` (in µm); the
  z-coordinate never participates. Setting `use_3d = true` raises an
  `ArgumentError` — DelaunayTriangulation.jl does not implement 3D Voronoi
  tessellation. For 3D data, use `DBSCANConfig` or `HierarchicalConfig` with
  `use_3d = true`.
- **Tiny groups become noise.** A tessellation needs at least 3 non-collinear
  points, so any group with fewer than 3 localizations is tagged all-noise
  (`id = 0`) and contributes no cluster. Coordinates are converted to `Float64`
  first, and the checks here and below apply to the converted values. A larger
  group whose localizations all lie on a straight line, or closer to one than
  about 1e-8 to 1e-7 of their span, has no cells that can be computed and raises
  an `ArgumentError`; so does a group whose coordinates are not finite, lie more
  than 1e150 from the middle of the group's range on either axis, or are nonzero
  but smaller than about 2^-200 (1e-60) of the group's span.
- **Exact duplicates are rejected.** A group containing exact-duplicate `(x, y)`
  coordinate pairs raises an `ArgumentError` (coincident generators have no cell
  between them; `0.0` and `-0.0` count as the same coordinate). Deduplicate input
  localizations before calling `cluster`.
- **Convex-hull clipping bias.** Cells are clipped to the convex hull of the
  generator set, so generators on the hull get cells smaller than their true
  infinite-plane area, and more of them count as dense than inside the field. This can bias the mean-area estimate on very small groups;
  for SMLM datasets with thousands of localizations the effect is second-order.
- **Clusters on the edge of the field.** With few localizations between them, clusters
  along a straight border can still get one label, because cells cut by the border are
  small and count as dense: of 100 simulated pairs of neighbors 1.2 µm apart on the border, 10, 8, 4
  and 0 were joined with a background of 0.5, 1, 3 and 10 µm⁻² (up to 0.4.4 nearly all were).
- **Points without clusters still give small ones.** Cell areas of evenly spread random
  points vary, and some small cells touch by chance. With the defaults, about 5% of such
  points end up in clusters of 5 to 16, about one cluster for every 150 points (simulated
  fields of 2000 to 30,000 points). A `density_factor` of 3 left a tenth of them, a `min_points`
  of 20 none. Run a random field of the same size and density to see what the settings give.
- **Localizations around a cell.** The threshold comes from the mean cell area, and a few
  localizations outside a cell have very large ones. In a simulated uniform cell of 4241
  localizations without clusters, 100 stray ones around it made 81% of the cell one
  cluster. Keep the localizations of the cell first: those with [`in_cell`](@ref) from
  `classify_emitters(smld, KdeValleyConfig())` had no cluster above 0.4% of the cell in four
  such simulations.
- **Scaling.** Cluster membership is governed by the *relative* density threshold
  `mean_area / density_factor`, not an absolute length, so the result is essentially
  invariant to a uniform global scaling of the coordinates within a group (up to
  triangulation degeneracies); only the density contrast between points matters.

## References

- Levet, F., Hosy, E., Kechkar, A., Butler, C., Beghin, A., Choquet, D. &
  Sibarita, J.-B. "SR-Tesseler: a method to segment and quantify localization-based
  super-resolution microscopy data." *Nature Methods* **12**, 1065–1071 (2015).
  [doi:10.1038/nmeth.3579](https://doi.org/10.1038/nmeth.3579) — the origin of the idea; its rule
  differs, see above.
- [DelaunayTriangulation.jl](https://github.com/JuliaGeometry/DelaunayTriangulation.jl)
  — the pure-Julia (2D) Delaunay/Voronoi engine used to build the tessellation and
  adjacency graph.
