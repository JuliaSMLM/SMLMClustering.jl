# Voronoi

Density clustering of 2D SMLM localizations by the area of their Voronoi cells. The idea
comes from SR-Tesseler
([Levet et al., Nature Methods 2015](https://doi.org/10.1038/nmeth.3579)). The default rule is
another one and gives other clusters; SR-Tesseler's is the second choice, see
[The rule of SR-Tesseler](@ref "The rule of SR-Tesseler"). It is a `cluster`
labeling backend selected by dispatch on a `VoronoiConfig`, returning a labeled SMLD and a
`ClusterInfo` with `algorithm = :voronoi`.

![Voronoi density and the clusters of dense cells](../assets/voronoi_density.png)

*Left: per-emitter Voronoi density (bright = dense). Right: dense cells, grouped by
shared cell sides, form the clusters; sparse points (gray) are noise (default rule).*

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

This is the default rule, `rule = :cell`.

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

## The rule of SR-Tesseler

`VoronoiConfig(rule = :sr_tesseler)` finds clusters by the rule of SR-Tesseler
([Levet et al. 2015](https://doi.org/10.1038/nmeth.3579)). The default, `rule = :cell`, is
the one described above. They differ in two steps:

| step | `rule = :cell` | `rule = :sr_tesseler` |
|---|---|---|
| density of a localization | one over the area of its own cell | localizations in the cell and all neighboring cells, over their summed area |
| joining | dense cells that share a side | Delaunay triangles that share a side and whose three corners are all dense |

In both, the density has to exceed `density_factor` times the mean density, the number of
localizations over the area of their convex hull. A localization at which two clusters of
triangles touch belongs to the larger one; the smaller one becomes noise if that leaves it
fewer than `min_points`.

**What to expect of it.** All numbers are from simulated points, with the defaults for the
other settings.

- Taking the density over the neighbors evens out the chance differences between single
  cells, so fewer clusters appear where there are none: 14 against 138 in a field of 20,000
  evenly spread random points (means of 20 fields).
- Round clusters of 30 points, with a standard deviation of 20 or 50 nm, were found about equally
  often with both rules on a background of 10 to 200 points per µm² (96 to 100% of them), and 3 to
  13% of all points were in a cluster under one rule only. So say which rule was used.
- Weak clusters are found less often: with a standard deviation of 50 nm on 800
  points per µm², 17% of them against 35%.
- **Clusters along a straight border of the field are often joined.** The triangulation has
  long thin triangles there, whose corners can lie in two clusters. Of 100 pairs of neighbors
  1.2 µm apart on the border, each of 60 points with a standard deviation of 30 nm, 80 to 89 got
  one label at a background of 0.5 to 10 points per µm², 64 at 50 and 20 at 200; with
  `rule = :cell` at most 10 in the same fields, which hold 101 clusters each. Clusters 1 µm inside the border
  were kept apart with both rules, up to 3 pairs of 100 at the two sparsest backgrounds. The
  joining is part of the rule of SR-Tesseler, so it is kept.

**What the SR-Tesseler program does otherwise**, as read in its
[source code of February 2020](https://github.com/flevet/SR-Tesseler/tree/8ec779c059ab9572a691b0996a3d8f15a3c08e85):

- It cuts the cells roughly at the image, a rectangle from zero to the largest coordinates, and
  takes the mean density over it, or over regions that the user draws. Where localizations fill
  the field from zero on, this is close to the convex hull. We ported these steps from the source
  and compared: 0.05 to 1.9% of the points were in a cluster in one of the two only. With the same
  cells and the same mean density all clusters were identical, apart from the localizations at
  which two touch. The program itself was not run.
- Where localizations do not fill the image (a cell in its middle, or coordinates that start far
  from zero), its mean density is lower and it joins much more. In a round cell of evenly spread
  points, 10 µm wide and centered at (10, 10) µm, the ported steps put 82% of the points in
  clusters, and `VoronoiConfig` 0.3%.
- It can look for clusters inside the clusters found this way, which it calls objects, with a
  second threshold from the mean density inside them. `rule = :sr_tesseler` is the first step only.
- It keeps clusters of more than its smallest number of localizations, so its setting 5 is
  `min_points = 6` here.
- By default it also drops clusters whose triangles cover less than a smallest area.
  `VoronoiConfig` has no such setting.
- It counts a localization at which two clusters touch in both of them.

## Configuration

`VoronoiConfig` is a `Base.@kwdef` struct; every field has a default, so you only
set what you want to change.

| field | default | unit | meaning |
|---|---|---|---|
| `rule` | `:cell` | — | `:cell`, or `:sr_tesseler` for the [rule of SR-Tesseler](@ref "The rule of SR-Tesseler") |
| `density_factor` | `2.0` | — | density threshold multiplier $f$; a point is dense when its density is above $f$ times the mean density (with `:cell`: its cell area `< mean_area / density_factor`). Higher → stronger density required → fewer dense points. Must be `> 0` |
| `min_points` | `5` | count | minimum cluster size; connected groups smaller than this become noise. Must be `≥ 1` |
| `use_3d` | `false` | bool | must be `false` — 3D Voronoi clustering is not supported (see caveats) |
| `per_dataset` | `true` | bool | cluster within each dataset independently, so `(dataset, id)` uniquely identifies a cluster across a multi-dataset SMLD |
| `remove_unclustered` | `false` | bool | if `true`, drop noise emitters (`id == 0`) from the returned SMLD |

```julia
using SMLMClustering

cfg = VoronoiConfig(
    rule               = :cell, # or :sr_tesseler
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
- `info::ClusterInfo` — run summary with `algorithm = :voronoi` for both rules. Useful fields:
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
- **Clusters on the edge of the field.** With `rule = :cell` and few localizations between them,
  clusters along a straight border can still get one label, because cells cut by the border are
  small and count as dense. It depends on the background and on how many clusters the field
  holds: of 100 simulated pairs of neighbors 1.2 µm apart on the border, none to one were joined
  with a background of 10 µm⁻². With 0.5 to 1 µm⁻² 46 to 62 were when a field of 10×10 µm held
  only the pair, and at most 10 in fields with 20 or more clusters per 100 µm² (up to 0.4.4
  nearly all were).
  With `rule = :sr_tesseler` most are, see above.
- **Points without clusters still give small ones.** Cell areas of evenly spread random
  points vary, and some small cells touch by chance. With the defaults, about 5% of such
  points end up in clusters of 5 to 16, about one cluster for every 150 points (simulated
  fields of 2000 to 30,000 points). A `density_factor` of 3 left a tenth of them, a `min_points`
  of 20 none, and `rule = :sr_tesseler` with the defaults about a tenth. Run a random field of the same size and density to see what the settings give.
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
  [doi:10.1038/nmeth.3579](https://doi.org/10.1038/nmeth.3579) — the origin of the idea, and
  of `rule = :sr_tesseler`.
- [DelaunayTriangulation.jl](https://github.com/JuliaGeometry/DelaunayTriangulation.jl)
  — the pure-Julia (2D) Delaunay/Voronoi engine used to build the tessellation and
  adjacency graph.
