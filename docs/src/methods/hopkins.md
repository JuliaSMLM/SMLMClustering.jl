# Hopkins statistic

A `cluster_statistics` backend, selected by `HopkinsConfig`, that measures the
**clustering tendency** of an unlabeled point set — whether the data is clustered
at all, before any cluster is actually formed. The statistic is sample-based and
uses a KDTree nearest-neighbor backend (`NearestNeighbors.jl`).

![Hopkins H: clustered versus uniform](../assets/hopkins.png)

*Hopkins H on clustered data (H → 1) versus spatially-uniform data (H ≈ 0.5).*

## Concept

Clustering *tendency* is a separate question from clustering itself. Algorithms
like DBSCAN will partition any input into clusters and noise; the Hopkins
statistic instead asks the prior question — is there structure worth clustering,
or is the point set indistinguishable from spatial randomness?

It answers this by comparing two sets of nearest-neighbor distances: the NN
distances of **real** data points to other real points, against the NN distances
of **uniformly-sampled synthetic** points (drawn from the same bounding box) to
the real data. When the data is clustered, real points sit close to their
neighbors (small real-to-real distances) while a uniform point typically lands in
empty space (large synthetic-to-data distances), driving the statistic toward 1.
When the data is itself uniform, the two distance sets look alike and the
statistic sits near 0.5.

## How it works

For each repeat, with $m$ = `n_samples` and the data living in $d$ dimensions
($d = 2$, or $d = 3$ when `use_3d = true`):

1. **Synthetic reference points.** Draw $m$ points uniformly in the per-group
   axis-aligned bounding box. For each reference point, let $u_i$ be its
   nearest-neighbor distance to the real data (a `k = 1` KDTree query).
2. **Sampled real points.** Draw $m$ real points without replacement from the
   data set. For each sampled point, let $w_i$ be its nearest-neighbor distance
   to the **other** real points, excluding itself (a `k = 2` KDTree query, taking
   the second-nearest, since the nearest neighbor of a data point in its own tree
   is itself at distance 0).

The Hopkins statistic for that repeat raises each distance to the **power $d$**
(the spatial dimension) and forms:

```math
H = \frac{\sum_{i=1}^{m} u_i^{\,d}}
         {\sum_{i=1}^{m} u_i^{\,d} + \sum_{i=1}^{m} w_i^{\,d}}
```

When the denominator $\sum u_i^{\,d} + \sum w_i^{\,d}$ is exactly 0, that repeat's
$H$ is `NaN`. The reported value is the mean of $H$ over the `random_repeats`
independent repeats.

## Configuration

`HopkinsConfig <: AbstractStatisticsConfig`:

| field | default | unit | meaning |
|---|---|---|---|
| `n_samples` | `20` | — | number of reference / sampled points $m$ per repeat; if it exceeds a group's point count (inside `region`, when one is given), that group returns `NaN` (not an error, as long as the coordinates are valid: finite and at most 1e150 from the middle of their range on each axis; otherwise `ArgumentError`) |
| `random_repeats` | `1` | — | number of independent repeats to average; higher reduces variance at linear cost |
| `seed` | `nothing` | — | when set (`Int`), seeds an internal `Xoshiro` for reproducibility; when `nothing`, uses the global RNG |
| `use_3d` | `false` | — | include the z-coordinate and use $d = 3$ in the formula |
| `per_dataset` | `true` | — | when `true`, compute Hopkins per dataset and report the across-dataset mean as `statistic`; when `false`, pool all emitters into a single $H$ |
| `region` | `nothing` | — | observation window (2D): reference points are drawn inside it and localizations outside it are left out. `nothing` = data bounding box; a polygon `Vector{NTuple{2,Float64}}`; a multi-cell mask `Vector{CellPolygon}` = inside its cells, outside their holes, for each dataset only the cells it fills (see the notes); `:metadata` = read `smld.metadata["edge_cells"]`, or failing that `smld.metadata["edge_outer_polygon"]` (written by `classify_emitters`); `Dict(dataset_id => polygon)` or `Dict(dataset_id => mask)` = one region per dataset. Every polygon and ring needs at least 3 finite vertices, and whenever a group is sampled (one too small returns `NaN` first) the region's bounding box and the data must together be finite and at most 1e150 from the middle of their range on each axis (`ArgumentError` otherwise). Incompatible with `use_3d = true` |

Validated at dispatch entry: `n_samples ≥ 1` and `random_repeats ≥ 1`, else an
`ArgumentError` is raised.

```julia
using SMLMClustering

cfg = HopkinsConfig(
    n_samples      = 50,    # reference / sampled point count per repeat
    random_repeats = 10,    # average over independent repeats
    seed           = 1,     # RNG seed for reproducibility
    use_3d         = false,
    per_dataset    = true,  # per-dataset H in extras + across-dataset mean as statistic
)

(_, info) = cluster_statistics(smld, cfg)

println("Hopkins H = ", round(info.statistic, digits = 3))
per_ds = info.extras[:hopkins_per_dataset]   # Vector{Float64}, one H per dataset
println("per-dataset H = ", per_ds)
```

## Output & interpretation

`cluster_statistics` returns `(smld, info::ClusterStatisticsInfo)`. The SMLD is
passed through unchanged — the Hopkins backend reads coordinates only and writes
nothing back.

- `info.statistic` — the Hopkins $H$. When `per_dataset = true` this is the mean
  over datasets with a non-`NaN` result (`NaN` only if every dataset is `NaN`);
  when `per_dataset = false` it is the single pooled $H$.
- `info.statistic_name` and `info.algorithm` are both `:hopkins`.
- `info.extras[:hopkins_per_dataset]` — a `Vector{Float64}` holding the per-dataset
  $H$: entry `d` is dataset `d`, `NaN` for one without localizations. This key is present only when
  `per_dataset = true`; with `per_dataset = false` the `extras` dictionary is
  empty.

Reading the value:

| $H$ | meaning |
|---|---|
| $\approx 0.5$ | data is statistically indistinguishable from uniform spatial randomness (Poisson) |
| $\to 1.0$ | strong clustering tendency |
| $\to 0.0$ | regular / lattice-like (anti-clustering, even spacing) |

**Edge cases** return `NaN` for the affected group rather than erroring (a group
whose coordinates break the package's coordinate rule, NaN, Inf or more than 1e150
from the middle of their range, raises `ArgumentError` instead, whatever its size):

- an **empty group** (no emitters in that dataset),
- **`n_samples > n_points`** for the group (or fewer than 2 points), counting only the
  points inside `region` when one is given,
- a **zero-extent bounding box** — all points coincident along some axis, so
  uniform sampling is degenerate.

With `per_dataset = true`, a `NaN` group is recorded in
`extras[:hopkins_per_dataset]` and excluded from the `statistic` mean.

## Notes & caveats

- **Observation window (the `region` field).** Hopkins is **window-sensitive** — its
  null is "uniform *within a stated window*", and the reference points define that
  window. The default window is the data bounding box, so data that is uniform but
  confined to a **non-convex boundary** (e.g. a cell) reads as falsely *clustered*:
  bbox references fall in the empty corners, far from any data, inflating $H$. Pass a
  `region` polygon or cell mask (or `:metadata` to use EdgeClassify's `edge_cells`,
  falling back to `edge_outer_polygon`) to
  sample both kinds of points inside the actual domain and recover the correct null:

  ```julia
  smld_out, _ = classify_emitters(smld, KdeValleyConfig())
  _, info = cluster_statistics(smld_out, HopkinsConfig(region = :metadata))
  ```

  Up to 0.4.5 the region held only the reference points, and a real point could be drawn
  outside it: 1 % of localizations around a simulated uniform cell brought $H$ down from
  0.50 to 0.35, and 5 % to 0.27.
- **Several datasets and one mask.** `classify_emitters` makes one mask from all datasets.
  When they are different fields, it also has the cells of the others, where a dataset has
  no localizations, and up to 0.4.5 evenly filled cells side by side read 1.0. Each dataset
  is now measured in the cells it fills: a cell where its density is below a tenth of that
  in the cell with most of its localizations is left out. This also leaves out a cell of
  the same field that is more than ten times dimmer. A background of about a tenth of the
  cell's density or more fills the other datasets' cells too, and evenly filled cells then
  read too high (0.66 to 0.73 in simulated fields with 12 to 20 %): give each dataset its own
  mask, as below.

  It cannot separate cells that **overlap** in coordinates, as when every field has its cell
  in the middle: they become one cell of the joint mask, and evenly filled cells still read
  too high (up to 1.0 for simulated cells of 6 µm shifted by 1 to 5 µm). Give each field its
  own mask:

  ```julia
  using SMLMData
  masks = Dict(d => classify_emitters(@filter(smld, dataset == d), KdeValleyConfig())[2].cells
               for d in unique(e.dataset for e in smld.emitters))
  _, info = cluster_statistics(smld, HopkinsConfig(region = masks))
  ```
- **Sampling variance.** $H$ is a Monte-Carlo estimate: each call draws random
  reference and sample points, so successive runs differ. Raise `random_repeats`
  to average the variance down (linear cost), and set `seed` to make a run
  bit-for-bit reproducible.
- **Rounding.** Reference points are drawn and tested in the data's own
  coordinates, so their precision is that of the coordinates. A reference point
  within rounding of a region edge (about 1e-16 of the coordinates) can be
  admitted or rejected depending on the polygon's vertex order, and a group or
  region smaller than about 1e-14 of its distance from zero is sampled coarsely or
  not at all (`NaN`). The first needs a reference point within rounding of an
  edge; for the second, a 10 µm field would have to sit about 1e9 m from zero.
  Both assume lengths above the package's lower limit of about 1e-150 µm (see
  `cluster`), below which the arithmetic itself can underflow.
- **`n_samples` relative to group size.** `n_samples` must not exceed the number
  of points in a group; oversized requests yield `NaN` for that group. Smaller
  $m$ gives a noisier estimate, so pair small samples with more repeats.
- **A handful of localizations.** The value 0.5 for no clustering holds for many
  localizations. With few, the default window is their own bounding box, which their
  outermost ones touch, and $H$ comes out too low, however many repeats: two localizations
  give at most 1/3.
- **2D / 3D.** The default is 2D ($d = 2$); set `use_3d = true` to include the
  z-coordinate and use $d = 3$ in both the KDTree queries and the distance power.

## References

- Hopkins, B. and Skellam, J. G. (1954). "A new method for determining the type
  of distribution of plant individuals." *Annals of Botany*, 18(2), 213–227.
