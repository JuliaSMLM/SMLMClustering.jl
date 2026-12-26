# SMLMClustering — API Overview

LLM-parseable API reference. Kept in sync with source by hand; authoritative
source is the docstrings in `src/`. See `README.md` for user-facing narrative.

---

## Entry points

The package exposes three parallel entry points:
- **`cluster(smld, cfg)`** — labeling backends (DBSCAN, precision DBSCAN, HDBSCAN, hierarchical, Voronoi, MRF density, point hysteresis). Writes per-emitter cluster labels onto a deep-copied SMLD.
- **`cluster_statistics(smld, cfg)`** — read-only spatial-statistic backends (Hopkins, ...). Returns the input SMLD reference unchanged.
- **`classify_emitters(smld, cfg)`** — edge / membrane / interior classification. Returns a new SMLD carrying the cell mask in its metadata.

See "Sibling entry point — `cluster_statistics`" below for the full asymmetry table.

### `cluster(smld, cfg) -> (smld_out, info)`

**Signature:** `cluster(smld::SMLMData.BasicSMLD, cfg::AbstractClusterConfig) -> (SMLMData.BasicSMLD, ClusterInfo)`

**What it does:** Clusters the localizations in `smld` using the algorithm selected
by the concrete type of `cfg`. Writes per-emitter cluster labels to `emitter.id`
on the **output** SMLD (`0` = noise, `1..K` = cluster, local to each dataset when
`per_dataset=true`). Returns a tuple of the output SMLD and a `ClusterInfo` summary.

**Side effects:** None. The input `smld` is not modified — each backend deep-copies
the input emitters at entry and writes labels onto the copy. When
`cfg.remove_unclustered = true` the returned SMLD contains only the clustered
emitters from that copy; otherwise it contains all emitters from the copy.

**Dispatch:** Concrete config types dispatch to their backend. Passing an unsupported
`AbstractClusterConfig` subtype raises an error naming the supported backends.

---

## Config types

### `AbstractClusterConfig <: SMLMData.AbstractSMLMConfig`

Abstract supertype. Every backend defines a concrete `*Config` subtype.

Shared fields expected on every concrete subtype:

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `min_points` | `Int` | `5` | Minimum cluster size (HDBSCAN: core-distance neighbor count; `min_cluster_size` sets the size) |
| `use_3d` | `Bool` | `false` | Include z-coordinate |
| `per_dataset` | `Bool` | `true` | Cluster within each dataset independently |
| `remove_unclustered` | `Bool` | `false` | Drop noise emitters from output |

---

### `DBSCANConfig <: AbstractClusterConfig`

**Source:** `src/backends/dbscan.jl`
**Algorithm:** classical DBSCAN (Ester et al. 1996) in two passes over one KD-tree (threaded core count, then clusters grown from core points in index order); same core and border rules as `PrecisionDBSCANConfig`
**Library:** NearestNeighbors.jl (KD-tree range queries)

**Fields:**

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `eps_nm` | `Float64` | (required) | Neighborhood radius in **nm**; converted to μm internally |
| `min_points` | `Int` | `5` | Core-point threshold and minimum cluster size |
| `use_3d` | `Bool` | `false` | 2D (`x,y`) or 3D (`x,y,z`) clustering |
| `per_dataset` | `Bool` | `true` | Per-dataset namespacing |
| `remove_unclustered` | `Bool` | `false` | Drop noise emitters |

**Validation:** `eps_nm > 0`, `min_points >= 1`.

**Scalability:** KD-tree range queries, O(n) memory; time grows with the number of pairs within eps. Suitable for large datasets.

**Supports 3D:** yes.

**Constructor:**
```julia
DBSCANConfig(eps_nm=50.0)
DBSCANConfig(eps_nm=100.0, min_points=3, use_3d=true)
```

---

### `HDBSCANConfig <: AbstractClusterConfig`

**Source:** `src/backends/hdbscan.jl`
**Algorithm:** HDBSCAN* (hierarchical density clustering): core / mutual-reachability distances → MST → condensed tree → stability-based flat extraction
**Library:** pure-Julia implementation (NearestNeighbors.jl for the kNN)

**Fields:**

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `min_points` | `Int` | `5` | core-distance neighbor count *k* (density-smoothing scale) |
| `min_cluster_size` | `Int` or `Nothing` | `nothing` | minimum cluster size in the condensed tree; falls back to `min_points` when `nothing` |
| `knn_graph_k` | `Int` | `30` | nearest neighbors stored per point for building the MST; affects speed only, not the clusters |
| `cluster_selection_method` | `Symbol` | `:eom` | flat extraction: `:eom` (excess of mass) or `:leaf` |
| `allow_single_cluster` | `Bool` | `false` | allow the root to be selected as a single cluster |
| `halo_trim_frac` | `Float64` | `0.10` | trim weakly-attached halo points (fell near a cluster's birth) to noise so members track the cluster's physical extent; `0` disables (raw HDBSCAN* subtree labels) |
| `use_3d` | `Bool` | `false` | 2D (`x,y`) or 3D (`x,y,z`) clustering |
| `per_dataset` | `Bool` | `true` | Per-dataset namespacing |
| `remove_unclustered` | `Bool` | `false` | Drop noise emitters |

**Validation:** `min_points >= 1`, `knn_graph_k >= 1`, `cluster_selection_method ∈ {:eom, :leaf}`, and an effective `min_cluster_size >= 2` (after the `nothing → min_points` fallback).

**Returned metadata:** `smld_out.metadata["hdbscan_cluster_persistence"]` and `["hdbscan_cluster_lambda_birth"]` — per-cluster, concatenated across datasets in `per_dataset` order.

**Supports 3D:** yes.

**Constructor:**
```julia
HDBSCANConfig()
HDBSCANConfig(min_points=8, min_cluster_size=20)
```

---

### `HierarchicalConfig <: AbstractClusterConfig`

**Source:** `src/backends/hierarchical.jl`
**Algorithm:** Agglomerative hierarchical clustering via `Clustering.hclust` + `Clustering.cutree`
**Library:** Clustering.jl

**Fields:**

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `cut_threshold` | `Union{Float64,Nothing}` | `nothing` | Dendrogram cut height; **unit depends on linkage** (see caveat) |
| `n_clusters` | `Union{Int,Nothing}` | `nothing` | Cut into exactly K clusters; mutually exclusive with `cut_threshold` |
| `linkage` | `Symbol` | `:ward` | `:single`, `:complete`, `:average`, or `:ward` |
| `min_points` | `Int` | `5` | Sub-threshold clusters relabeled noise |
| `use_3d` | `Bool` | `false` | 2D or 3D clustering |
| `per_dataset` | `Bool` | `true` | Per-dataset namespacing |
| `remove_unclustered` | `Bool` | `false` | Drop noise emitters |

**Validation:** exactly one of `cut_threshold` / `n_clusters` set (both-or-neither →
`ArgumentError`), `cut_threshold > 0` when set, `n_clusters >= 1` when set,
`min_points >= 1`, `linkage` in `(:single, :complete, :average, :ward)`.

**Scalability:** O(n²) pairwise distance matrix per group. Prefer `DBSCANConfig` for
groups with ≫10,000 localizations.

**Supports 3D:** yes.

**`cut_threshold` unit convention:** for distance-based linkages (`:single`,
`:complete`, `:average`) the value is in **nanometers** and is converted to μm
internally (`h = cut_threshold / 1000.0`). For `:ward` the value is a height in **μm**,
passed through without conversion: joining clusters of n and m points with centroids a
distance d apart has height `d·√(2nm/(n+m))`, so it grows with cluster size and is not
a spacing between points. `n_clusters` is usually the cleaner choice for Ward.

**Constructor:**
```julia
HierarchicalConfig(cut_threshold=200.0, linkage=:single)  # distance-based, nm
HierarchicalConfig(n_clusters=3, linkage=:ward)           # Ward, by count
```

---

### `MRFDensityClusterConfig <: AbstractClusterConfig`

**Source:** `src/backends/mrf_density.jl`
**Algorithm:** local density → soft regime unaries → multi-class Potts MRF (ICM) → CC on foreground
**Library:** DelaunayTriangulation.jl, NearestNeighbors.jl, Statistics

Adaptive-density clustering for data with multiple density regimes (e.g.
tight ~25 nm aggregates next to μm-scale extended structure). The MRF
smoothness term enforces spatial coherence: borderline middle points stay
foreground, isolated tight knots in a low-density sea get demoted to
background. No global ε, no per-dataset density tuning.

**Fields:**

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `n_regimes` | `Int` | `2` | Number of density regimes (lowest = noise/background) |
| `regime_thresholds` | `Union{Nothing, AbstractVector{Float64}}` | `nothing` | Optional explicit log-density thresholds (length `n_regimes - 1`, sorted asc); hard-bins labels and bypasses GMM. `calibrate_regime_thresholds(smld; density_estimator=:knn, density_k=20, per_dataset=true, ...)` fits them |
| `regime_gaussians` | `Union{Nothing, NamedTuple}` | `nothing` | Optional calibrated `(means, vars, weights)` Gaussian emissions in log-density space; bypasses GMM while preserving soft unaries. `calibrate_regime_gaussians(smld; per_dataset=true, ...)` fits them, with the densities of each dataset measured by itself. Both calibrations default to `:knn` and this config to `:voronoi`; they carry their settings, and `cluster` warns when the config's differ |
| `density_estimator` | `Symbol` | `:voronoi` | Per-emitter density estimator: `:voronoi` or `:knn` |
| `density_k` | `Int` | `20` | k for `density_estimator=:knn` |
| `smoothness_lambda` | `Union{Nothing, Float64}` | `nothing` | MRF smoothness weight; when `nothing`, auto-tuned per group via MAD of unary range |
| `graph_kind` | `Symbol` | `:delaunay` | Neighbor graph: `:delaunay` (free, reuses tessellation) or `:knn` |
| `graph_k` | `Int` | `8` | k for kNN graph (used only with `graph_kind=:knn`) |
| `inference` | `Symbol` | `:icm` | MRF inference; only `:icm` supported in v1 |
| `icm_iters` | `Int` | `50` | Maximum ICM passes (early termination on convergence) |
| `min_points` | `Int` | `5` | Minimum cluster size after CC |
| `use_3d` | `Bool` | `false` | **Must be `false`** — 3D not supported |
| `per_dataset` | `Bool` | `true` | Run pipeline per dataset (independent GMM fit per cell) |
| `remove_unclustered` | `Bool` | `false` | Drop noise emitters |

**Validation:** `n_regimes >= 2`, at most one of `regime_thresholds` /
`regime_gaussians` set, `regime_thresholds` (when set) length =
`n_regimes - 1`, sorted ascending and not `NaN`, `regime_gaussians` (when set) has sorted
finite means plus positive variances/weights, `density_estimator in
(:voronoi, :knn)`, `density_k >= 1`, `graph_kind in (:delaunay, :knn)`,
`inference === :icm`, `graph_k >= 1`, `icm_iters >= 1`, `min_points >= 1`,
`smoothness_lambda > 0` when set, `use_3d == false`.

**Scalability:** dominated by Voronoi tessellation (O(n log n)) and ICM
passes (O(`icm_iters` × n × `n_regimes` × avg-degree)). Comparable to
DBSCAN in practice for n up to 100k per group.

**Supports 3D:** no. `use_3d = true` raises `ArgumentError` directing users
to `DBSCANConfig` or `HierarchicalConfig`.

**Output metadata** (in `smld_out.metadata`):

| Key | Type | Meaning |
|-----|------|---------|
| `"mrf_regime_per_emitter"` | `Vector{Int}` | Per-emitter regime 0..`n_regimes` (0 = ungroupable, 1 = lowest density, `n_regimes` = highest), in original emitter order |
| `"mrf_lambda_used"` | `Vector{Float64}` | Per-group λ actually used (auto or explicit); with `per_dataset`, entry `d` for dataset `d` (`NaN` for one without localizations) |
| `"mrf_regime_means"` | `Vector{Vector{Float64}}` | Per-group Gaussian means (sorted ascending, log-density space), in the same order. When hard `regime_thresholds` were provided, the per-group entry is filled with `NaN`s |

**Constructor:**
```julia
MRFDensityClusterConfig()                                          # 2-regime, GMM auto
MRFDensityClusterConfig(n_regimes = 3, min_points = 10)
MRFDensityClusterConfig(n_regimes = 3, regime_thresholds = [3.5, 5.0])
gaussians = calibrate_regime_gaussians(cal_smld; density_estimator = :knn)
MRFDensityClusterConfig(density_estimator = :knn, regime_gaussians = gaussians)
MRFDensityClusterConfig(graph_kind = :knn, graph_k = 12, smoothness_lambda = 0.5)
```

---

### `VoronoiConfig <: AbstractClusterConfig`

**Source:** `src/backends/voronoi.jl`
**Algorithm:** density clustering by the areas of Voronoi cells, with two rules:
- `:cell` (default): a point is dense when its own cell is smaller than the mean cell area
  over `density_factor`; dense points whose cells share a side form clusters
- `:sr_tesseler`, the rule of SR-Tesseler (Levet et al., Nat. Methods 2015): the density is
  taken over a cell and its neighbors, and Delaunay triangles with three dense corners form a
  cluster when they share a side; the clusters differ from those of `:cell`

**Library:** DelaunayTriangulation.jl

**Fields:**

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `rule` | `Symbol` | `:cell` | `:cell` or `:sr_tesseler` |
| `density_factor` | `Float64` | `2.0` | Density threshold multiplier (dense ⟺ density > factor × mean density) |
| `min_points` | `Int` | `5` | Minimum cluster size |
| `use_3d` | `Bool` | `false` | **Must be `false`** — 3D not supported |
| `per_dataset` | `Bool` | `true` | Per-dataset namespacing |
| `remove_unclustered` | `Bool` | `false` | Drop noise emitters |

**Validation:** `rule in (:cell, :sr_tesseler)`, `density_factor > 0`, `min_points >= 1`, `use_3d == false` (raises
`ArgumentError` otherwise).

**Supports 3D:** no. `use_3d = true` raises `ArgumentError` directing users to
`DBSCANConfig` or `HierarchicalConfig`.

**Degenerate input handling:**
- Groups with fewer than 3 points: all emitters tagged noise (no tessellation).
- Groups with exact-duplicate (x,y) coordinates: `ArgumentError` raised before
  triangulation (deduplicate input first).

**Boundary note:** Cells are clipped to the convex hull; hull generators have
smaller-than-true cell areas, which can slightly bias mean-area estimates on small groups.

**Constructor:**
```julia
VoronoiConfig()
VoronoiConfig(density_factor=3.0, min_points=10)
VoronoiConfig(rule=:sr_tesseler)
```

---

### `PointHysteresisConfig <: AbstractClusterConfig`

**Source:** `src/backends/point_hysteresis.jl`
**Algorithm:** connected components of the support points on a kNN graph (linked when each is among the `graph_k` nearest of the other), gated by caller-supplied `seed` / `support` masks (density hysteresis)
**Library:** NearestNeighbors.jl

Unlike the other labeling backends, `cluster` for `PointHysteresisConfig` takes two
**required keyword masks**, computed upstream (e.g. from `LocalContrastFeature`):

```julia
cluster(smld, PointHysteresisConfig(); seed=seed_mask, support=support_mask)
```

A `support`-connected component becomes a cluster iff it contains at least one `seed`
point and has at least `min_points` members.

**Fields:**

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `graph_k` | `Int` | `20` | two points are linked when each is among the `graph_k` nearest of the other |
| `min_points` | `Int` | `100` | minimum component size to keep as a cluster |
| `use_3d` | `Bool` | `false` | 2D or 3D |
| `per_dataset` | `Bool` | `false` | Per-dataset namespacing |
| `remove_unclustered` | `Bool` | `false` | Drop noise emitters |

**Required keyword args (on `cluster`):** `seed::AbstractVector{Bool}` and `support::AbstractVector{Bool}`, each of length = number of emitters.

**Supports 3D:** yes.

**Constructor:**
```julia
PointHysteresisConfig(graph_k=20, min_points=50)
```

---

## Result type

### `ClusterInfo <: SMLMData.AbstractSMLMInfo`

**Source:** `src/types.jl`

**Fields:**

| Field | Type | Meaning |
|-------|------|---------|
| `n_locs_in` | `Int` | Input localization count |
| `n_clustered` | `Int` | Localizations with `id > 0` |
| `n_noise` | `Int` | Localizations with `id == 0` |
| `n_clusters` | `Int` | Distinct clusters formed |
| `cluster_sizes` | `Vector{Int}` | Size of cluster `k` at index `k`; length = `n_clusters` |
| `algorithm` | `Symbol` | `:dbscan`, `:precision_dbscan`, `:hdbscan`, `:hierarchical`, `:voronoi`, `:mrf_density`, or `:point_hysteresis` |
| `elapsed_s` | `Float64` | Wall-clock time of the `cluster` call (seconds) |

**`cluster_sizes` convention:** When `per_dataset = true`, sizes from all datasets are
concatenated in dataset-visit order. `cluster_sizes[k]` is the size of the k-th cluster
in that order; the mapping to `(dataset, id)` is not stored in `ClusterInfo` — reconstruct
from emitter `dataset` and `id` fields if needed.

**`show`:** `ClusterInfo(n_clustered/n_locs_in clustered, n_clusters clusters, algorithm=:X, T ms)`

---

## Label convention

- `emitter.id == 0` — noise / rejected
- `emitter.id == k` (k ≥ 1) — cluster k, local to the dataset

When `per_dataset = true`, `(emitter.dataset, emitter.id)` uniquely identifies a
cluster across a multi-dataset SMLD. The same `id` in different datasets refers to
different clusters. Cluster step writes labels into `emitter.id` and is designed to
run after FrameConnect / BaGoL (which use `track_id`, leaving `id` free).

---

## Package dependencies

| Package | Role |
|---------|------|
| `SMLMData` | `BasicSMLD`, emitter types, `AbstractSMLMConfig`, `AbstractSMLMInfo` |
| `Clustering` | `hclust`, `cutree` (hierarchical backend) |
| `DelaunayTriangulation` | Voronoi tessellation and neighboring cells (Voronoi/MRF backends) |
| `AdaptivePredicates` | Exact geometric predicates for EdgeClassify's built-in alpha-shape Delaunay |
| `NearestNeighbors` | KDTree neighbor queries (most backends and EdgeClassify) |
| `Random` | Seeded RNG (`Xoshiro`) for reproducible Hopkins repeats |
| `Statistics` | `median` for the Voronoi-density summary statistic |

---

## Sibling entry point — `cluster_statistics`

`cluster_statistics(smld, cfg) -> (smld, ClusterStatisticsInfo)` is a **read-only**
sibling to `cluster()` for spatial-statistic backends (clustering tendency, density
diagnostics, etc.). The two interfaces are intentionally asymmetric:

| Aspect | `cluster()` | `cluster_statistics()` |
|--------|-------------|------------------------|
| Writes labels? | Yes (`emitter.id`) | No |
| Input SMLD | Deep-copied | Pass-through (same reference) |
| Result info | `ClusterInfo` | `ClusterStatisticsInfo` |
| Abstract supertype | `AbstractClusterConfig` | `AbstractStatisticsConfig` |

Both return a `(smld, info)` tuple for ecosystem symmetry, but the SMLD returned
by `cluster_statistics` is `===` the input — no allocation, no mutation.

### `AbstractStatisticsConfig <: SMLMData.AbstractSMLMConfig`

Abstract supertype. Every spatial-statistic backend defines a concrete `*Config` subtype.

Shared fields expected on every concrete subtype:

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `use_3d` | `Bool` | `false` | Include z-coordinate |
| `per_dataset` | `Bool` | `true` | Compute per dataset and aggregate |

### `ClusterStatisticsInfo <: SMLMData.AbstractSMLMInfo`

**Source:** `src/types.jl`

**Fields:**

| Field | Type | Meaning |
|-------|------|---------|
| `n_locs_in` | `Int` | Input localization count |
| `statistic` | `Float64` | Primary scalar result |
| `statistic_name` | `Symbol` | Identifier for `statistic` (`:hopkins`, ...) |
| `algorithm` | `Symbol` | Backend identifier (`:hopkins`, ...) |
| `elapsed_s` | `Float64` | Wall-clock time (seconds) |
| `extras` | `Dict{Symbol,Any}` | Vector / supplementary outputs |

**Convention for vector-valued backends:** put a meaningful summary scalar in
`statistic` (mean, median, ...) and the full vector in `extras` under a
descriptive key. Hopkins per-dataset vector goes under `:hopkins_per_dataset`.

**`show`:** `ClusterStatisticsInfo(:name=value, n_locs_in=N, algorithm=:X, T ms)`

### `HopkinsConfig <: AbstractStatisticsConfig`

**Source:** `src/backends/hopkins.jl`
**Algorithm:** Hopkins clustering-tendency statistic (sample-based)
**Library:** NearestNeighbors.jl (KDTree)

**Fields:**

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `n_samples` | `Int` | `20` | Reference / sampled point count per repeat |
| `random_repeats` | `Int` | `1` | Independent repeats to average |
| `seed` | `Union{Int,Nothing}` | `nothing` | RNG seed for reproducibility |
| `use_3d` | `Bool` | `false` | Include z-coordinate |
| `per_dataset` | `Bool` | `true` | Compute per dataset and aggregate |
| `region` | `Nothing` / `Symbol` / polygon / `Vector{CellPolygon}` / `Dict{Int,polygon}` / `Dict{Int,Vector{CellPolygon}}` | `nothing` | observation window (2D): reference points are drawn inside it, localizations outside it are left out. `nothing` = data bbox; a `Vector{NTuple{2,Float64}}` = a polygon; a `Vector{CellPolygon}` = inside its cells, for each dataset those it fills (at least a tenth of the density of its main cell); `:metadata` = use `smld.metadata["edge_cells"]`, else `["edge_outer_polygon"]` (from `classify_emitters`); `Dict(dataset_id=>polygon or mask)` = per dataset, needed when datasets are different fields with overlapping cells. Corrects false "clustered" on non-convex domains; incompatible with `use_3d=true` |

**Validation:** `n_samples >= 1`, `random_repeats >= 1`, `n_samples <= n_points` per group (inside `region`, when one is given)
(violations within a group return NaN for that group rather than erroring).

**Returned info:**
- `statistic`: mean H across datasets when `per_dataset=true`, single H when `false`.
- `extras[:hopkins_per_dataset]`: `Vector{Float64}` of per-dataset H, entry `d` for dataset `d`, `NaN` for one without localizations (only populated when `per_dataset=true`).

**Interpretation:**
- `H ≈ 0.5` — uniform / Poisson-consistent
- `H → 1.0` — strong clustering tendency
- `H → 0.0` — anti-clustering / regular spacing

**Edge cases:** empty group / `n_samples > n_points` / degenerate (zero-extent)
bbox → group H is `NaN`. Aggregate `statistic` is the mean of non-NaN per-dataset
values; if all groups are NaN, `statistic` is NaN.

**Constructor:**
```julia
HopkinsConfig()
HopkinsConfig(n_samples=50, random_repeats=10, seed=1)
```

### `VoronoiDensityConfig <: AbstractStatisticsConfig`

**Source:** `src/backends/voronoi_density.jl`
**Algorithm:** Per-emitter Voronoi cell area → local density `ρᵢ = 1/Aᵢ`
**Library:** DelaunayTriangulation.jl, Statistics

**Fields:**

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `use_3d` | `Bool` | `false` | **Must be `false`** — 3D Voronoi not supported |
| `per_dataset` | `Bool` | `true` | Tessellate each dataset independently |

**Validation:** `use_3d == false` (raises `ArgumentError` directing to `VoronoiConfig` docstring otherwise).

**Returned info:**
- `statistic`: median density across all emitters that received a valid Voronoi cell (μm⁻²).
- `statistic_name`: `:median_density`.
- `algorithm`: `:voronoi_density`.
- `extras[:density_per_emitter]`: `Vector{Float64}` of length `n_locs_in`, in **original emitter order** (NOT grouped by dataset). Units: μm⁻². Emitters in groups smaller than 3 receive `NaN`.
- `extras[:area_per_emitter]`: `Vector{Float64}` of length `n_locs_in`, same ordering. Units: μm².

**Edge cases:**
- Groups with fewer than 3 points: those emitters receive `NaN` density and area; other groups proceed normally.
- Empty SMLD: empty per-emitter vectors, `statistic = NaN`.
- Group with exact-duplicate `(x, y)` coordinates: `ArgumentError` raised before triangulation (mirrors `VoronoiConfig`'s guard).

**Use case:** intended for downstream callers running their own thresholding on the per-emitter density (Otsu / GMM on `log ρ`, fixed cutoff, etc.) — e.g. cell-structure masking on dense membrane regions before per-cell clustering.

**Constructor:**
```julia
VoronoiDensityConfig()
VoronoiDensityConfig(per_dataset=false)
```

### `LocalContrastFeature <: AbstractStatisticsConfig`

**Source:** `src/backends/local_contrast.jl`
**Algorithm:** per-emitter local-density contrast — fine-scale kNN log-density minus the median log-density over a coarser neighborhood (cancels a baseline density gradient)
**Library:** NearestNeighbors.jl, Statistics

**Fields:**

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `density_k` | `Int` | `200` | fine-scale neighbor count for the per-point log-density |
| `background_k` | `Int` | `2000` | coarse-scale neighbor count for the local baseline; must be `> density_k` |
| `use_3d` | `Bool` | `false` | 2D (density per µm²) or 3D (density per µm³) |
| `per_dataset` | `Bool` | `false` | compute each dataset independently |

**Validation:** `background_k > density_k` and `density_k >= 1` (raises `ArgumentError` otherwise).

**Returned info:**
- `statistic`: median of the finite per-emitter contrasts.
- `statistic_name`: `:median_local_contrast`.
- `algorithm`: `:local_contrast`.
- `extras[:contrast_per_emitter]`: `Vector{Float64}`, length `n_locs_in`, original emitter order.
- `extras[:log_density_per_emitter]`: `Vector{Float64}`, the fine kNN log-density, same ordering.

**Use case:** a threshold-ready foreground feature on data with non-stationary baseline density — e.g. to build the `seed` / `support` masks for `PointHysteresisConfig`.

**Constructor:**
```julia
LocalContrastFeature()
LocalContrastFeature(density_k=20, background_k=200)
```

---

## Sibling entry point — `classify_emitters`

`classify_emitters(smld, cfg) -> (smld_out, EdgeClassifyInfo)` classifies each emitter as
`:outside` / `:membrane` / `:interior`. The concrete config type selects the strategy by
dispatch. The coordinate form `classify_emitters(x_um, y_um, cfg; fov_um) ->
EdgeClassifyInfo` is the core. The SMLD form returns a new SMLD whose metadata carries the
mask geometry, `metadata["edge_cells"]` (`Vector{CellPolygon}`) and
`metadata["edge_outer_polygon"]`; the per-emitter class is only in `info.class`. Artifact
writing is a separate step: `write_edge_artifacts(leaf, info, x_um, y_um; condition, cell)`.

### `AbstractEdgeClassifyConfig <: SMLMData.AbstractSMLMConfig`

Abstract supertype; each strategy is a concrete subtype dispatched as a
`classify_emitters` method. Fields on every subtype:

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `alpha_nm` | `Float64` | 300 (kde: 600) | floor of the cap on the alpha-shape circumradius; the fixed alpha when `alpha_adaptive=false` (nm) |
| `membrane_nm` | `Float64` | 100 | membrane band width (nm) |
| `fov_trunc_tol_nm` | `Float64` | 150 | FOV-truncation tolerance (nm) |
| `core_frac` | `Float64` | 0.10 | relative-density gate: drop points below this fraction of the median neighbor count of their cell (`0` disables) |
| `core_radius_nm` | `Float64` | 600 | neighborhood radius of that gate (nm) |
| `alpha_adaptive` | `Bool` | `true` | alpha per triangle from the local point spacing |
| `alpha_knn` | `Int` | 10 | neighbor count for the local spacing; at least the localizations per molecule |
| `alpha_scale` | `Float64` | 2.0 | multiplier on the local spacing and on its median over the gated localizations |
| `keep_internal` | `Bool` | `false` | keep internal holes (else solid cells) |
| `min_cell_frac` | `Float64` | 1/3 | drop cells smaller than this fraction of the largest |
| `min_hole_frac` | `Float64` | 0 | with `keep_internal`, drop holes smaller than this fraction of their cell |

### `EdgeClassifyInfo <: SMLMData.AbstractSMLMInfo`

**Source:** `src/edge_classify/info.jl`

| Field | Type | Meaning |
|-------|------|---------|
| `class` | `Vector{Symbol}` | authoritative per-emitter class (`:outside`/`:membrane`/`:interior`) |
| `inside_outer` | `BitVector` | in the mask, its vertices included; equals `class .!= :outside` |
| `dist_to_outer_um` | `Vector{Float64}` | distance to the nearest boundary segment that is not a field-of-view cut; `NaN` outside |
| `cells` | `MultiCellMask` | the mask: one `CellPolygon` per cell, largest first |
| `outer_polygon` | polygon | `cells[1].outer` |
| `loops`, `loop_diagnostics` | — | raw alpha-shape loops and per-loop diagnostics |
| `config`, `fov_um`, `truncated_sides`, `runtime_s` | — | provenance |
| `n_emitters` / `n_outside` / `n_membrane` / `n_interior` | `Int` | counts |

Accessors: `in_cell(info)` (= `class .!= :outside`), `interior_mask(info)`,
`interior_fraction(info)`.

### `OuterPolygonConfig <: AbstractEdgeClassifyConfig`

**Source:** `src/edge_classify/classify.jl`
**Algorithm:** multi-K k-NN density gate → relative-density gate → alpha-shape multi-cell mask → point-in-region + membrane band
**Library:** NearestNeighbors.jl, AdaptivePredicates.jl (built-in pure-Julia Delaunay)

**Extra fields:** `k_list::Tuple{Vararg{Int}}` = `(16, 128)`; `rho_k_thresh::Float64` = `200` (µm⁻²).

**Constructor:**
```julia
OuterPolygonConfig()
OuterPolygonConfig(alpha_nm=400.0, rho_k_thresh=50.0)
```

### `KdeValleyConfig <: AbstractEdgeClassifyConfig`

**Source:** `src/edge_classify/classify.jl` + `src/edge_classify/gates.jl`
**Algorithm:** Gaussian-KDE density → background/cell valley threshold (at most half the cell's typical density when next to nothing is around it) → footprint fill → the same mask pipeline on the footprint subset. Adapts to each field of view.
**Library:** NearestNeighbors.jl, AdaptivePredicates.jl (built-in pure-Julia Delaunay), Statistics

**Extra fields:** `sigma_nm`=150, `rmax_sigma`=3.0, `valley_nbins`=140, `valley_floorfrac`=0.05, `valley_smooth`=4, `footprint_bin_um`=0.2, `footprint_closing_px`=3. Note `alpha_nm`=600 (`OuterPolygonConfig`: 300).

**Constructor:**
```julia
KdeValleyConfig()                       # defaults
KdeValleyConfig(sigma_nm=120.0)
```

## After labeling — `boundary_clusters`, `boundary_statistics`, `plot_clusters`

**Source:** `src/boundary/`
**Library:** AdaptivePredicates.jl, NearestNeighbors.jl (EdgeClassify's Delaunay triangulation); `plot_clusters` in `ext/SMLMClusteringFiguresExt` (CairoMakie, SMLMRender)

```julia
boundary_cluster(x, y; shrink = 0.5) -> Vector{Int}                        # one point set: closed, counterclockwise
boundary_clusters(smld, cfg::BoundaryClustersConfig) -> (smld, ClusterBoundaryInfo)
boundary_statistics(smld, binfo; algorithm = :unknown) -> (smld, ClusterBoundaryStatisticsInfo)
plot_clusters(smld, smld_out, cfg::ClusterPlotConfig) -> Figure
```

`smld` must carry labels (`emitter.id`, `0` = noise); it is returned unchanged. 2D: z is not used.

| `BoundaryClustersConfig` field | Type | Default | Meaning |
|-------|------|---------|---------|
| `shrink` | `Float64` | `0.5` | `0` = convex hull, `1` = tightest outline in one piece that holds every point |
| `per_dataset` | `Bool` | `true` | `(dataset, id)` names a cluster; use the value the `cluster` call had |

- `ClusterBoundaryInfo`: `cluster_keys` (sorted `(dataset, id)`), `boundaries_x`, `boundaries_y` (µm, closed).
- `ClusterBoundaryStatisticsInfo`: one value per cluster in the order of `cluster_keys`; `NaN` area for points on one line. `boundary_statistics` raises `ArgumentError` when the SMLD's clusters do not have the outlines in `binfo`.
- Voids inside a cluster are not subtracted from its area.
