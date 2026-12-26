# HDBSCAN

Hierarchical density-based clustering (Campello, Moulavi & Sander 2013) exposed as a
`cluster` labeling backend through `HDBSCANConfig`. Unlike [DBSCAN](@ref) it needs no
single global radius `ε`: it builds a hierarchy over *mutual-reachability* distance,
condenses it by minimum cluster size, and extracts the **most stable** flat clusters —
so clusters of differing local density can be recovered in one pass. The
implementation is **pure Julia** (no external HDBSCAN library) built on
[`NearestNeighbors.KDTree`](https://github.com/KristofferC/NearestNeighbors.jl).

![HDBSCAN vs single-eps DBSCAN on mixed density](../assets/hdbscan.png)

*Two clusters of very different density. A single DBSCAN `eps` tuned for the dense
cluster misses the diffuse one entirely (left); HDBSCAN's adaptive density recovers
both (right).*

## Concept

DBSCAN draws clusters at one density level set by `eps_nm`: a clump that is dense in one
region and loose in another forces a single compromise radius. HDBSCAN replaces that
single cut with a *hierarchy* of cuts:

- **Core distance** $d_\text{core}(p)$ turns each point's local neighbor spacing into a
  density estimate — the distance to its $k$-th nearest neighbor (here $k =$
  `min_points`). Sparse points have large core distances; dense points have small ones.
- **Mutual reachability distance** $d_\text{mreach}(a,b)$ inflates the raw Euclidean
  distance between two points by their core distances, so the graph that links points
  is "smoothed" against low-density bridges and single-link chaining.
- A minimum spanning tree (MST) over $d_\text{mreach}$ gives a **single-linkage
  hierarchy**: a dendrogram parameterised by $\lambda = 1/d_\text{mreach}$, where high
  $\lambda$ means high density.
- The dendrogram is **condensed** using `min_cluster_size`: only splits where *both*
  branches are large enough survive as real sub-clusters; smaller branches "fall out"
  as noise of the parent. The result is the *condensed cluster tree*.
- Each candidate cluster gets a **stability** (persistence) score, and a flat partition
  is extracted by selecting the set of tree nodes that maximises total stability
  (excess of mass), rather than cutting the dendrogram at one height.

Prefer HDBSCAN over DBSCAN when clusters have **varying density**, when a good global
`eps_nm` does not exist, or when you want the algorithm to decide how many clusters
there are. The cost is more parameters with less direct physical meaning (counts, not
nanometres) and a heavier compute path than DBSCAN.

## How it works

The backend reproduces the Campello/Moulavi/Sander 2013 algorithm directly on the
$d \times n$ coordinate matrix (microns; $d = 2$, or $d = 3$ when `use_3d=true`).

**1. Core distance.** Build a Euclidean `KDTree` and, for each point $p$, query its
nearest neighbors. With $m =$ `min_points` (clamped to $n-1$), the core distance is the
distance to the $m$-th neighbor, excluding $p$ itself:

```math
d_\text{core}(p) \;=\; \bigl\lVert p - p_{(m)} \bigr\rVert_2,
\qquad m = \texttt{min\_points}.
```

**2. Mutual reachability.** For an edge $(a,b)$,

```math
d_\text{mreach}(a,b) \;=\; \max\!\bigl(d_\text{core}(a),\; d_\text{core}(b),\;
\lVert a - b \rVert_2\bigr).
```

**3. Minimum spanning tree.** A full $d_\text{mreach}$ graph is $O(n^2)$, so it is
never built. The tree grows in **Borůvka rounds**: each round adds, for every component,
its lightest edge to a point outside it. That edge is looked for first among the `knn_graph_k`
nearest neighbors stored for each point, then by KD-tree searches outside the component
wherever a lighter edge could still exist. The result is a minimum spanning tree of the
complete graph for every `knn_graph_k`.

**4. Single-linkage hierarchy.** MST edges are merged in ascending weight, and all edges
of equal weight at once, so a dendrogram node has two or more branches and the hierarchy
depends only on the points. Equal weights are common: one point's core distance often sets
the weight of several edges. Each node sits at density level

```math
\lambda \;=\; \frac{1}{d_\text{mreach}}
```

(coincident points, $d_\text{mreach}=0$, give $\lambda = \infty$).

**5. Condense by `min_cluster_size`.** Walking the dendrogram from the root, count at
each node the branches with at least `min_cluster_size` points:

- with two or more, the cluster *dies* and one child cluster per such branch is *born* at
  this $\lambda$;
- with one, the cluster goes on in that branch and the points of the others **fall out**
  of it at this $\lambda$;
- with none, the cluster dies.

Points that are still in a cluster when it dies are its stable members.

**6. Stability (persistence).** Each cluster $C$ accumulates, over every event $e$
at which points leave it (its death included), the density "depth" times the number of points
$n_e$ that leave:

```math
S(C) \;=\; \sum_{e \,\in\, \text{events of } C}
\bigl(\lambda_e - \lambda_\text{birth}(C)\bigr)\, n_e .
```

**7. Flat extraction.** Two selection rules are available:

- `:eom` (excess of mass, the default and canonical HDBSCAN rule): walk the condensed
  tree bottom-up; keep $C$ if $S(C) \ge \sum_{\text{children}} S(\text{best})$,
  otherwise propagate the children's selection upward. The root (the whole connected
  mass) is a candidate **only** when `allow_single_cluster=true`.
- `:leaf`: select every leaf of the condensed tree (finer clusters, akin to DBSCAN at
  a locally varying `ε`).

Each point is finally assigned to its **deepest selected ancestor** cluster; points
with no selected ancestor are labelled noise (`id = 0`), and so is the weakly attached
halo of each selected cluster (`halo_trim_frac`, see the notes below).

## Configuration

`HDBSCANConfig <: AbstractClusterConfig`. All knobs are integer **counts** or symbols —
note there are no length parameters in nm or µm (the geometry is set entirely by
`min_points` / `min_cluster_size`, in contrast to DBSCAN's `eps_nm`).

| field | default | unit | meaning |
|---|---|---|---|
| `min_points` | `5` | neighbors (count) | $k$ for the core-distance: distance to the `min_points`-th nearest neighbor. Larger ⇒ more conservative (smoother density, fewer clusters). |
| `min_cluster_size` | `nothing` → `min_points` | emitters (count) | minimum size of a cluster in the condensed tree. When `nothing`, falls back to `min_points`. Effective value must be ≥ 2. |
| `knn_graph_k` | `30` | neighbors (count) | nearest neighbors stored per point for building the MST. Affects speed only: the clusters are the same for every value. |
| `cluster_selection_method` | `:eom` | — | `:eom` (excess of mass; canonical) or `:leaf` (all condensed-tree leaves). |
| `allow_single_cluster` | `false` | — | when `true`, the root (whole connected mass) is an EOM candidate, so single-blob data returns one cluster instead of zero. No effect with `:leaf`. Matches the Python `hdbscan` default. |
| `halo_trim_frac` | `0.10` | — | a point that fell out of its cluster individually is kept only if it survived past this fraction of the cluster's $\lambda$-life; `0` keeps the raw HDBSCAN\* labels. In `[0, 1)`. |
| `use_3d` | `false` | — | cluster in $(x,y,z)$; requires 3D emitters (e.g. `Emitter3DFit`). |
| `per_dataset` | `true` | — | cluster within each `dataset` index independently; `(dataset, id)` then identifies a cluster across a multi-dataset SMLD. |
| `remove_unclustered` | `false` | — | drop noise emitters (`id == 0`) from the returned SMLD. |

Validation at dispatch entry: `min_points ≥ 1`, `knn_graph_k ≥ 1`,
`cluster_selection_method ∈ (:eom, :leaf)`, `0 ≤ halo_trim_frac < 1`, and the effective `min_cluster_size ≥ 2`
(otherwise an `ArgumentError`).

```julia
using SMLMClustering

# Default-ish run: density set by min_points, EOM extraction.
cfg = HDBSCANConfig(min_points = 10, min_cluster_size = 20, knn_graph_k = 50)
smld_out, info = cluster(smld, cfg)

println(info)                      # ClusterInfo(.../... clustered, K clusters, ...)
labels      = [e.id for e in smld_out.emitters]            # 0 = noise, 1..K
persistence = smld_out.metadata["hdbscan_cluster_persistence"]   # one per cluster
birth_λ     = smld_out.metadata["hdbscan_cluster_lambda_birth"]  # one per cluster

# Finer leaf clusters, 3D:
cfg3 = HDBSCANConfig(min_points = 15, cluster_selection_method = :leaf, use_3d = true)
smld3, info3 = cluster(smld, cfg3)
```

## Output & interpretation

`cluster(smld, ::HDBSCANConfig)` follows the shared interface and returns
`(smld_out, info::ClusterInfo)`:

- **Labels.** Cluster ids are written to `emitter.id` on the deep-copied output SMLD:
  `0` = noise, `1..K` = clusters. With `per_dataset=true` ids are local to each
  dataset, so `(dataset, id)` is the unique key. The input SMLD is never modified.
- **`ClusterInfo`** carries `n_locs_in`, `n_clustered`, `n_noise`, `n_clusters`,
  `cluster_sizes` (length `n_clusters`; under `per_dataset` the per-dataset sizes are
  concatenated in dataset order — see below), `algorithm = :hdbscan`, and
  `elapsed_s`.
- **HDBSCAN-specific metadata** on `smld_out.metadata`:
  - `"hdbscan_cluster_persistence"::Vector{Float64}` — per-cluster stability $S(C)$;
  - `"hdbscan_cluster_lambda_birth"::Vector{Float64}` — per-cluster birth $\lambda$
    (units µm⁻¹, the density level at which the cluster appeared).

  Both are flat vectors of length `n_clusters` in cluster-id order, **concatenated
  across datasets** in `per_dataset` order — i.e. the first `n_clusters` of dataset 1,
  then dataset 2, and so on, matching `cluster_sizes`. The persistence adds up, over the points
  of a cluster, the range of $\lambda$ that each stayed in it, so it grows with the number of
  points too. To rank clusters of different size by how long they survive, divide it by the
  size: a cluster of 100 points over a range of 2 µm⁻¹ has 200, one of 10 points over 10 µm⁻¹ has 100.

## Notes & caveats

- **2D and 3D.** Both are supported via `use_3d`; 3D requires emitters with a `:z`
  property, otherwise coordinate extraction errors.
- **Counts, not lengths.** All geometric behaviour comes from `min_points` and
  `min_cluster_size` — there is no `eps_nm`. The natural scale parameter is the
  density (core distance), set implicitly by `min_points`.
- **`min_points` vs `min_cluster_size`.** `min_points` controls the *density estimate*
  (the $k$-th-NN core distance); `min_cluster_size` controls *how many points make a
  cluster* in the condensed tree. They default to the same value but tune different
  things — raise `min_points` to smooth density, raise `min_cluster_size` to merge away
  small sub-clusters.
- **`knn_graph_k` is a speed setting.** It changes how much of the spanning tree comes
  from the stored neighbors and how much from tree searches, not the labels.
- **Cluster numbers** follow the smallest member coordinates (x first), so the labels are the
  same for every emitter order.
- **Before 0.4.5.** Earlier versions dropped a neighbor-graph edge when only the
  higher-index point listed the other, joined separate components by a nearby edge that
  was not always the cheapest, split groups at equal distances two branches at a time, and
  applied the halo trim to sub-clusters that were not selected. Labels then changed with the emitter order, clusters split that the
  complete graph keeps whole, and points in the middle of a cluster with substructure
  were returned as noise.
- **Empty / tiny groups.** A group with `n = 0` yields no clusters; a group with
  $n <$ effective `min_cluster_size` is returned entirely as noise (no error).
- **Halo trimming (`halo_trim_frac`).** Raw HDBSCAN\* labels *every* point under a
  selected cluster's branch, which lets a diffuse cluster sweep in density-connected
  background far beyond its real extent. By default this backend **trims that halo**:
  a point that fell out of the cluster it is labeled with near that cluster's birth
  (weakly attached) is returned as noise, so a cluster's members track its physical extent — the radius
  where its density crosses the background level. Set `halo_trim_frac = 0` for the raw,
  un-trimmed HDBSCAN\* labels; raise it to trim more aggressively.
- **Coincident points.** Duplicate coordinates give $d_\text{mreach} = 0$ and
  $\lambda = \infty$ when more than `min_points` points coincide; no error is raised, unlike
  the Voronoi backend's duplicate guard. Such merges are left out of the stability sum
  (their term is infinite), so a cluster made only of coincident points has stability 0
  and `:eom` prefers its parent, and a cluster that lasts to $\lambda = \infty$ is not
  halo-trimmed.
- **EOM returns nothing on a single blob.** With the default `:eom` and
  `allow_single_cluster=false`, data that is one tight mass with no real internal
  split yields zero clusters; set `allow_single_cluster=true` to recover the whole mass
  as one cluster.
- **Compute.** Per group the cost is dominated by KD-tree neighbor queries plus the MST
  build (Kruskal over the $k'$-NN edge set); it scales moderately — heavier than
  DBSCAN, lighter than the $O(n^2)$ [Hierarchical](@ref) backend.

## References

- R. J. G. B. Campello, D. Moulavi, J. Sander, *"Density-Based Clustering Based on
  Hierarchical Density Estimates"*, **PAKDD 2013**, LNCS 7819, pp. 160–172.
- R. J. G. B. Campello, D. Moulavi, A. Zimek, J. Sander, *"Hierarchical Density
  Estimates for Data Clustering, Visualization, and Outlier Detection"*, **ACM
  Transactions on Knowledge Discovery from Data 10(1):5, 2015** — the journal
  extension formalising cluster stability / excess of mass.
- L. McInnes, J. Healy, S. Astels, *"hdbscan: Hierarchical density based clustering"*,
  Journal of Open Source Software 2(11):205, 2017 — the reference HDBSCAN\* /
  `:eom` vs `:leaf` selection and `allow_single_cluster` semantics this backend mirrors.
- Nearest-neighbor queries use
  [NearestNeighbors.jl](https://github.com/KristofferC/NearestNeighbors.jl)
  (`KDTree`, Euclidean metric).
