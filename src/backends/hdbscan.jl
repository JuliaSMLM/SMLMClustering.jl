# HDBSCAN backend.
#
# Hierarchical Density-Based Spatial Clustering of Applications with Noise
# (Campello, Moulavi, Sander 2013). Pure-Julia implementation built on top
# of `NearestNeighbors.KDTree`. Configuration subtypes `AbstractClusterConfig`;
# `cluster(smld, ::HDBSCANConfig)` writes per-emitter cluster labels into
# `emitter.id` (0 = noise, 1..K = cluster) and returns `(smld_out, ClusterInfo)`.
#
# HDBSCAN-specific outputs (per-cluster persistence/stability and birth lambda)
# live in `smld_out.metadata`:
#   - `metadata["hdbscan_cluster_persistence"]::Vector{Float64}` (length K)
#   - `metadata["hdbscan_cluster_lambda_birth"]::Vector{Float64}` (length K)
# When `per_dataset=true`, the metadata vectors are flat across datasets in
# the same dataset order as `_group_by_dataset` and are matched to clusters
# via `(dataset, id)` semantics — the n_clusters[d]-th entries belong to
# dataset d, etc. To keep this simple, the metadata is a single flat vector
# concatenated in dataset order.
#
# Algorithm (Campello 2013):
#   1. Core distances:  d_core(i) = distance to the min_pts-th NN of i.
#   2. Mutual reach.:   d_mreach(i,j) = max(d_core(i), d_core(j), euclidean(i,j))
#   3. MST on the complete d_mreach graph (Borůvka rounds: each point's k' =
#      knn_graph_k nearest neighbors first, then tree searches).
#   4. Single-linkage hierarchy from the MST. Edges of equal weight merge at once, so
#      a node has two or more branches and the hierarchy depends only on the points.
#      Ties are common: one point's core distance sets the weight of several edges.
#   5. Condense hierarchy: a node with two or more branches >= min_cluster_size
#      ends the cluster and starts one per such branch; with one such branch the
#      cluster goes on in it, and the other points "fall out" at that lambda.
#   6. Cluster persistence (stability): for each cluster C,
#        S(C) = Σ_{p falls out of C} (λ_fall(p, C) - λ_birth(C)) * size_at_fall
#   7. Cluster selection — :eom (default) or :leaf:
#        :eom  — walk bottom-up; keep cluster C if S(C) > Σ S(children selected),
#                else propagate child selections.
#        :leaf — select all leaves of the condensed tree.

"""
    HDBSCANConfig(; min_points=5, min_cluster_size=nothing, knn_graph_k=30,
                    cluster_selection_method=:eom, allow_single_cluster=false,
                    halo_trim_frac=0.10, use_3d=false, per_dataset=true,
                    remove_unclustered=false)

Configuration for HDBSCAN clustering of SMLM localizations. Pure-Julia
implementation of Campello/Moulavi/Sander 2013.

# Fields
- `min_points::Int = 5`: `k` for the core-distance computation. Larger values
  produce more conservative clusters.
- `min_cluster_size::Union{Int,Nothing} = nothing`: minimum cluster size in
  the condensed tree. When `nothing`, defaults to `min_points`.
- `knn_graph_k::Int = 30`: number of nearest neighbors stored per point for building
  the minimum spanning tree. It affects speed only: edges beyond them are found by
  tree search, and the clusters are the same for every value.
- `cluster_selection_method::Symbol = :eom`: how to pick clusters from the
  condensed tree — `:eom` (excess of mass; the canonical HDBSCAN choice) or
  `:leaf` (return all leaves of the condensed tree, like flat DBSCAN at
  varying ε).
- `allow_single_cluster::Bool = false`: when `true`, the root cluster (the
  whole connected mass) is a candidate for EOM selection. Useful for data
  that is essentially one tight blob with no internal real splits — the
  canonical EOM rule otherwise returns zero clusters in that case. Default
  matches the Python `hdbscan` package default.
- `halo_trim_frac::Float64 = 0.10`: halo-trim fraction. A point that fell out of the
  cluster it is labeled with individually (a transient / halo point) is kept only if
  it survived past this fraction of that cluster's λ-life; weakly-attached points that peeled off near
  the cluster's birth (density-connected background the MST routed onto the cluster's
  side) are dropped to noise. `0` disables trimming (raw condensed-tree labels — every
  point under a selected branch is a member); larger values trim more aggressively.
  Calibrate against the physical edge (the radius where cluster density crosses
  background); for the validated default the diffuse-cluster member radius matches
  that edge.
- `use_3d::Bool = false`: cluster in (x, y, z); requires 3D emitters.
- `per_dataset::Bool = true`: cluster within each `dataset` index independently.
- `remove_unclustered::Bool = false`: drop noise emitters from the output SMLD.

# Outputs
`cluster(smld, ::HDBSCANConfig)` returns `(smld_out, info)` matching the
shared `cluster` interface. Per-cluster *persistence* (stability) and birth
lambda are written to `smld_out.metadata` under the keys
`"hdbscan_cluster_persistence"` and `"hdbscan_cluster_lambda_birth"` —
flat vectors of length `info.n_clusters` in cluster-id order (and
concatenated across datasets when `per_dataset=true`).

# Example
```julia
cfg = HDBSCANConfig(min_points=10, min_cluster_size=20, knn_graph_k=50)
(smld_out, info) = cluster(smld, cfg)
persistence = smld_out.metadata["hdbscan_cluster_persistence"]
```

See also: [`AbstractClusterConfig`](@ref), [`ClusterInfo`](@ref), [`cluster`](@ref).
"""
Base.@kwdef struct HDBSCANConfig <: AbstractClusterConfig
    min_points::Int = 5
    min_cluster_size::Union{Int,Nothing} = nothing
    knn_graph_k::Int = 30
    cluster_selection_method::Symbol = :eom
    allow_single_cluster::Bool = false
    halo_trim_frac::Float64 = 0.10
    use_3d::Bool = false
    per_dataset::Bool = true
    remove_unclustered::Bool = false
end


# ----------------------------------------------------------------------------
# Steps 1-3 of HDBSCAN: a minimum spanning tree of the complete mutual-reachability
# graph of the columns of X, as n − 1 sorted edges (weight, i, j).
# ----------------------------------------------------------------------------
function _mreach_mst(X::AbstractMatrix{Float64}, min_points::Int, knn_graph_k::Int)
    n = size(X, 2)
    tree = _kdtree(X)
    # One query per point gives its core distance (the distance to its min_points-th
    # neighbor, after the point itself at distance 0) and its neighbor list.
    k = min(max(min_points, knn_graph_k), n - 1)
    core = Vector{Float64}(undef, n)
    nbrs = Vector{Vector{Int}}(undef, n)
    nbr_d = Vector{Vector{Float64}}(undef, n)
    Threads.@threads for p in 1:n
        nbrs[p], nbr_d[p] = NearestNeighbors.knn(tree, view(X, :, p), k + 1, true)
        core[p] = nbr_d[p][min(min_points, n - 1) + 1]
    end
    edge(p, j, d) = (max(core[p], core[j], d), minmax(p, j)...)

    # Borůvka: each round adds, for every component, its cheapest edge to another one.
    # The neighbor lists are read first. Then the tree is searched from each point that
    # could still have a cheaper edge, outward over the points outside its component,
    # until their distance, a lower bound on the weight of every edge still unread,
    # reaches the cheapest edge found so far.
    mst = Tuple{Float64,Int,Int}[]
    parent = collect(1:n)
    sizes = ones(Int, n)
    best = Vector{Tuple{Float64,Int,Int}}(undef, n)      # by component root
    bound = [max(core[p], nbr_d[p][end]) for p in 1:n]   # no unlisted edge out of p weighs less
    while length(mst) < n - 1
        comp = [_uf_find(parent, p) for p in 1:n]
        fill!(best, (Inf, 0, 0))
        for p in 1:n, (j, d) in zip(nbrs[p], nbr_d[p])
            comp[j] == comp[p] || (best[comp[p]] = min(best[comp[p]], edge(p, j, d)))
        end
        for p in 1:n
            c = comp[p]
            n_out = n - sizes[c]                         # points outside the component
            k_out = 2
            while bound[p] < best[c][1]
                k_out = min(2k_out, n_out)
                idxs, dists = NearestNeighbors.knn(tree, view(X, :, p), k_out, true, j -> comp[j] == c)
                # Components only grow, so the nearest point outside only recedes.
                bound[p] = max(bound[p], dists[1])
                for (j, d) in zip(idxs, dists)
                    best[c] = min(best[c], edge(p, j, d))
                end
                (k_out == n_out || dists[end] >= best[c][1]) && break
            end
        end
        for e in sort!([best[c] for c in 1:n if comp[c] == c])
            _uf_find(parent, e[2]) == _uf_find(parent, e[3]) && continue
            _uf_union!(parent, sizes, e[2], e[3])
            push!(mst, e)
        end
    end
    return sort!(mst)
end

# ----------------------------------------------------------------------------
# Internal: core HDBSCAN on a coordinate matrix (d × n, in microns by convention,
# but units pass through algebraically). Returns a NamedTuple with assignments,
# persistence, lambda_birth, n_clusters.
# ----------------------------------------------------------------------------
function _hdbscan_core(X::AbstractMatrix{Float64};
                      min_points::Int,
                      min_cluster_size::Int,
                      knn_graph_k::Int,
                      cluster_selection_method::Symbol,
                      allow_single_cluster::Bool = false,
                      halo_trim_frac::Float64 = 0.10)
    n = size(X, 2)
    if n == 0
        return (assignments = Int[],
                persistence = Float64[],
                lambda_birth = Float64[],
                n_clusters = 0)
    end
    if n < min_cluster_size
        # Not enough points to form any cluster.
        return (assignments = zeros(Int, n),
                persistence = Float64[],
                lambda_birth = Float64[],
                n_clusters = 0)
    end

    # --- Steps 1-3: core distances, mutual reachability, MST ----------------
    mst = _mreach_mst(X, min_points, knn_graph_k)

    # --- Step 4: single-linkage hierarchy ---------------------------------
    # Nodes 1..n are the points; node n + k is what MST edge k joins. A component whose
    # last merge had the same weight hands over its branches instead of becoming one, so
    # all merges at one distance are one node.
    branches = Vector{Vector{Int}}(undef, n - 1)
    node_size = ones(Int, 2n - 1)
    parent = collect(1:n)
    sizes = ones(Int, n)
    top = collect(1:n)                                   # node of each component root
    for (k, (w, a, b)) in enumerate(mst)
        ta, tb = top[_uf_find(parent, a)], top[_uf_find(parent, b)]
        fa, fb = (t > n && mst[t - n][1] == w ? branches[t - n] : [t] for t in (ta, tb))
        branches[k] = length(fa) < length(fb) ? append!(fb, fa) : append!(fa, fb)
        node_size[n + k] = node_size[ta] + node_size[tb]
        _uf_union!(parent, sizes, a, b)
        top[_uf_find(parent, a)] = n + k
    end

    # --- Steps 5-6: condense the hierarchy, stability per cluster ----------
    # Walk down from the root. Cluster 1 is the root (the trivial whole-data cluster);
    # children always get larger ids than their parent. Every point adds the λ-life it
    # spent in a cluster to that cluster's stability; coincident points, which stay to
    # λ = ∞, add nothing.
    cluster_birth    = [0.0]
    cluster_death    = [0.0]
    cluster_parent   = [0]
    cluster_children = [Int[]]
    stability        = [0.0]
    point_cluster = zeros(Int, n)                        # last cluster the point was in
    point_fall    = fill(Inf, n)                         # λ at which it left that cluster alive
    points_below = Int[]
    function leave!(node, c, lam)
        push!(points_below, node)
        while !isempty(points_below)
            t = pop!(points_below)
            t > n && (append!(points_below, branches[t - n]); continue)
            point_cluster[t] = c
            point_fall[t] = lam
        end
    end
    walk = [(2n - 1, 1)]                                 # (node, cluster)
    while !isempty(walk)
        node, c = pop!(walk)
        lam = 1 / mst[node - n][1]                       # Inf for coincident points
        big = filter(t -> node_size[t] >= min_cluster_size, branches[node - n])
        goes_on = length(big) == 1
        n_leaving = node_size[node] - (goes_on ? node_size[big[1]] : 0)
        isfinite(lam) && (stability[c] += (lam - cluster_birth[c]) * n_leaving)
        for t in branches[node - n]
            node_size[t] >= min_cluster_size || leave!(t, c, goes_on ? lam : Inf)
        end
        if goes_on
            push!(walk, (big[1], c))
            continue
        end
        cluster_death[c] = lam
        for t in big
            push!(cluster_birth, lam); push!(cluster_death, 0.0); push!(stability, 0.0)
            push!(cluster_parent, c); push!(cluster_children, Int[])
            push!(cluster_children[c], length(cluster_birth))
            push!(walk, (t, length(cluster_birth)))
        end
    end
    n_total_clusters = length(cluster_birth)

    # --- Step 7: cluster selection ----------------------------------------
    # Build child-list of clusters (already have cluster_children).
    # Selection arrays: selected[c] ∈ {true, false}; final cluster ids are 1..K
    # over the selected ones.
    selected = falses(n_total_clusters)
    if cluster_selection_method === :leaf
        # Select all leaves of the condensed tree (clusters with no condensed children).
        for c in 2:n_total_clusters  # skip root (cluster 1)
            isempty(cluster_children[c]) && (selected[c] = true)
        end
    elseif cluster_selection_method === :eom
        # Walk bottom-up. For each cluster, compare own stability to the
        # sum of its descendants' currently-best stabilities.
        # Order: process by decreasing cluster id (children get id > parent).
        # Root (id 1) IS included as a selection candidate so that data with
        # one tight blob (no internal sub-splits) returns the whole mass as
        # one cluster instead of an empty result.
        best_stab = copy(stability)
        is_self_chosen = falses(n_total_clusters)
        # Bottom-up. The root (id=1) is included only when allow_single_cluster=true,
        # matching the Python hdbscan convention.
        bottom = allow_single_cluster ? 1 : 2
        for c in n_total_clusters:-1:bottom
            kids = cluster_children[c]
            if isempty(kids)
                best_stab[c] = stability[c]
                is_self_chosen[c] = true
            else
                child_sum = sum(sort(best_stab[kids]))   # same rounding in any order
                if stability[c] >= child_sum
                    best_stab[c] = stability[c]
                    is_self_chosen[c] = true
                else
                    best_stab[c] = child_sum
                    is_self_chosen[c] = false
                end
            end
        end
        # Top-down selection.
        sel_stack = Int[]
        if allow_single_cluster
            push!(sel_stack, 1)
        else
            for ck in cluster_children[1]
                push!(sel_stack, ck)
            end
        end
        while !isempty(sel_stack)
            c = pop!(sel_stack)
            if is_self_chosen[c]
                selected[c] = true
            else
                for ck in cluster_children[c]
                    push!(sel_stack, ck)
                end
            end
        end
    else
        error("HDBSCANConfig.cluster_selection_method must be :eom or :leaf (got $(cluster_selection_method))")
    end

    # --- Final assignment: each point → its deepest selected ancestor cluster,
    # or noise (0). Halo trim: a point that left its labeled cluster alive, within the
    # first halo_trim_frac of that cluster's λ-life, is weakly attached background → noise
    # (dropping every point that left alive would over-prune: a Gaussian cluster sheds
    # most of its members that way). A point that left a descendant of the cluster was in
    # it for all of its λ-life. A cluster held to λ = ∞ by coincident points has no
    # λ-life to take a fraction of.
    # Clusters are numbered by their smallest member coordinates, in any emitter order.
    assignments = zeros(Int, n)
    ids = Dict{Int,Int}()
    for p in sortperm(collect(eachcol(X)))
        c = point_cluster[p]
        while c > 0 && !selected[c]
            c = cluster_parent[c]
        end
        c > 0 || continue
        birth, death = cluster_birth[c], cluster_death[c]
        trimmed = point_cluster[p] == c && isfinite(death) &&
                  point_fall[p] - birth < halo_trim_frac * (death - birth)
        trimmed || (assignments[p] = get!(ids, c, length(ids) + 1))
    end
    numbered = sort!(collect(keys(ids)); by = c -> ids[c])
    return (assignments = assignments,
            persistence = stability[numbered],
            lambda_birth = cluster_birth[numbered],
            n_clusters = length(numbered))
end

# ----------------------------------------------------------------------------
# SMLD-facing dispatch
# ----------------------------------------------------------------------------
function cluster(smld::SMLMData.BasicSMLD, cfg::HDBSCANConfig)
    t0 = time_ns()
    smld = SMLMData.BasicSMLD(deepcopy(smld.emitters), smld.camera,
                              smld.n_frames, smld.n_datasets,
                              deepcopy(smld.metadata))
    n_in = length(smld.emitters)

    cfg.min_points >= 1 ||
        throw(ArgumentError("HDBSCANConfig.min_points must be ≥ 1 (got $(cfg.min_points))"))
    cfg.knn_graph_k >= 1 ||
        throw(ArgumentError("HDBSCANConfig.knn_graph_k must be ≥ 1 (got $(cfg.knn_graph_k))"))
    cfg.cluster_selection_method in (:eom, :leaf) ||
        throw(ArgumentError("HDBSCANConfig.cluster_selection_method must be :eom or :leaf (got $(cfg.cluster_selection_method))"))
    (0.0 <= cfg.halo_trim_frac < 1.0) ||
        throw(ArgumentError("HDBSCANConfig.halo_trim_frac must be in [0, 1) (got $(cfg.halo_trim_frac))"))
    mcs = cfg.min_cluster_size === nothing ? cfg.min_points : cfg.min_cluster_size
    mcs >= 2 ||
        throw(ArgumentError("HDBSCANConfig.min_cluster_size must be ≥ 2 (got $mcs)"))

    groups = _group_by_dataset(smld, cfg.per_dataset)
    cluster_sizes = Int[]
    n_clustered = 0
    persistence_all = Float64[]
    lambda_birth_all = Float64[]

    for idxs in groups
        isempty(idxs) && continue
        sub = view(smld.emitters, idxs)
        X = _coords_matrix(sub, cfg.use_3d)
        res = _hdbscan_core(X;
                            min_points = cfg.min_points,
                            min_cluster_size = mcs,
                            knn_graph_k = cfg.knn_graph_k,
                            cluster_selection_method = cfg.cluster_selection_method,
                            allow_single_cluster = cfg.allow_single_cluster,
                            halo_trim_frac = cfg.halo_trim_frac)
        @inbounds for (j, i) in pairs(idxs)
            smld.emitters[i].id = res.assignments[j]
        end
        # Cluster sizes for this group, indexed 1..n_clusters_local.
        if res.n_clusters > 0
            sizes_local = zeros(Int, res.n_clusters)
            @inbounds for a in res.assignments
                a > 0 && (sizes_local[a] += 1)
            end
            append!(cluster_sizes, sizes_local)
            n_clustered += sum(sizes_local)
            append!(persistence_all, res.persistence)
            append!(lambda_birth_all, res.lambda_birth)
        end
    end

    n_clusters = length(cluster_sizes)
    n_noise = n_in - n_clustered
    smld_out = _build_output(smld, cfg.remove_unclustered)
    # Stamp HDBSCAN-specific outputs onto metadata.
    smld_out.metadata["hdbscan_cluster_persistence"]  = persistence_all
    smld_out.metadata["hdbscan_cluster_lambda_birth"] = lambda_birth_all

    info = ClusterInfo(
        n_in,
        n_clustered,
        n_noise,
        n_clusters,
        cluster_sizes,
        :hdbscan,
        (time_ns() - t0) / 1e9,
    )
    return smld_out, info
end
