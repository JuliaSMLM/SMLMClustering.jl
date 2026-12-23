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
#   3. MST on the complete d_mreach graph: the edges a sparse k'-NN graph
#      (k' = knn_graph_k) proves to be in it, then tree searches for the rest.
#   4. Single-linkage hierarchy from MST.
#   5. Condense hierarchy: split events with both branches >= min_cluster_size
#      become parent->subcluster edges in the condensed tree; otherwise the
#      smaller branch's points "fall out" of the parent at that lambda.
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
- `knn_graph_k::Int = 30`: width `k'` of the sparse k'-NN graph the minimum
  spanning tree is started from. It affects speed only: the edges the graph cannot
  settle are found by tree search, and the clusters are the same for every value.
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
# Steps 1-3 of HDBSCAN: the minimum spanning tree of the complete mutual-reachability
# graph of the columns of X, as n − 1 sorted edges (weight, distance, two ranks, i, j).
# knn_graph_k sets how much of the tree is found from the kNN graph and how much by tree
# search; the result does not depend on it.
# ----------------------------------------------------------------------------
function _mreach_mst(X::AbstractMatrix{Float64}, min_points::Int, knn_graph_k::Int)
    n = size(X, 2)
    tree = _kdtree(X)

    # --- Steps 1-2: core distances and the k'-NN graph ----------------------
    # One query per point serves both: the core distance is the distance to the
    # k_core-th neighbor (position k_core + 1, after the point itself at distance 0),
    # and the graph links each point to its k_graph nearest.
    k_core = min(min_points, n - 1)
    k_graph = min(knn_graph_k, n - 1)
    core_dists = Vector{Float64}(undef, n)
    nbrs = Vector{Vector{Int}}(undef, n)
    nbr_d = Vector{Vector{Float64}}(undef, n)
    Threads.@threads for i in 1:n
        idxs, dists = NearestNeighbors.knn(tree, view(X, :, i), max(k_core, k_graph) + 1, true)
        core_dists[i] = dists[k_core + 1]
        nbrs[i] = idxs[1:(k_graph + 1)]
        nbr_d[i] = dists[1:(k_graph + 1)]
    end

    # --- Step 3: Kruskal over the kNN graph's mutual-reachability weights ---
    # Undirected edge set: (i, j) is an edge when either point is among the other's
    # k_graph nearest. A pair listed from both sides is pushed once, from its lower
    # index. Self is skipped by index, not by position: with coincident points it need
    # not come first.
    # Mutual-reachability weights tie often (a point whose core distance sets the weight
    # of several edges), and the order of tied merges can decide whether a small branch
    # splits off. So edges are ordered by weight, then by plain distance, then by the
    # coordinates of their points (`rank`): the tree, and so the partition, depends only
    # on the set of points.
    rank = invperm(sortperm(collect(eachcol(X))))
    Edge = Tuple{Float64,Float64,Int,Int,Int,Int}        # (weight, distance, ranks, i, j)
    function edge(p, j, d)
        rank[p] < rank[j] || ((p, j) = (j, p))
        return (max(core_dists[p], core_dists[j], d), d, rank[p], rank[j], p, j)
    end
    edges = Edge[]
    @inbounds for i in 1:n
        for (j, d) in zip(nbrs[i], nbr_d[i])
            j == i && continue
            # Listed from both sides: d inside j's radius decides; a tie at it is looked up.
            r = nbr_d[j][end]
            (i < j || d > r || (d == r && !(i in nbrs[j]))) || continue
            push!(edges, edge(i, j, d))
        end
    end
    sort!(edges)

    parent = collect(1:n)
    sizes = ones(Int, n)
    # An edge the kNN graph does not hold is at least as long as the k_graph-th neighbor
    # distance of both its points, and weighs at least that and their core distances.
    # unseen[root] is the smallest such (weight, distance) in the component: Kruskal's
    # next edge is in the MST of the complete graph if it comes strictly before the bound
    # of either component it joins (it is then the first edge leaving that component).
    # Other edges are left to the Borůvka steps below.
    unseen = [k_graph == n - 1 ? (Inf, Inf) : (max(core_dists[i], nbr_d[i][end]), nbr_d[i][end])
              for i in 1:n]
    mst = Edge[]
    sizehint!(mst, n - 1)
    for e in edges
        ra = _uf_find(parent, e[5]); rb = _uf_find(parent, e[6])
        (ra == rb || (e[1], e[2]) >= max(unseen[ra], unseen[rb])) && continue
        u = min(unseen[ra], unseen[rb])
        _uf_union!(parent, sizes, ra, rb)
        unseen[_uf_find(parent, ra)] = u
        push!(mst, e)
        length(mst) == n - 1 && break
    end
    # The components left (clusters far apart, or joined only by edges the kNN graph
    # could not certify) are joined by Borůvka steps, so the tree is a minimum spanning
    # tree of the complete graph for every knn_graph_k. Each round finds, for every
    # component, its cheapest mutual-reachability edge to any other component, and adds
    # those edges. The stored neighbor lists are read first; then the tree is searched
    # from each point that could still have a cheaper edge, outward over the points
    # outside its component (k doubling), until their distance, a lower bound on the
    # weight of every edge still unread, exceeds the cheapest edge found so far.
    comp = Vector{Int}(undef, n)
    best = Vector{Edge}(undef, n)                        # by component root
    bound = copy(core_dists)                             # no edge out of i weighs less
    while length(mst) < n - 1
        fill!(best, (Inf, Inf, 0, 0, 0, 0))
        for i in 1:n
            comp[i] = _uf_find(parent, i)
        end
        for p in 1:n, (j, d) in zip(nbrs[p], nbr_d[p])
            comp[j] == comp[p] && continue
            best[comp[p]] = min(best[comp[p]], edge(p, j, d))
        end
        for p in 1:n
            cp = comp[p]
            bp = best[cp]
            max(bound[p], nbr_d[p][end]) <= bp[1] || continue
            n_out = n - sizes[cp]                        # points outside the component
            k_out = min(4, n_out)
            while true
                idxs, dists = NearestNeighbors.knn(tree, view(X, :, p), k_out, true,
                                                   j -> comp[j] == cp)
                # Components only grow, so the nearest point outside only recedes.
                bound[p] = max(bound[p], dists[1])
                for (j, d) in zip(idxs, dists)
                    d <= bp[1] || break
                    bp = min(bp, edge(p, j, d))
                end
                (dists[end] <= bp[1] && k_out < n_out) || break
                k_out = min(k_out * 2, n_out)
            end
            best[cp] = bp
        end
        for e in sort!([best[c] for c in 1:n if comp[c] == c])
            _uf_find(parent, e[5]) == _uf_find(parent, e[6]) && continue
            _uf_union!(parent, sizes, e[5], e[6])
            push!(mst, e)
        end
    end
    return sort!(mst)                                    # Borůvka edges came in last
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
    # MST edges ascending (smallest weight first → highest lambda).
    n_internal = n - 1
    h_left   = Vector{Int}(undef, n_internal)
    h_right  = Vector{Int}(undef, n_internal)
    h_lambda = Vector{Float64}(undef, n_internal)
    h_size   = Vector{Int}(undef, n_internal)
    node_size = ones(Int, 2n - 1)  # leaves 1..n size=1; internal will be filled
    # Per-component union-find that tracks the current "top node id" for each component.
    uf2_parent = collect(1:n)
    uf2_top    = collect(1:n)        # current top tree node id (1..n at start)
    uf2_rank   = zeros(Int, n)
    function uf2_find(x::Int)
        while uf2_parent[x] != x
            uf2_parent[x] = uf2_parent[uf2_parent[x]]
            x = uf2_parent[x]
        end
        return x
    end
    @inbounds for (k, (w, _, _, _, a, b)) in enumerate(mst)
        ra = uf2_find(a); rb = uf2_find(b)
        left_id  = uf2_top[ra]
        right_id = uf2_top[rb]
        new_id = n + k
        sz = node_size[left_id] + node_size[right_id]
        node_size[new_id] = sz
        h_left[k]   = left_id
        h_right[k]  = right_id
        # lambda = 1/d. Guard against d == 0 (coincident points) → ∞.
        h_lambda[k] = w > 0 ? 1.0 / w : Inf
        h_size[k]   = sz
        # union by rank
        if uf2_rank[ra] < uf2_rank[rb]
            ra, rb = rb, ra
        end
        uf2_parent[rb] = ra
        uf2_top[ra]    = new_id
        if uf2_rank[ra] == uf2_rank[rb]; uf2_rank[ra] += 1; end
    end
    root_id = n + n_internal  # = 2n - 1

    # --- Step 5: condense hierarchy ---------------------------------------
    # Walk top-down from root. Maintain mapping from internal-node id to
    # condensed-cluster id, and emit (parent, child, lambda_fall, child_size)
    # records for each "fall out" event (both branch-becomes-subcluster and
    # branch-falls-as-noise cases — the difference is captured in child_size:
    # >= min_cluster_size means subcluster, == 1 means single-point fall,
    # in between means a chunk that fell out as a unit).
    #
    # Cluster id 1 = root (the trivial whole-data cluster).
    next_cluster_id = 1
    # Per-internal-node, the condensed cluster id it belongs to.
    cluster_of_internal = zeros(Int, n_internal)
    cluster_of_internal[n_internal] = 1  # root internal node belongs to root cluster
    cluster_birth_lambda = Float64[0.0]  # cluster 1 (root) birth = 0
    cluster_parent       = Int[0]        # cluster 1 has no parent
    cluster_children     = Vector{Vector{Int}}(); push!(cluster_children, Int[])

    # Leaf assignment + per-point fall-out lambda (lambda at which point left
    # its innermost cluster as an individual — only set if it fell out as
    # noise; otherwise the point gets the cluster's death lambda set later).
    point_cluster = ones(Int, n)
    point_lambda  = zeros(Float64, n)
    point_fell_individually = falses(n)

    # Condensed-tree records as 4 parallel vectors.
    ct_parent     = Int[]
    ct_child      = Int[]   # 0 = single point fall (multiple records, one per point), >0 = sub-cluster id
    ct_lambda     = Float64[]
    ct_child_size = Int[]

    # Iterative DFS using an explicit stack to avoid Julia's recursion limit at
    # 600k points. Each stack frame is a tuple (node_id, current_cluster).
    stack = Tuple{Int,Int}[]
    push!(stack, (root_id, 1))
    # We also need a separate "fall stack" for descend_falling traversals.
    # To keep one loop, encode mode: (node_id, cluster, lambda_falling) where
    # lambda_falling >= 0 means "falling" descent; -1.0 means "normal" descent.
    fall_stack = Tuple{Int,Int,Float64}[]

    # Drop a sub-tree of points into a cluster as either "transient" (they
    # left the cluster individually while it was still alive) or "stable"
    # (the cluster died and they were full members up to that moment).
    # Transient points are noise w.r.t. the cluster; stable ones inherit
    # the cluster's selected-ancestor label via walk-up.
    function descend_falling_iter!(start_node::Int, cluster::Int, lambda_fall::Float64;
                                  transient::Bool)
        empty!(fall_stack)
        push!(fall_stack, (start_node, cluster, lambda_fall))
        while !isempty(fall_stack)
            (nid, c, lam) = pop!(fall_stack)
            if nid <= n
                point_cluster[nid] = c
                point_lambda[nid]  = lam
                point_fell_individually[nid] = transient
                continue
            end
            k = nid - n
            push!(fall_stack, (h_left[k], c, lam))
            push!(fall_stack, (h_right[k], c, lam))
        end
    end

    # Walk top-down. Track each cluster's death lambda so we can set
    # point_lambda for points that stay until cluster death.
    cluster_death_lambda = Vector{Float64}()  # 1-indexed, parallel to other cluster_* vecs
    push!(cluster_death_lambda, 0.0)  # placeholder for root; set later if root ever splits

    while !isempty(stack)
        (nid, current_cluster) = pop!(stack)
        if nid <= n
            point_cluster[nid] = current_cluster
            # point_lambda left as 0 here; resolved post-walk via cluster death lambda
            continue
        end
        k = nid - n
        cluster_of_internal[k] = current_cluster
        L  = h_left[k]
        R  = h_right[k]
        lam = h_lambda[k]
        size_L = node_size[L]
        size_R = node_size[R]
        if size_L >= min_cluster_size && size_R >= min_cluster_size
            # Real split — current_cluster dies, two children born.
            cluster_death_lambda[current_cluster] = lam
            c_left  = next_cluster_id + 1
            c_right = next_cluster_id + 2
            next_cluster_id += 2
            push!(cluster_birth_lambda, lam)
            push!(cluster_birth_lambda, lam)
            push!(cluster_parent, current_cluster)
            push!(cluster_parent, current_cluster)
            push!(cluster_children, Int[])
            push!(cluster_children, Int[])
            push!(cluster_death_lambda, 0.0)
            push!(cluster_death_lambda, 0.0)
            push!(cluster_children[current_cluster], c_left)
            push!(cluster_children[current_cluster], c_right)
            # Condensed-tree records: both children fell out of parent at lam.
            push!(ct_parent, current_cluster); push!(ct_child, c_left);  push!(ct_lambda, lam); push!(ct_child_size, size_L)
            push!(ct_parent, current_cluster); push!(ct_child, c_right); push!(ct_lambda, lam); push!(ct_child_size, size_R)
            push!(stack, (L, c_left))
            push!(stack, (R, c_right))
        elseif size_L >= min_cluster_size
            # Right side is too small → transient fall out (cluster still alive).
            descend_falling_iter!(R, current_cluster, lam; transient = true)
            push!(ct_parent, current_cluster); push!(ct_child, 0); push!(ct_lambda, lam); push!(ct_child_size, size_R)
            push!(stack, (L, current_cluster))
        elseif size_R >= min_cluster_size
            descend_falling_iter!(L, current_cluster, lam; transient = true)
            push!(ct_parent, current_cluster); push!(ct_child, 0); push!(ct_lambda, lam); push!(ct_child_size, size_L)
            push!(stack, (R, current_cluster))
        else
            # Both sides too small — cluster dies. Points are stable members up to death.
            cluster_death_lambda[current_cluster] = lam
            descend_falling_iter!(L, current_cluster, lam; transient = false)
            descend_falling_iter!(R, current_cluster, lam; transient = false)
            push!(ct_parent, current_cluster); push!(ct_child, 0); push!(ct_lambda, lam); push!(ct_child_size, size_L)
            push!(ct_parent, current_cluster); push!(ct_child, 0); push!(ct_lambda, lam); push!(ct_child_size, size_R)
        end
    end

    # For points whose lambda wasn't set (they stayed in their innermost
    # cluster until that cluster died at split), set point_lambda to the
    # cluster's death lambda. If a cluster never died (e.g. a tiny dataset
    # where root is stable), we leave lambda at 0 — those points contribute
    # nothing to stability.
    @inbounds for p in 1:n
        if !point_fell_individually[p]
            c = point_cluster[p]
            point_lambda[p] = cluster_death_lambda[c]
        end
    end

    n_total_clusters = next_cluster_id
    # --- Step 6: stability per cluster ------------------------------------
    # Use the condensed tree records to credit each parent at the moment its
    # child fell out, weighted by child_size. This matches the canonical
    # HDBSCAN formula. Root's birth = 0 means root stability is unbounded
    # in principle; we exclude root from selection regardless (it's the
    # trivial whole-data cluster).
    stability = zeros(Float64, n_total_clusters)
    @inbounds for k in eachindex(ct_parent)
        p   = ct_parent[k]
        lam = ct_lambda[k]
        sz  = ct_child_size[k]
        b   = cluster_birth_lambda[p]
        if isfinite(lam) && isfinite(b)
            stability[p] += (lam - b) * sz
        end
    end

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
        # Order: process by decreasing cluster id (children get id > parent
        # by construction — we always birth two children with ids > parent).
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
                child_sum = 0.0
                for ck in kids
                    child_sum += best_stab[ck]
                end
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

    # --- Final assignment: each point → its deepest selected ancestor cluster.
    # Walk up from point_cluster[p] via cluster_parent, taking the first
    # selected cluster encountered. If none selected, point is noise (id=0).
    selected_ids = findall(selected)  # original cluster ids 1..n_total_clusters
    id_map = Dict{Int,Int}()
    for (k, c) in enumerate(selected_ids)
        id_map[c] = k
    end

    # Fraction of a cluster's λ-life a transient (individually-fallen) point must
    # have survived to count as a member rather than weakly-attached halo. A point
    # that peeled off near the cluster's birth (≈ density-connected background that
    # the MST routed onto the cluster's side) is dropped to noise; one that survived
    # deep into the cluster's life is a genuine edge member and is kept. (GLOSH-style;
    # a blanket transient→noise rule over-prunes, since a Gaussian cluster sheds most
    # of its members transiently.)
    halo_min_life_frac = halo_trim_frac

    assignments = Vector{Int}(undef, n)
    @inbounds for p in 1:n
        # Walk up from the point's innermost cluster to find the deepest selected
        # ancestor. If none selected, the point is noise.
        c = point_cluster[p]
        while c > 0 && !selected[c]
            c = cluster_parent[c]
        end
        if !(c > 0 && selected[c])
            assignments[p] = 0
            continue
        end
        # Halo pruning: a transient point that left the cluster it is labeled with
        # (c) very close to that cluster's birth is weakly attached → noise (see
        # descend_falling_iter!). A point that left a descendant of c instead was in c
        # until c split, all of c's λ-life, so it is a member.
        if point_fell_individually[p] && point_cluster[p] == c
            birth = cluster_birth_lambda[c]
            death = cluster_death_lambda[c]
            # A cluster held to λ = ∞ by coincident points has no λ-life to take a fraction of.
            if isfinite(death) && death > birth && (point_lambda[p] - birth) < halo_min_life_frac * (death - birth)
                assignments[p] = 0
                continue
            end
        end
        assignments[p] = id_map[c]
    end

    final_persistence = [stability[c] for c in selected_ids]
    final_birth       = [cluster_birth_lambda[c] for c in selected_ids]
    return (assignments = assignments,
            persistence = final_persistence,
            lambda_birth = final_birth,
            n_clusters = length(selected_ids))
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
