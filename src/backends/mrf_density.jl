# MRF density-regime clustering backend.
#
# Adaptive-density clustering pipeline that auto-handles datasets with
# multiple density regimes (e.g. dSTORM data containing tight ~25 nm
# aggregates alongside μm-scale extended structure) without per-dataset
# parameter tuning.
#
# Pipeline (per group when `per_dataset=true`):
#   1. Per-emitter Voronoi density ρᵢ = 1/Aᵢ → log ρᵢ.
#   2. Regime assignment via:
#       (a) explicit `regime_thresholds` (hard binning),
#       (b) calibrated `regime_gaussians` (soft Gaussian unaries), or
#       (c) `n_regimes`-component 1D Gaussian mixture EM on log ρ
#           → sorted ascending by mean (regime 1 = lowest density).
#      Per-emitter unary cost matrix `U[i, k] = -log(w_k * N(log_rho[i] | μ_k, σ_k²))`.
#   3. Multi-class Potts MRF refinement via Iterated Conditional Modes (ICM)
#      over the graph of neighboring Voronoi cells (default) or a k-NN graph.
#      Auto-tuned smoothness λ when not user-overridden.
#   4. Connected components on the foreground (regime ≥ 2) over the same
#      neighbor graph, with `min_points` size filter.
#
# Convention: regime 1 (lowest density) is treated as noise/background;
# regimes 2..n_regimes form the foreground from which clusters are
# extracted via connected components on the neighbor graph.
#
# Output:
# - `emitter.id`: 0 (noise) or cluster id 1..K (per group, V3 namespacing).
# - `metadata["mrf_regime_per_emitter"]::Vector{Int}`: per-emitter regime
#   in 0..n_regimes (0 = ungroupable, 1 = lowest, n_regimes = highest),
#   in original emitter order.
# - `metadata["mrf_lambda_used"]::Vector{Float64}`: per-group λ actually
#   used (auto or explicit), in `_group_by_dataset` order.
# - `metadata["mrf_regime_means"]::Vector{Vector{Float64}}`: per-group
#   GMM component means in log-density space (sorted ascending), in
#   `_group_by_dataset` order. When `regime_thresholds` is supplied the
#   per-group entry is filled with `NaN`s of length `n_regimes` to signal
#   "manual hard binning, no Gaussian fit"; when `regime_gaussians` is
#   supplied, the calibrated means are recorded.
#
# 2D only — DelaunayTriangulation.jl does not provide 3D Voronoi (V7).

import Statistics

"""
    MRFDensityClusterConfig(; n_regimes=2, regime_thresholds=nothing,
                              regime_gaussians=nothing,
                              density_estimator=:voronoi, density_k=20,
                              smoothness_lambda=nothing,
                              graph_kind=:delaunay, graph_k=8,
                              inference=:icm, icm_iters=50,
                              min_points=5, use_3d=false,
                              per_dataset=true, remove_unclustered=false)

Adaptive-density clustering via per-emitter density → multi-component GMM
regime assignment → multi-class Potts MRF refinement → connected components
on the foreground.

Designed for SMLM data with multiple density regimes (e.g. one low-density
background + one or more higher-density structures) where a single global
ε would either over-merge or over-split. The MRF smoothness term enforces
spatial coherence — points surrounded by foreground neighbors stay foreground
even if their individual density is borderline (fixes "missing middles");
isolated tight knots in a low-density sea get pulled back to background
(fixes spurious-small-cluster artifacts).

# Density estimator
Voronoi density (1/cell area) is the simplest local estimator but its noise
scale is large (σ_log ≈ 1) because it averages over a single Voronoi cell.
For thin elongated structures (width comparable to nearest-neighbor distance,
e.g. dSTORM fibers narrower than ~100 nm at high density) Voronoi cells span
the patch boundary and inflate, dragging interior densities toward background
and producing a false-negative band at patch interiors. The kNN density
estimator `ρ_k = k / (π · r_k²)` inside the field (Loftsgaarden-Quesenberry 1965) integrates
over the k nearest neighbors and reduces noise to σ_log ≈ 1/√k, recovering
patch-interior detection at the cost of some boundary blur. Default
`density_estimator=:voronoi` preserves backward compatibility; switch to
`:knn` (with `density_k=20-30`) for thin-fiber-bearing datasets.

# Fields
- `n_regimes::Int = 2`: number of density regimes. Lowest is treated as
  background/noise; higher regimes form the foreground.
- `regime_thresholds::Union{Nothing, Vector{Float64}} = nothing`: optional
  explicit log-density thresholds, length `n_regimes - 1`, sorted ascending.
  When provided, GMM is bypassed and points are binned directly with hard
  unaries. This is useful as a conservative low-contrast stabilizer, but
  borderline points cannot be rescued by spatial neighbors (unless `smoothness_lambda`
  times the number of disagreeing neighbors exceeds the penalty of 1e6). A density level
  means what the estimator measures: thresholds and Gaussians from
  [`calibrate_regime_thresholds`](@ref) and [`calibrate_regime_gaussians`](@ref) carry the
  settings they were measured with, and `cluster` warns when this config has others.
- `regime_gaussians::Union{Nothing, NamedTuple} = nothing`: optional calibrated
  Gaussian emission model `(means, vars, weights)` in log-density space. When
  provided, GMM is bypassed but soft unaries are preserved, so the Potts prior
  can still flip borderline interior points. With a soft model (this one or the
  automatic fit), the odds of a denser regime never fall as the density rises, also
  where a wide component of the fit would win again on the far side of a narrow one, so
  the sparsest localizations, such as those outside a cell, are not the highest regime.
- `density_estimator::Symbol = :voronoi`: per-emitter density estimator.
  `:voronoi` uses 1/Voronoi-cell-area; `:knn` uses k / (π · r_k²) where
  `r_k` is the `density_k`-th nearest-neighbor distance. Near the border of the data,
  only the part of the circle inside their bounding box counts as area. The calibration
  functions default to `:knn`, so state it here and there when you use them.
- `density_k::Int = 20`: k for the kNN density estimator when
  `density_estimator=:knn`. Ignored for `:voronoi`. Larger k → lower
  variance, more boundary blur; recommended range 10-50.
- `smoothness_lambda::Union{Nothing, Float64} = nothing`: MRF smoothness
  weight. When `nothing`, auto-set per group to `max(1e-6, MAD(U_max - U_min))`
  where MAD is the median absolute deviation of the per-emitter unary range.
- `graph_kind::Symbol = :delaunay`: neighbor graph for both the MRF and the
  CC step. `:delaunay` links the points whose Voronoi cells, clipped to the
  convex hull, share a side; it reuses the tessellation from step 1 (free, requires
  `density_estimator=:voronoi`); `:knn` builds a symmetrized k-NN graph
  (uses `graph_k`). When `density_estimator=:knn` AND `graph_kind=:delaunay`,
  a Delaunay triangulation is still computed to produce the neighbor graph.
  Whenever a tessellation is built (`density_estimator=:voronoi` or
  `graph_kind=:delaunay`), it raises `ArgumentError` on the groups
  `VoronoiConfig` rejects, judged after conversion to `Float64`: duplicate
  `(x, y)` coordinates, points on a straight line or closer to one than about
  1e-8 to 1e-7 of their span, or coordinates out of range.
- `graph_k::Int = 8`: k for the kNN graph when `graph_kind=:knn`. Ignored
  for `:delaunay`.
- `inference::Symbol = :icm`: MRF inference algorithm. Only `:icm`
  (Iterated Conditional Modes) is supported in v1; future graph-cut
  inference would land here.
- `icm_iters::Int = 50`: maximum ICM passes; terminates early when no
  point changes label in a full pass.
- `min_points::Int = 5`: minimum cluster size after CC; smaller components
  are demoted to noise.
- `use_3d::Bool = false`: must be `false`. 3D Voronoi tessellation is not
  supported (DelaunayTriangulation.jl is 2D only); passing `true` raises
  `ArgumentError`.
- `per_dataset::Bool = true`: when `true`, run the full pipeline per dataset
  so each cell's density distribution is fit independently.
- `remove_unclustered::Bool = false`: drop noise emitters from the output.

# Outputs
Standard `(smld_out, info)` tuple. Per-cluster cluster ids in `emitter.id`
(`0` = noise / lowest regime / sub-min component, `1..K` = cluster).
HDBSCAN-style metadata stamped onto `smld_out.metadata`:

- `metadata["mrf_regime_per_emitter"]::Vector{Int}` of length `n_locs_in`,
  in original emitter order. Values: 0 (ungroupable / group too small),
  1 (lowest density / background), ..., `n_regimes` (highest density).
- `metadata["mrf_lambda_used"]::Vector{Float64}`: per-group λ used; with `per_dataset`,
  entry `d` belongs to dataset `d` of `1:n_datasets` (`NaN` for one without localizations), also below.
- `metadata["mrf_regime_means"]::Vector{Vector{Float64}}`: per-group Gaussian
  component means (sorted ascending) in log-density space; vector of `NaN`s
  when hard `regime_thresholds` were provided.

# Example
```julia
# 2-regime auto: GMM finds the foreground/background split per dataset
cfg = MRFDensityClusterConfig()
(smld_out, info) = cluster(smld, cfg)
regimes = smld_out.metadata["mrf_regime_per_emitter"]

# 3-regime with manual thresholds (e.g. learned from training data)
cfg2 = MRFDensityClusterConfig(n_regimes = 3,
                               regime_thresholds = [3.5, 5.0],
                               min_points = 10)
```

See also: [`AbstractClusterConfig`](@ref), [`ClusterInfo`](@ref),
[`cluster`](@ref), [`VoronoiDensityConfig`](@ref) (the read-only sibling
that only exposes per-emitter densities without clustering).
"""
Base.@kwdef struct MRFDensityClusterConfig <: AbstractClusterConfig
    n_regimes::Int = 2
    regime_thresholds::Union{Nothing, AbstractVector{Float64}} = nothing
    regime_gaussians::Union{Nothing, NamedTuple} = nothing
    density_estimator::Symbol = :voronoi
    density_k::Int = 20
    smoothness_lambda::Union{Nothing, Float64} = nothing
    graph_kind::Symbol = :delaunay
    graph_k::Int = 8
    inference::Symbol = :icm
    icm_iters::Int = 50
    min_points::Int = 5
    use_3d::Bool = false
    per_dataset::Bool = true
    remove_unclustered::Bool = false
end

# ----------------------------------------------------------------------------
# 1D multi-component Gaussian mixture EM. Returns (means, vars, weights),
# all sorted ascending by mean. Returns `nothing` if the fit fails (all points
# identical density, n < n_components, etc.); see _fit_regimes for a collapsed variance.
# ----------------------------------------------------------------------------
const _VAR_FLOOR = 1e-12
function _gmm_em_1d(x::Vector{Float64}, k::Int;
                    max_iters::Int = 100, tol::Float64 = 1e-5,
                    var_floor::Float64 = _VAR_FLOOR)
    n = length(x)
    if n < k || n == 0
        return nothing
    end
    # Bail out if all points identical (variance collapse is unavoidable).
    xmin, xmax = extrema(x)
    if xmin == xmax
        return nothing
    end

    # Init: means from quantiles (deterministic given x, no randomness),
    # variance from overall sample variance, equal weights.
    sx = sort(x)
    μ = Vector{Float64}(undef, k)
    @inbounds for j in 1:k
        q = j / (k + 1)
        idx = clamp(Int(floor(q * n)) + 1, 1, n)
        μ[j] = sx[idx]
    end
    # Overall sample variance.
    mx = sum(x) / n
    σ2_init = sum((xi - mx)^2 for xi in x) / max(n - 1, 1)
    σ2_init = max(σ2_init, var_floor * 100)
    σ2 = fill(σ2_init, k)
    w = fill(1.0 / k, k)

    log_resp = Matrix{Float64}(undef, n, k)
    prev_ll = -Inf
    for iter in 1:max_iters
        # E-step: log responsibilities via logsumexp.
        @inbounds for i in 1:n
            for j in 1:k
                lp = log(max(w[j], 1e-300)) - 0.5 * (log(2π * σ2[j]) + (x[i] - μ[j])^2 / σ2[j])
                log_resp[i, j] = lp
            end
        end
        # logsumexp per row.
        ll = 0.0
        @inbounds for i in 1:n
            row_max = log_resp[i, 1]
            for j in 2:k
                if log_resp[i, j] > row_max
                    row_max = log_resp[i, j]
                end
            end
            s = 0.0
            for j in 1:k
                s += exp(log_resp[i, j] - row_max)
            end
            lse = row_max + log(s)
            ll += lse
            for j in 1:k
                log_resp[i, j] -= lse  # now log of normalized responsibility
            end
        end
        # M-step.
        @inbounds for j in 1:k
            sum_r = 0.0
            sum_rx = 0.0
            for i in 1:n
                r = exp(log_resp[i, j])
                sum_r += r
                sum_rx += r * x[i]
            end
            if sum_r < 1e-12
                # Component starved — bail to caller, who will fall back.
                return nothing
            end
            μ_new = sum_rx / sum_r
            sum_rs = 0.0
            for i in 1:n
                r = exp(log_resp[i, j])
                sum_rs += r * (x[i] - μ_new)^2
            end
            σ2_new = max(sum_rs / sum_r, var_floor)
            μ[j] = μ_new
            σ2[j] = σ2_new
            w[j] = sum_r / n
        end
        # Convergence check.
        if abs(ll - prev_ll) < tol
            break
        end
        prev_ll = ll
    end

    # Sort components ascending by mean so regime 1 = lowest density.
    perm = sortperm(μ)
    μ = μ[perm]
    σ2 = σ2[perm]
    w = w[perm]
    return (means = μ, vars = σ2, weights = w)
end

# The fit of the density regimes, or `nothing`: when every component collapsed on one density,
# as with a few localizations on a grid, there is no spread to tell regimes from. One of
# several can collapse in a good fit: with kNN densities two localizations that are each
# other's k-th neighbor have exactly the same density.
function _fit_regimes(log_rho::Vector{Float64}, n_regimes::Int)
    fit = _gmm_em_1d(log_rho, n_regimes)
    return fit === nothing || all(<=(_VAR_FLOOR), fit.vars) ? nothing : fit
end

# ----------------------------------------------------------------------------
# Bayes decision boundary between two 1D Gaussians with weights (μ1 < μ2), where
# log(w1) + log N(x|μ1, σ1²) = log(w2) + log N(x|μ2, σ2²). Multiplying both sides
# by −2 gives the quadratic A x² + B x + C = 0 below (the Gaussian normalizers
# contribute +log σ1² − log σ2² to C); its left side is 2 g(x) with
# g = log(w2 N2) − log(w1 N1), the log-odds of the upper component.
#
# The vertex of g lies beyond the mean of the narrower component, so g rises
# across [μ1, μ2]: the boundary is the root where g rises, (−B + √Δ)/(2A),
# whether or not it lies between the means. (When both means fall on the same
# side of it, the lighter component wins only beyond its own mean; that is still
# where the hard regime changes.) When the weighted densities never cross, one
# component wins everywhere and the boundary is where the upper regime starts:
# −Inf if the upper component wins everywhere, +Inf if it never does. Only two
# identical weighted components (no preference anywhere) give the shared mean.
#
# The quadratic is solved in t = x − c, c the mean of the narrower component
# (_centered_quadratic), and the boundary is c + t.
# ----------------------------------------------------------------------------
function _gaussian_decision_boundary(μ1::Float64, σ²1::Float64, w1::Float64,
                                      μ2::Float64, σ²2::Float64, w2::Float64)
    return _boundary(_centered_quadratic(μ1, σ²1, w1, μ2, σ²2, w2))
end

# The rising root of a pair's centered quadratic Q (see _centered_quadratic).
function _boundary(Q)
    if Q.A == 0
        # Equal variances: 2g = Bt + C, rising for μ1 < μ2, with its root at the
        # midpoint shifted by the weights (exactly the midpoint for equal weights).
        # With equal means too, 2g = C everywhere: the heavier component wins
        # everywhere.
        Q.B != 0 && return _equal_variance_root(Q)
        return Q.C > 0 ? -Inf : Q.C < 0 ? Inf : (Q.μ1 + Q.μ2) / 2
    end
    if Q.Δ <= 0
        # No sign change: 2g has the sign of A everywhere (A > 0: upper wins).
        return Q.A > 0 ? -Inf : Inf
    end
    s = sqrt(Q.Δ)
    # The rising root (−B + s)/(2A); for B > 0 the same root as 2C/(−B − s),
    # which avoids cancellation when the variances are nearly equal.
    return Q.c + (Q.B > 0 ? 2.0 * Q.C / (-Q.B - s) : (-Q.B + s) / (2.0 * Q.A))
end

# The root of the equal-variance line 2g = (2δ/σ²)(x − μ1) + L − δ²/σ²:
# (μ1 + μ2)/2 − L σ²/(2δ), exactly the midpoint when L = 0.
function _equal_variance_root(Q)
    mid = (Q.μ1 + Q.μ2) / 2
    Q.L == 0 && return mid
    δ = Q.μ2 - Q.μ1
    s = Q.σ²1 / δ                    # overflows only for an enormous variance
    return isfinite(s) ? mid - Q.L / 2 * s : mid - Q.L / (2δ) * Q.σ²1
end

# L = log(σ1²/σ2²) − 2 log(w1/w2) = log(r), r = σ1² w2² / (σ2² w1²). Two separately
# rounded logs carry an error of the size of the logs, larger than L when they
# nearly cancel. So r = N/D is formed exactly in integers (Float64 values are
# exact rationals), and only integer arithmetic turns it into a Float64 (no
# BigFloat, whose precision is a global setting): L is exactly 0 when r = 1; for
# |r − 1| < 1/2 it is log1p of (N − D)/D; otherwise r = f·2^e with f in (1/2, 2)
# and L = log f + e log 2, which cannot overflow. Either way L carries an error
# of a few units in its last place. Equal variances and weights give r = 1
# without the integer arithmetic.
function _log_ratio_exact(σ²1::Float64, σ²2::Float64, w1::Float64, w2::Float64)
    σ²1 == σ²2 && w1 == w2 && return 0.0
    q(x) = Rational{BigInt}(x)
    r = q(σ²1) * q(w2)^2 / (q(σ²2) * q(w1)^2)
    N, D = numerator(r), denominator(r)
    n = N - D
    n == 0 && return 0.0
    if 2 * abs(n) < D
        k = ndigits(D; base = 2) - ndigits(n; base = 2) + 64     # quotient of 64+ bits
        return log1p(ldexp(Float64((n << k) ÷ D), -k))
    end
    e = ndigits(N; base = 2) - ndigits(D; base = 2)              # 2^(e-1) < r < 2^(e+1)
    s = 64 - e                                                   # r·2^s in (2^63, 2^65)
    m = s >= 0 ? (N << s) ÷ D : N ÷ (D << -s)
    return log(ldexp(Float64(m), -64)) + e * log(2.0)
end

# ----------------------------------------------------------------------------
# The quadratic 2g = A x² + B x + C above, written in t = x − c, c the mean of
# the narrower component (μ1 when the variances are equal). With δ = μ2 − μ1 and
# L = log(σ1²/σ2²) − 2 log(w1/w2):
#   c = μ1:  2g = A t² + (2δ/σ2²) t + (L − δ²/σ2²)
#   c = μ2:  2g = A t² + (2δ/σ1²) t + (L + δ²/σ1²)
# and either way the discriminant is Δ = 4(δ²/(σ1²σ2²) − A L).
# Every coefficient is built from differences of the inputs: A from σ2² − σ1²,
# L from the exact ratio (_log_ratio_exact), Δ from the identity above, which
# does not depend on the center (centered on the broader mean, B² − 4AC would
# cancel two huge terms; centered on the narrower one it is about as accurate).
# Squared means are never subtracted. So nearly equal means, variances or
# weights keep their digits, and Δ cancels only as much as the pair is close to
# tangent.
#
# An exact tangency needs δ = 0: otherwise Δ = 0 would need A ≠ 0 and
# L = δ²/(σ1² σ2² A), a nonzero rational number, while L = log(r) with r
# rational is irrational unless r = 1. At δ = 0 the pair touches exactly when
# r = 1, where L is exactly 0. The variances come from the fit, floored at 1e-12,
# so the coefficients stay finite. Returns a named tuple with A, B, C, Δ, c, L
# and the pair's μ1, μ2 and σ²1.
# ----------------------------------------------------------------------------
function _centered_quadratic(μ1::Float64, σ²1::Float64, w1::Float64,
                             μ2::Float64, σ²2::Float64, w2::Float64)
    δ = μ2 - μ1
    # 1/σ1² − 1/σ2²: from the difference when the variances are within a factor 2
    # (exact then), else directly (no cancellation, and no overflow at extremes).
    A = 0.5 < σ²1 / σ²2 < 2.0 ? (σ²2 - σ²1) / σ²1 / σ²2 : 1.0 / σ²1 - 1.0 / σ²2
    L = _log_ratio_exact(σ²1, σ²2, w1, w2)
    Δ = 4.0 * (δ^2 / σ²1 / σ²2 - A * L)
    B, C, c = σ²2 < σ²1 ? (2.0 * δ / σ²1, L + δ^2 / σ²1, μ2) :
                          (2.0 * δ / σ²2, L - δ^2 / σ²2, μ1)
    return (A = A, B = B, C = C, Δ = Δ, c = c, L = L, μ1 = μ1, μ2 = μ2, σ²1 = σ²1)
end

# 2[log(w2 N2) − log(w1 N1)] at x from the pair's centered quadratic: positive
# where component 2's weighted density is the higher, with no difference of two
# separately rounded log densities.
function _log_odds2(Q, x::Float64)
    t = x - Q.c
    return (Q.A * t + Q.B) * t + Q.C
end

# ----------------------------------------------------------------------------
# Every point where two weighted Gaussians have equal weighted log-density
# (the real roots of the quadratic above; none, one or two), in a
# cancellation-free form. Used to split a line into pieces on which the order of
# the weighted densities does not change.
# ----------------------------------------------------------------------------
function _gaussian_crossings(μ1::Float64, σ²1::Float64, w1::Float64,
                             μ2::Float64, σ²2::Float64, w2::Float64)
    return _crossings(_centered_quadratic(μ1, σ²1, w1, μ2, σ²2, w2))
end

function _crossings(Q)
    if Q.A == 0
        return Q.B != 0 ? [_equal_variance_root(Q)] : Float64[]
    end
    Q.Δ > 0 || return Float64[]
    q = -(Q.B + copysign(sqrt(Q.Δ), Q.B)) / 2
    return [Q.c + q / Q.A, Q.c + Q.C / q]
end

# Whether component k has the highest weighted density among the components S
# (ties allowed) on some stretch of positive width in (lo, hi); touching the top
# at a single point does not count. Between consecutive pairwise crossings the
# order of the weighted densities is fixed, so testing one point per piece is
# exact for that; each pair is compared by the sign of its log-odds quadratic.
# Q[(i, j)] and X[(i, j)] (i < j) are the pair's quadratic and crossings.
function _wins_in(k::Int, lo::Float64, hi::Float64, S::Vector{Int}, Q, X)
    ahead(j, x) = j == k || (j < k ? _log_odds2(Q[(j, k)], x) >= 0 : _log_odds2(Q[(k, j)], x) <= 0)
    cuts = Float64[]
    for a in S, c in S
        a < c || continue
        for r in X[(a, c)]
            lo < r < hi && push!(cuts, r)
        end
    end
    edges = [lo; sort!(cuts); hi]
    for i in 1:(length(edges) - 1)
        a, c = edges[i], edges[i + 1]
        a < c || continue
        x = isfinite(a) && isfinite(c) ? (a + c) / 2 :
            isfinite(a) ? a + 1 + abs(a) : isfinite(c) ? c - 1 - abs(c) : 0.0
        all(j -> ahead(j, x), S) && return true
    end
    return false
end

# Upper-envelope walk over the components S (mean order): the Bayes boundary
# between consecutive kept components; one whose lower boundary is not below its
# upper boundary is dropped. Returns the kept components and the boundaries
# between them.
function _envelope_walk(S::Vector{Int}, b)
    kept = Int[]
    bnd = Float64[]       # bnd[a] = boundary between kept[a] and kept[a+1]
    for j in S
        while !isempty(kept)
            bj = b(kept[end], j)
            if !isempty(bnd) && bj <= bnd[end]
                pop!(kept); pop!(bnd)
            else
                push!(bnd, bj)
                break
            end
        end
        push!(kept, j)
    end
    return kept, bnd
end

const _PairQuadratic = NamedTuple{(:A, :B, :C, :Δ, :c, :L, :μ1, :μ2, :σ²1), NTuple{9,Float64}}

# Values per component pair (i, j), i < j, computed on first use.
struct _PairCache{T,F}
    f::F
    d::Dict{Tuple{Int,Int},T}
end
_PairCache{T}(f::F) where {T,F} = _PairCache{T,F}(f, Dict{Tuple{Int,Int},T}())
function Base.getindex(c::_PairCache, p::Tuple{Int,Int})
    @assert p[1] < p[2] "pair cache keys are (i, j) with i < j"
    return get!(() -> c.f(p), c.d, p)
end

# ----------------------------------------------------------------------------
# Hard-regime thresholds from a mean-sorted Gaussian fit; the rules are stated
# once, in the calibrate_regime_thresholds docstring ("Boundary computation").
# 1. A component whose weighted density is below another's everywhere (pairwise
#    boundary +Inf with a lower one, −Inf with an upper one) is removed.
# 2. The rest are walked along the upper envelope (_envelope_walk).
# 3. A kept component that never has the highest weighted density, among the
#    components not removed, on a stretch of its own interval (_wins_in) is
#    removed and the walk reruns, until none is removed (at most K passes; a
#    lone component always passes).
# Removed components get empty regimes; at either end through −Inf or +Inf.
# Each pair's quadratic, boundary and crossings are computed once, when first
# needed (the dominance test stops at the first dominating component).
# ----------------------------------------------------------------------------
function _regime_thresholds(fit)
    μ, σ², w = fit.means, fit.vars, fit.weights
    K = length(μ)
    Q = _PairCache{_PairQuadratic}(p -> _centered_quadratic(μ[p[1]], σ²[p[1]], w[p[1]],
                                                            μ[p[2]], σ²[p[2]], w[p[2]]))
    X = _PairCache{Vector{Float64}}(p -> _crossings(Q[p]))
    Bd = _PairCache{Float64}(p -> _boundary(Q[p]))
    b(i, j) = Bd[(i, j)]
    # Rule 1: j is removed if some i is above it everywhere (pairwise boundary +Inf
    # with a lower i, −Inf with an upper one). Only a component at least as broad
    # can be above another everywhere, so candidates are tried broadest first,
    # which usually reaches a dominator early; the result does not depend on the
    # order. Dominance is antisymmetric and transitive, so some component
    # survives; the guard covers rounding at a near-tangent pair.
    above(i, j) = i < j ? b(i, j) == Inf : b(j, i) == -Inf
    by_breadth = sortperm(σ²; rev = true)
    alive = [!any(i -> i != j && above(i, j), by_breadth) for j in 1:K]
    any(alive) || fill!(alive, true)
    while true
        S = findall(alive)
        kept, bnd = _envelope_walk(S, b)
        lo = [-Inf; bnd]
        hi = [bnd; Inf]
        loser = findfirst(a -> !_wins_in(kept[a], lo[a], hi[a], S, Q, X), eachindex(kept))
        if loser === nothing
            thresholds = Vector{Float64}(undef, K - 1)
            thresholds[1:(kept[1] - 1)] .= -Inf
            for a in 1:(length(kept) - 1)
                thresholds[kept[a]:(kept[a + 1] - 1)] .= bnd[a]
            end
            thresholds[kept[end]:(K - 1)] .= Inf
            return thresholds
        end
        alive[kept[loser]] = false
    end
end

# The log density log(1/a) of a Voronoi cell of area a > 0 (µm²). Below an area of
# 1/floatmax the reciprocal overflows, so −log(a) is used there; for every other
# area the value is the log of the rounded reciprocal, as before.
_log_inv_area(a::Float64) = (r = 1.0 / a; isfinite(r) ? log(r) : -log(a))

# The log densities the calibration fits: with per_dataset, those `cluster` computes when it
# clusters each dataset separately, groups of fewer than 3 points left out as there.
function _log_density_values(smld::SMLMData.BasicSMLD,
                             density_estimator::Symbol,
                             density_k::Int,
                             per_dataset::Bool)
    log_rho = Float64[]
    for idxs in _group_by_dataset(smld, per_dataset)
        length(idxs) < 3 && continue
        sub = view(smld.emitters, idxs)
        if density_estimator === :voronoi
            areas, _ = _voronoi_areas(sub)
            @inbounds for a in areas
                (isfinite(a) && a > 0) || continue
                push!(log_rho, _log_inv_area(a))
            end
        else  # :knn
            densities = _knn_density(_coords_matrix(sub, false), density_k)
            @inbounds for d in densities
                (isfinite(d) && d > 0) || continue
                push!(log_rho, log(d))
            end
        end
    end
    return log_rho
end

# How densities were measured: what must agree between a calibration and the clustering that
# uses its levels. density_k is 0 for Voronoi cells, which have none. n_added is the number of
# datasets taken as one, whose densities add up where they overlap; 1 with per_dataset.
function _measured(smld::SMLMData.BasicSMLD, density_estimator::Symbol, density_k::Int, per_dataset::Bool)
    n_added = per_dataset ? 1 : length(unique(e.dataset for e in smld.emitters))
    return (; density_estimator, density_k = density_estimator === :knn ? density_k : 0, n_added)
end

# The thresholds of a calibration, with the way the densities were measured.
struct RegimeThresholds <: AbstractVector{Float64}
    values::Vector{Float64}
    measured::@NamedTuple{density_estimator::Symbol, density_k::Int, n_added::Int}
end
Base.size(t::RegimeThresholds) = size(t.values)
Base.getindex(t::RegimeThresholds, i::Int) = t.values[i]
Base.setindex!(t::RegimeThresholds, v, i::Int) = (t.values[i] = v; t)
Base.IndexStyle(::Type{RegimeThresholds}) = IndexLinear()
# The memory layout of the values, for code that writes an array from its pointer (HDF5).
Base.strides(t::RegimeThresholds) = strides(t.values)
Base.elsize(::Type{RegimeThresholds}) = sizeof(Float64)
Base.unsafe_convert(::Type{Ptr{Float64}}, t::RegimeThresholds) = Base.unsafe_convert(Ptr{Float64}, t.values)

# Warn when calibrated levels (thresholds or Gaussians) were measured in another way than cfg
# measures this SMLD. Levels without `measured` are the user's own.
function _warn_other_density(levels, cfg::MRFDensityClusterConfig, smld::SMLMData.BasicSMLD)
    hasproperty(levels, :measured) || return nothing
    here = _measured(smld, cfg.density_estimator, cfg.density_k, cfg.per_dataset)
    levels.measured == here && return nothing
    say(m) = (m.density_estimator === :knn ? "the $(m.density_k) nearest neighbors (:knn)" : "Voronoi cells (:voronoi)") *
             (m.n_added == 1 ? ", each dataset by itself" : ", $(m.n_added) datasets taken as one")
    @warn "MRFDensityClusterConfig: the density levels were calibrated with $(say(levels.measured)), " *
          "and this clustering measures the density with $(say(here)). The same level then stands for " *
          "another density. Give the calibration and the config the same density_estimator, density_k " *
          "and per_dataset."
    return nothing
end

function _validate_regime_gaussians(regime_gaussians, n_regimes::Int, caller::AbstractString)
    all(k -> haskey(regime_gaussians, k), (:means, :vars, :weights)) ||
        throw(ArgumentError("$caller.regime_gaussians needs means, vars and weights (got $(keys(regime_gaussians)))"))
    means = Float64.(collect(regime_gaussians.means))
    vars = Float64.(collect(regime_gaussians.vars))
    weights = Float64.(collect(regime_gaussians.weights))

    length(means) == n_regimes ||
        throw(ArgumentError("$caller.regime_gaussians.means length must equal n_regimes = $n_regimes (got $(length(means)))"))
    length(vars) == n_regimes ||
        throw(ArgumentError("$caller.regime_gaussians.vars length must equal n_regimes = $n_regimes (got $(length(vars)))"))
    length(weights) == n_regimes ||
        throw(ArgumentError("$caller.regime_gaussians.weights length must equal n_regimes = $n_regimes (got $(length(weights)))"))
    all(isfinite, means) ||
        throw(ArgumentError("$caller.regime_gaussians.means must be finite"))
    issorted(means) ||
        throw(ArgumentError("$caller.regime_gaussians.means must be sorted ascending (got $means)"))
    all(v -> isfinite(v) && v > 0, vars) ||
        throw(ArgumentError("$caller.regime_gaussians.vars must be finite and > 0"))
    all(w -> isfinite(w) && w > 0, weights) ||
        throw(ArgumentError("$caller.regime_gaussians.weights must be finite and > 0"))
    weight_sum = sum(weights)
    weights ./= weight_sum
    return (means = means, vars = vars, weights = weights)
end

"""
    calibrate_regime_gaussians(smld; n_regimes=2, density_estimator=:knn,
                                density_k=20, per_dataset=true) -> NamedTuple

Fit a calibrated soft Gaussian emission model in log-density space. The
returned named tuple has fields `(means, vars, weights, measured)` and can be passed
directly to `MRFDensityClusterConfig(regime_gaussians = ...)`. `measured` says how the
density was measured; give the config the same settings, `cluster` warns otherwise. The
config's own default is `density_estimator = :voronoi`, the calibration's `:knn`.

Unlike `regime_thresholds`, this preserves soft unary costs:
`U[i, k] = -log(w_k * N(log_rho[i] | μ_k, σ_k²))`. That makes the MRF behave
more like a spatial hidden-state model: an emitter slightly below the
foreground/background decision boundary can still become foreground when its
neighbors provide enough Potts support.

Densities are computed in each dataset by itself, and one model is fitted to all of them.
Give `per_dataset` the value the config will have: with `per_dataset = false` the datasets
are taken as one, and where they overlap in space their densities add up.

See also: [`calibrate_regime_thresholds`](@ref), [`MRFDensityClusterConfig`](@ref).
"""
function calibrate_regime_gaussians(smld::SMLMData.BasicSMLD;
                                      n_regimes::Int = 2,
                                      density_estimator::Symbol = :knn,
                                      density_k::Int = 20,
                                      per_dataset::Bool = true)
    n_regimes >= 2 ||
        throw(ArgumentError("calibrate_regime_gaussians: n_regimes must be ≥ 2 (got $n_regimes)"))
    density_estimator in (:voronoi, :knn) ||
        throw(ArgumentError("calibrate_regime_gaussians: density_estimator must be :voronoi or :knn (got $density_estimator)"))
    density_k >= 1 ||
        throw(ArgumentError("calibrate_regime_gaussians: density_k must be ≥ 1 (got $density_k)"))

    n = length(smld.emitters)
    n >= n_regimes ||
        throw(ArgumentError("calibrate_regime_gaussians: calibration SMLD has $n emitters, need ≥ $n_regimes"))

    log_rho = _log_density_values(smld, density_estimator, density_k, per_dataset)
    length(log_rho) >= n_regimes ||
        throw(ArgumentError("calibrate_regime_gaussians: only $(length(log_rho)) valid emitters after filtering NaN densities, need ≥ $n_regimes" *
                            (density_estimator === :knn ? "; each dataset needs more than density_k = $density_k " *
                             "localizations (per_dataset = false takes all datasets as one)" : "")))

    fit = _fit_regimes(log_rho, n_regimes)
    fit === nothing &&
        error("calibrate_regime_gaussians: GMM fit failed on calibration data " *
              "(variance collapse, all-equal densities, or component starvation). " *
              "Try a different calibration ROI or fewer regimes.")
    all(isfinite, fit.means) && all(isfinite, fit.vars) && all(isfinite, fit.weights) ||
        error("calibrate_regime_gaussians: GMM fit returned non-finite parameters " *
              "(means $(fit.means), vars $(fit.vars), weights $(fit.weights)). " *
              "Check the calibration data for extreme densities.")

    return (means = collect(fit.means),
            vars = collect(fit.vars),
            weights = collect(fit.weights),
            measured = _measured(smld, density_estimator, density_k, per_dataset))
end

"""
    calibrate_regime_thresholds(smld; n_regimes=2, density_estimator=:knn,
                                 density_k=20, per_dataset=true) -> AbstractVector{Float64}

Derive log-density regime-boundary thresholds from a calibration SMLD by
fitting a 1D Gaussian mixture on its per-emitter log densities. The returned
vector of length `n_regimes - 1` is sorted ascending and is in the
exact shape `MRFDensityClusterConfig.regime_thresholds` accepts — pass it
directly into the config to bypass GMM on subsequent query ROIs. It also carries the
settings the densities were measured with. Give the config the same ones, `cluster` warns
otherwise: the config's own default is `density_estimator = :voronoi`, the calibration's
`:knn`.

# Use case
For datasets with stable density structure across ROIs (same imaging
conditions, same labeling protocol), calibrating once on a trusted ROI and
reusing the thresholds across query ROIs is faster (skips per-ROI EM) and
more reproducible than letting the GMM auto-fit on each ROI independently.
The recommendation is especially strong at the low-contrast end of the
density-ratio band (Round 013 / KB V13): when the high/low log-density
modes are close together, GMM EM on a single ROI can pick a degenerate
split that the Potts smoothness prior then amplifies into a uniform-label
collapse — calibration-derived thresholds avoid that failure mode by
fixing the regime boundary at the value learned from a higher-quality fit.

# Arguments
- `smld::SMLMData.BasicSMLD`: the calibration ROI. The returned thresholds are a
  single vector for all datasets, which `MRFDensityClusterConfig.regime_thresholds`
  applies to every group.
- `n_regimes::Int = 2`: number of density regimes (≥ 2). Returns
  `n_regimes - 1` thresholds.
- `density_estimator::Symbol = :knn`: density estimator for log-ρ. `:knn`
  uses `density_k` nearest neighbors (recommended for thin-fiber-bearing
  datasets per V12); `:voronoi` uses 1/cell-area.
- `density_k::Int = 20`: k for the kNN estimator. Ignored for `:voronoi`.
- `per_dataset::Bool = true`: compute the densities in each dataset by itself, as
  `cluster` does with its own default; datasets of fewer than 3 localizations are left
  out. Give it the value the config will have. With `false` the datasets are taken as
  one, and where they overlap in space their densities add up.

# Boundary computation
This section is the one statement of the rules; the code comments and the
methods page refer to it. The GMM components are sorted ascending by mean, and
each regime is one interval of log-density, in that order.

1. A component whose weighted density is below another component's everywhere
   is removed.
2. The remaining components are walked in mean order along the upper envelope
   of the weighted densities. Each threshold is the analytic Bayes decision
   boundary between consecutive kept components (unequal variances and weights
   included): the log-density at which the upper component's weighted density
   overtakes the lower one's. It can lie outside the two means (a light
   component may win only beyond its own mean). A component whose boundary with
   its lower neighbor is not below its boundary with its upper neighbor is
   dropped, and the boundary between its two neighbors is used.
3. A kept component that never has the highest weighted density on a stretch
   of its own interval, compared with every component not removed, is removed,
   and the walk is rerun. One component is removed per pass, the one with the
   lowest mean first. A component is tested only inside the interval the walk
   gives it. Ties count as highest; touching the top at a single point does not.

Precision: boundaries and comparisons are computed from differences of the
fitted means and variances and from the exact ratio of the variances and
weights, so nearly equal values keep their digits. Each threshold is the exact
boundary of a fit within a few rounding errors of the given one. Away from a
touch it is within a few rounding errors of the log densities (an absolute
error of about 1e-16 times their size) of the given fit's own boundary. Near a
touch the boundary moves fast with the fit, and the threshold is as far off as
a few rounding errors in the fit move it (for a component that leads by 4e-9 on
a stretch 1e-5 wide, one unit in the last place of one weight moves the boundary
by up to 1.3e-13). An exact touch (possible only between two components with
equal means, one narrower and lighter with the same weighted peak) is recognized
exactly. A component whose lead over another is no more than a few rounding
errors of the terms that make up the log densities (log weights, log variances,
squared standardized distances; about 1e-15 when they are of order 10), or that
wins only on a stretch narrower than the spacing of floating-point values at the
means, may be ranked either way.

So every non-empty regime contains a stretch where its component has the
highest weighted density among the components not removed. A removed or dropped
component gets an empty regime: two equal thresholds, or, for the first or last
regime, a threshold of `-Inf` or `Inf`. With unequal variances a component can
have the highest weighted density on two separate ranges. It keeps at most one
of them, possibly none, and the rest goes to neighboring regimes. With unequal
variances the thresholds are therefore an interval approximation to the Bayes
rule; with equal variances they are exactly the Bayes classifier.

# Returns
A vector of `Float64` of length `n_regimes - 1`, sorted ascending; an end regime
that never wins makes a threshold `-Inf` or `Inf`. Pass directly to
`MRFDensityClusterConfig(regime_thresholds = ...)`. The settings of the density stay with it
when a threshold is changed in place (`t[1] += 0.1`); `t .+ 0.1` and `collect(t)` make a plain
`Vector` without them, for which `cluster` cannot warn. If any regime is empty, a
warning names it: with `n_regimes = 2`, a threshold of `Inf` puts every emitter in
the lower regime and `-Inf` puts every emitter in the upper one.

# Errors
- `ArgumentError` if `n_regimes < 2`, `density_estimator` is unknown,
  `density_k < 1`, or the calibration SMLD has fewer valid emitters than
  `n_regimes` (after filtering NaN densities).
- `ArgumentError` from the Voronoi tessellation (`density_estimator = :voronoi`),
  when it is built, if a dataset of the calibration SMLD (all of it with
  `per_dataset = false`), converted to `Float64`, has duplicate `(x, y)`
  coordinates, lies on a straight line or closer to one than about 1e-8 to 1e-7
  of its span, or has coordinates out of range (see `VoronoiConfig`).
- `ErrorException` if the GMM fit fails (variance collapse, all-equal
  densities). Try a different calibration ROI or fewer regimes.

# Example
```julia
# Fit thresholds on a high-quality calibration ROI.
cal_smld = load_calibration_data()
thr = calibrate_regime_thresholds(cal_smld; n_regimes = 2,
                                   density_estimator = :knn,
                                   density_k = 20)

# Apply on query ROIs without re-fitting.
cfg = MRFDensityClusterConfig(n_regimes = 2,
                              density_estimator = :knn,
                              density_k = 20,
                              regime_thresholds = thr)
(smld_out, info) = cluster(query_smld, cfg)
```

See also: [`MRFDensityClusterConfig`](@ref), [`cluster`](@ref).
"""
function calibrate_regime_thresholds(smld::SMLMData.BasicSMLD;
                                       n_regimes::Int = 2,
                                       density_estimator::Symbol = :knn,
                                       density_k::Int = 20,
                                       per_dataset::Bool = true)
    fit = calibrate_regime_gaussians(smld;
                                     n_regimes = n_regimes,
                                     density_estimator = density_estimator,
                                     density_k = density_k,
                                     per_dataset = per_dataset)

    # Bayes boundaries between consecutive (mean-sorted) components.
    thresholds = _regime_thresholds(fit)
    _warn_empty_regimes(thresholds, n_regimes)
    return RegimeThresholds(thresholds, fit.measured)
end

# Regime k covers [lo_k, hi_k) with lo = [-Inf; t], hi = [t; Inf]; it is empty when
# lo_k ≥ hi_k (an end threshold of ∓Inf, or two equal thresholds). Returns the empty
# regimes and warns once if there are any.
function _warn_empty_regimes(thresholds::Vector{Float64}, n_regimes::Int)
    lo = [-Inf; thresholds]
    hi = [thresholds; Inf]
    empty_regimes = findall(k -> lo[k] >= hi[k], 1:n_regimes)
    isempty(empty_regimes) ||
        @warn "calibrate_regime_thresholds: regime(s) $(empty_regimes) of $(n_regimes) " *
              "get an empty log-density interval under the boundary rules (see the " *
              "docstring), so they receive no emitters; thresholds = $(thresholds). " *
              "Try a different calibration ROI or fewer regimes."
    return empty_regimes
end

# ----------------------------------------------------------------------------
# Build the unary cost matrix U[i, k] = -log(w_k * N(x[i] | μ_k, σ_k²)).
# Used in step 3 (MRF refinement) as the data term.
# ----------------------------------------------------------------------------
function _unary_from_gmm(x::Vector{Float64}, fit)
    n = length(x)
    k = length(fit.means)
    U = Matrix{Float64}(undef, n, k)
    @inbounds for j in 1:k
        μj = fit.means[j]
        σ2j = fit.vars[j]
        log_w = log(max(fit.weights[j], 1e-300))
        log_norm = 0.5 * log(2π * σ2j)
        inv_2σ2 = 1.0 / (2.0 * σ2j)
        for i in 1:n
            U[i, j] = log_norm + (x[i] - μj)^2 * inv_2σ2 - log_w
        end
    end
    return U
end

# ----------------------------------------------------------------------------
# Rewrite the costs U of a Gaussian fit so that the odds of a regime over the next lower
# one never fall as the density rises. With unequal variances the fitted odds turn at one
# density, beyond the mean of the narrower component, and past it the wider component wins
# on the wrong side: the localizations far sparser than the background would be the densest
# regime. Past the turn the odds keep their value there; up to it the costs are the fit's.
# Each regime is then one interval of density before the neighbors are asked. (With three
# or more, a middle one that never wins still counts here, so a boundary can differ from
# that of _regime_thresholds.)
# ----------------------------------------------------------------------------
function _hold_odds!(U::Matrix{Float64}, x::Vector{Float64}, fit)
    μ, σ² = fit.means, fit.vars
    w = max.(fit.weights, 1e-300)
    for k in 2:length(μ)
        Q = _centered_quadratic(μ[k-1], σ²[k-1], w[k-1], μ[k], σ²[k], w[k])
        turn = Q.c - Q.B / (2 * Q.A)
        lo, hi = Q.A > 0 ? (turn, Inf) : Q.A < 0 ? (-Inf, turn) : (-Inf, Inf)
        U[:, k] .= U[:, k-1] .- _log_odds2.(Ref(Q), clamp.(x, lo, hi)) ./ 2
    end
    return U
end

# ----------------------------------------------------------------------------
# Build the unary cost matrix from explicit thresholds. Each emitter goes
# fully into one bin (cost 0) and pays a large penalty for the others.
# This effectively pins step 2's labels; the MRF then only smooths bin
# boundaries via the pairwise term.
# ----------------------------------------------------------------------------
function _unary_from_thresholds(x::Vector{Float64}, thresholds::AbstractVector{Float64}, n_regimes::Int)
    n = length(x)
    U = fill(1.0e6, n, n_regimes)
    @inbounds for i in 1:n
        # Find regime index by binning.
        regime = 1
        for (k, t) in enumerate(thresholds)
            if x[i] >= t
                regime = k + 1
            end
        end
        U[i, regime] = 0.0
    end
    return U
end

# ----------------------------------------------------------------------------
# Area of the part of a disc of radius r around (x, y) that lies in the box, for a point in
# the box: the disc, less the segments beyond the four sides, plus what two segments share
# beyond a corner (they were taken off twice). A disc that covers the box has exactly its
# area, so that points which all see the whole field get equal densities.
# ----------------------------------------------------------------------------
function _disc_area_in_box(x::Float64, y::Float64, r::Float64, (x0, x1), (y0, y1))
    segment(d) = d >= r ? 0.0 : r^2 * acos(d / r) - d * sqrt(r^2 - d^2)
    function corner(a, b)                       # the part of the disc beyond a and beyond b
        a^2 + b^2 >= r^2 && return 0.0
        s = sqrt(r^2 - b^2)
        F(u) = (u * sqrt(max(r^2 - u^2, 0.0)) + r^2 * asin(min(u / r, 1.0))) / 2
        return F(s) - F(a) - b * (s - a)
    end
    left, right, below, above = x - x0, x1 - x, y - y0, y1 - y
    hypot(max(left, right), max(below, above)) <= r && return (x1 - x0) * (y1 - y0)
    return π * r^2 - segment(left) - segment(right) - segment(below) - segment(above) +
           corner(left, below) + corner(left, above) + corner(right, below) + corner(right, above)
end

# ----------------------------------------------------------------------------
# Per-emitter kNN density estimate: ρ_k = k / A, where A is the area of the circle through
# the kth nearest neighbor (excluding self) inside the bounding box of the data. The part
# outside is empty because the field ends there; counted in, it makes the density at a
# border up to 2 times too low (4 at a corner), which a mixture fit takes for a regime.
# Returns a Vector{Float64} of densities (μm⁻²) of length n in the same order
# as the input emitters. Returns NaN entries when n ≤ k or the kth NN
# distance is zero (duplicate point — handled defensively; voronoi guard
# normally rejects duplicates upstream).
# ----------------------------------------------------------------------------
function _knn_density(X::Matrix{Float64}, k::Int)
    n = size(X, 2)
    densities = Vector{Float64}(undef, n)
    if n <= k
        fill!(densities, NaN)
        return densities
    end
    xs, ys = extrema(view(X, 1, :)), extrema(view(X, 2, :))
    # Points along one axis span no field; they keep the area of the whole circle.
    width, height = xs[2] - xs[1], ys[2] - ys[1]
    is_field = min(width, height) > 1e-6 * max(width, height)
    tree = _kdtree(X)
    @inbounds for i in 1:n
        idxs, dists = _knn(tree, view(X, :, i), k + 1)
        # Distances are sorted ascending and include self (distance 0) as
        # the first entry; the kth NN distance is at index k+1.
        rk = dists[end]
        if rk > 0
            densities[i] = k / (is_field ? _disc_area_in_box(X[1, i], X[2, i], rk, xs, ys) : π * rk^2)
        else
            densities[i] = NaN
        end
    end
    return densities
end

# ----------------------------------------------------------------------------
# Build a Vector{Vector{Int}} adjacency list for n nodes given an iterable
# of (i, j) edges with i < j.
# ----------------------------------------------------------------------------
function _build_adj(n::Int, edges)
    adj = [Int[] for _ in 1:n]
    @inbounds for (i, j) in edges
        push!(adj[i], j)
        push!(adj[j], i)
    end
    return adj
end

# ----------------------------------------------------------------------------
# Symmetrized k-NN edge list from a 2×n coordinate matrix. Excludes self.
# ----------------------------------------------------------------------------
function _knn_edges(X::Matrix{Float64}, k::Int)
    n = size(X, 2)
    k_use = min(k, n - 1)
    if k_use < 1
        return Tuple{Int, Int}[]
    end
    tree = _kdtree(X)
    edges = Set{Tuple{Int, Int}}()
    @inbounds for i in 1:n
        idxs, _ = _knn(tree, view(X, :, i), k_use + 1)
        for jj in idxs
            jj == i && continue
            a = min(i, jj)
            b = max(i, jj)
            push!(edges, (a, b))
        end
    end
    return collect(edges)
end

# ----------------------------------------------------------------------------
# Iterated Conditional Modes for multi-class Potts MRF. Initialize labels
# from argmin of unary; iterate, updating each point's label to argmin of
# (U[i, k] + λ * #neighbors_with_label_not_k). Terminate when no changes
# in a full pass or after `max_iters`.
# ----------------------------------------------------------------------------
function _icm_potts!(labels::Vector{Int}, U::Matrix{Float64},
                     adj::Vector{Vector{Int}}, λ::Float64, max_iters::Int)
    n, k = size(U)
    @inbounds for i in 1:n
        # Initialize from argmin unary.
        best_j = 1
        best_v = U[i, 1]
        for j in 2:k
            if U[i, j] < best_v
                best_v = U[i, j]
                best_j = j
            end
        end
        labels[i] = best_j
    end
    for _ in 1:max_iters
        changed = 0
        @inbounds for i in 1:n
            cur = labels[i]
            best_j = cur
            # Cost of staying = U[i, cur] + λ * count of neighbors with label != cur.
            best_v = Inf
            for j in 1:k
                neigh_diff = 0
                for q in adj[i]
                    if labels[q] != j
                        neigh_diff += 1
                    end
                end
                v = U[i, j] + λ * neigh_diff
                if v < best_v
                    best_v = v
                    best_j = j
                end
            end
            if best_j != cur
                labels[i] = best_j
                changed += 1
            end
        end
        changed == 0 && break
    end
    return labels
end

# ----------------------------------------------------------------------------
# Connected components via BFS on `adj`, restricted to nodes where
# `is_foreground[i]` is true (and edges to other foreground nodes).
# Returns (raw_labels, n_components) where raw_labels[i] = 0 if background
# or 1..n_components for foreground.
# ----------------------------------------------------------------------------
function _connected_components_bfs(adj::Vector{Vector{Int}}, is_foreground::AbstractVector{Bool})
    n = length(adj)
    raw_labels = zeros(Int, n)
    n_comp = 0
    queue = Int[]
    @inbounds for seed in 1:n
        (is_foreground[seed] && raw_labels[seed] == 0) || continue
        n_comp += 1
        raw_labels[seed] = n_comp
        empty!(queue)
        push!(queue, seed)
        while !isempty(queue)
            v = pop!(queue)
            for w in adj[v]
                if is_foreground[w] && raw_labels[w] == 0
                    raw_labels[w] = n_comp
                    push!(queue, w)
                end
            end
        end
    end
    return raw_labels, n_comp
end

# ----------------------------------------------------------------------------
# SMLD-facing dispatch.
# ----------------------------------------------------------------------------
function cluster(smld::SMLMData.BasicSMLD, cfg::MRFDensityClusterConfig)
    t0 = time_ns()
    smld = SMLMData.BasicSMLD(deepcopy(smld.emitters), smld.camera,
                              smld.n_frames, smld.n_datasets,
                              deepcopy(smld.metadata))
    n_in = length(smld.emitters)

    # Argument validation.
    cfg.n_regimes >= 2 ||
        throw(ArgumentError("MRFDensityClusterConfig.n_regimes must be ≥ 2 (got $(cfg.n_regimes))"))
    cfg.graph_kind in (:delaunay, :knn) ||
        throw(ArgumentError("MRFDensityClusterConfig.graph_kind must be :delaunay or :knn (got $(cfg.graph_kind))"))
    cfg.density_estimator in (:voronoi, :knn) ||
        throw(ArgumentError("MRFDensityClusterConfig.density_estimator must be :voronoi or :knn (got $(cfg.density_estimator))"))
    cfg.density_k >= 1 ||
        throw(ArgumentError("MRFDensityClusterConfig.density_k must be ≥ 1 (got $(cfg.density_k))"))
    cfg.inference === :icm ||
        throw(ArgumentError("MRFDensityClusterConfig.inference: only :icm currently supported (got $(cfg.inference))"))
    cfg.graph_k >= 1 ||
        throw(ArgumentError("MRFDensityClusterConfig.graph_k must be ≥ 1 (got $(cfg.graph_k))"))
    cfg.icm_iters >= 1 ||
        throw(ArgumentError("MRFDensityClusterConfig.icm_iters must be ≥ 1 (got $(cfg.icm_iters))"))
    cfg.min_points >= 1 ||
        throw(ArgumentError("MRFDensityClusterConfig.min_points must be ≥ 1 (got $(cfg.min_points))"))
    cfg.use_3d &&
        throw(ArgumentError(
            "MRFDensityClusterConfig does not support use_3d=true. " *
            "Voronoi tessellation is 2D only (V7); use DBSCANConfig or " *
            "HierarchicalConfig with use_3d=true for 3D data."))
    if cfg.smoothness_lambda !== nothing && !(cfg.smoothness_lambda > 0)
        throw(ArgumentError("MRFDensityClusterConfig.smoothness_lambda must be > 0 when set (got $(cfg.smoothness_lambda))"))
    end
    if cfg.regime_thresholds !== nothing && cfg.regime_gaussians !== nothing
        throw(ArgumentError(
            "MRFDensityClusterConfig: regime_thresholds and regime_gaussians " *
            "are mutually exclusive; set at most one calibration override."))
    end
    if cfg.regime_thresholds !== nothing
        ts = cfg.regime_thresholds
        length(ts) == cfg.n_regimes - 1 ||
            throw(ArgumentError("MRFDensityClusterConfig.regime_thresholds length must be n_regimes - 1 = $(cfg.n_regimes - 1) (got $(length(ts)))"))
        any(isnan, ts) &&
            throw(ArgumentError("MRFDensityClusterConfig.regime_thresholds must not be NaN (got $ts)"))
        issorted(ts) ||
            throw(ArgumentError("MRFDensityClusterConfig.regime_thresholds must be sorted ascending (got $ts)"))
        _warn_other_density(ts, cfg, smld)
    end
    validated_regime_gaussians = cfg.regime_gaussians === nothing ? nothing :
        _validate_regime_gaussians(cfg.regime_gaussians, cfg.n_regimes, "MRFDensityClusterConfig")
    cfg.regime_gaussians === nothing || _warn_other_density(cfg.regime_gaussians, cfg, smld)

    # Per-emitter regime, in original emitter order. 0 = ungroupable.
    regime_per_emitter = zeros(Int, n_in)
    lambda_used_per_group = Float64[]
    means_per_group = Vector{Vector{Float64}}()

    groups = _group_by_dataset(smld, cfg.per_dataset)

    cluster_sizes = Int[]
    n_clustered = 0

    for idxs in groups
        n = length(idxs)
        if n < 3
            # Too small for tessellation — all noise (regime 0 is the default
            # already from `zeros(Int, n_in)` above).
            @inbounds for i in idxs
                smld.emitters[i].id = 0
            end
            push!(lambda_used_per_group, NaN)
            push!(means_per_group, fill(NaN, cfg.n_regimes))
            continue
        end

        sub = view(smld.emitters, idxs)
        # Step 1: per-emitter density. The Voronoi tessellation is computed
        # whenever the Delaunay graph is needed for steps 3-4 (i.e. always
        # when graph_kind=:delaunay), regardless of which density estimator
        # is selected. Raises ArgumentError on duplicate (x,y).
        local areas::Vector{Float64}
        local cell_edges::Vector{Tuple{Int,Int}}
        if cfg.graph_kind === :delaunay || cfg.density_estimator === :voronoi
            areas, cell_edges = _voronoi_areas(sub)
        else
            areas = fill(NaN, n)  # unused
            cell_edges = Tuple{Int,Int}[]  # unused
        end

        # Per-emitter density (μm⁻²) — Voronoi or kNN.
        log_rho = Vector{Float64}(undef, n)
        valid_mask = falses(n)
        if cfg.density_estimator === :voronoi
            @inbounds for j in 1:n
                a = areas[j]
                if isfinite(a) && a > 0
                    log_rho[j] = _log_inv_area(a)
                    valid_mask[j] = true
                else
                    log_rho[j] = NaN
                end
            end
        else  # :knn
            X_local = _coords_matrix(sub, false)
            densities = _knn_density(X_local, cfg.density_k)
            @inbounds for j in 1:n
                d = densities[j]
                if isfinite(d) && d > 0
                    log_rho[j] = log(d)
                    valid_mask[j] = true
                else
                    log_rho[j] = NaN
                end
            end
        end
        n_valid = count(valid_mask)
        if n_valid < cfg.n_regimes
            # Not enough valid points to fit the regime structure — treat all as noise.
            @inbounds for i in idxs
                smld.emitters[i].id = 0
            end
            push!(lambda_used_per_group, NaN)
            push!(means_per_group, fill(NaN, cfg.n_regimes))
            continue
        end

        # Step 2: regime assignment. Build U over the valid emitters.
        valid_idxs = findall(valid_mask)  # local indices 1..n
        log_rho_valid = log_rho[valid_idxs]
        local fit_means_for_metadata::Vector{Float64}
        local U::Matrix{Float64}
        soft_fit = validated_regime_gaussians
        if cfg.regime_thresholds !== nothing
            U = _unary_from_thresholds(log_rho_valid, cfg.regime_thresholds, cfg.n_regimes)
            fit_means_for_metadata = fill(NaN, cfg.n_regimes)
        elseif validated_regime_gaussians !== nothing
            U = _unary_from_gmm(log_rho_valid, validated_regime_gaussians)
            fit_means_for_metadata = collect(validated_regime_gaussians.means)
        else
            fit = _fit_regimes(log_rho_valid, cfg.n_regimes)
            if fit === nothing
                # GMM failed → fall back: all valid points to regime 1 (lowest).
                @inbounds for j in valid_idxs
                    regime_per_emitter[idxs[j]] = 1
                end
                @inbounds for i in idxs
                    smld.emitters[i].id = 0
                end
                push!(lambda_used_per_group, NaN)
                push!(means_per_group, fill(NaN, cfg.n_regimes))
                continue
            end
            soft_fit = fit
            U = _unary_from_gmm(log_rho_valid, fit)
            fit_means_for_metadata = collect(fit.means)
        end

        # Step 3: build neighbor graph (over the FULL n points; the MRF/CC
        # only operates on valid_idxs in practice but the adjacency list
        # carries everyone for index simplicity).
        edges = if cfg.graph_kind === :delaunay
            cell_edges
        else
            X_local = _coords_matrix(sub, false)
            _knn_edges(X_local, cfg.graph_k)
        end
        adj = _build_adj(n, edges)

        # Filter the adjacency to only valid nodes for the MRF — but ICM is
        # cleaner if we run it on a re-indexed valid-only subgraph. Build
        # local mapping (full index → valid index, or 0).
        full_to_valid = zeros(Int, n)
        @inbounds for (vidx, j) in enumerate(valid_idxs)
            full_to_valid[j] = vidx
        end
        n_v = length(valid_idxs)
        adj_valid = [Int[] for _ in 1:n_v]
        @inbounds for j in 1:n
            full_to_valid[j] == 0 && continue
            for w in adj[j]
                full_to_valid[w] == 0 && continue
                push!(adj_valid[full_to_valid[j]], full_to_valid[w])
            end
        end

        # Auto-λ heuristic: MAD of per-emitter unary range over valid points, from the costs
        # of the fit: held odds are equal for all points past the turn, and λ would vanish.
        λ = if cfg.smoothness_lambda === nothing
            ranges = Vector{Float64}(undef, n_v)
            @inbounds for i in 1:n_v
                vmin = U[i, 1]; vmax = U[i, 1]
                for k in 2:cfg.n_regimes
                    v = U[i, k]
                    if v < vmin; vmin = v; end
                    if v > vmax; vmax = v; end
                end
                ranges[i] = vmax - vmin
            end
            med = Statistics.median(ranges)
            mad = Statistics.median(abs.(ranges .- med))
            max(1e-6, mad)
        else
            cfg.smoothness_lambda
        end
        push!(lambda_used_per_group, λ)
        push!(means_per_group, fit_means_for_metadata)

        # Step 3 (cont.): ICM.
        soft_fit === nothing || _hold_odds!(U, log_rho_valid, soft_fit)
        labels_valid = Vector{Int}(undef, n_v)
        _icm_potts!(labels_valid, U, adj_valid, λ, cfg.icm_iters)

        # Stamp regimes back to per-emitter (original emitter order).
        @inbounds for (vidx, j) in enumerate(valid_idxs)
            regime_per_emitter[idxs[j]] = labels_valid[vidx]
        end

        # Step 4: connected components on foreground (regime ≥ 2) over the
        # full-group neighbor graph (so foreground points connected via a
        # short path through other foreground points get merged correctly).
        is_foreground = falses(n)
        @inbounds for (vidx, j) in enumerate(valid_idxs)
            if labels_valid[vidx] >= 2
                is_foreground[j] = true
            end
        end
        raw_labels, n_raw = _connected_components_bfs(adj, is_foreground)

        # Apply min_points size filter and compact-relabel.
        raw_counts = zeros(Int, n_raw)
        @inbounds for l in raw_labels
            l > 0 && (raw_counts[l] += 1)
        end
        label_map, added = _compact_relabel!(cluster_sizes, raw_counts, cfg.min_points)
        n_clustered += added

        @inbounds for (j, i) in pairs(idxs)
            rl = raw_labels[j]
            smld.emitters[i].id = rl > 0 ? label_map[rl] : 0
        end
    end

    n_clusters = length(cluster_sizes)
    n_noise = n_in - n_clustered
    smld_out = _build_output(smld, cfg.remove_unclustered)
    smld_out.metadata["mrf_regime_per_emitter"] = regime_per_emitter
    smld_out.metadata["mrf_lambda_used"]        = lambda_used_per_group
    smld_out.metadata["mrf_regime_means"]       = means_per_group

    info = ClusterInfo(
        n_in,
        n_clustered,
        n_noise,
        n_clusters,
        cluster_sizes,
        :mrf_density,
        (time_ns() - t0) / 1e9,
    )
    return smld_out, info
end
