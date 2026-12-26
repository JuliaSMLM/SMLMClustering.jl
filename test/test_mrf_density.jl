using SMLMClustering
using SMLMData
using Test
using Random
using Statistics
include(joinpath(@__DIR__, "long", "utils", "helpers.jl"))

# Log densities of pairs of localizations at the distances `r`, from each one's partner.
_pair_log_densities(r) = repeat(log.(1 ./ (π .* r .^ 2)), inner = 2)

@testset "MRFDensityCluster backend" begin

    @testset "config construction" begin
        cfg = MRFDensityClusterConfig()
        @test cfg isa AbstractClusterConfig
        @test cfg.n_regimes == 2
        @test cfg.regime_thresholds === nothing
        @test cfg.regime_gaussians === nothing
        @test cfg.density_estimator === :voronoi
        @test cfg.density_k == 20
        @test cfg.smoothness_lambda === nothing
        @test cfg.graph_kind === :delaunay
        @test cfg.graph_k == 8
        @test cfg.inference === :icm
        @test cfg.icm_iters == 50
        @test cfg.min_points == 5
        @test cfg.use_3d === false
        @test cfg.per_dataset === true
        @test cfg.remove_unclustered === false

        cfg2 = MRFDensityClusterConfig(n_regimes = 3, graph_kind = :knn,
                                       graph_k = 12, min_points = 10,
                                       smoothness_lambda = 0.5,
                                       per_dataset = false,
                                       remove_unclustered = true)
        @test cfg2.n_regimes == 3
        @test cfg2.graph_kind === :knn
        @test cfg2.graph_k == 12
        @test cfg2.min_points == 10
        @test cfg2.smoothness_lambda == 0.5
        @test cfg2.per_dataset === false
        @test cfg2.remove_unclustered === true

        cfg3 = MRFDensityClusterConfig(n_regimes = 3,
                                       regime_thresholds = [3.0, 5.0])
        @test cfg3.regime_thresholds == [3.0, 5.0]

        cfg4 = MRFDensityClusterConfig(density_estimator = :knn, density_k = 30)
        @test cfg4.density_estimator === :knn
        @test cfg4.density_k == 30

        gaussians = (means = [2.0, 5.0], vars = [0.5, 0.5], weights = [0.7, 0.3])
        cfg5 = MRFDensityClusterConfig(regime_gaussians = gaussians)
        @test cfg5.regime_gaussians == gaussians
    end

    @testset "argument validation" begin
        # 3-point dummy SMLD so we get past the n<3 short-circuit and reach validation.
        smld_dummy = _make_2d_smld([(0.0, 0.0, 1), (1.0, 0.0, 1), (0.0, 1.0, 1)])

        @test_throws ArgumentError cluster(smld_dummy, MRFDensityClusterConfig(n_regimes = 1))
        @test_throws ArgumentError cluster(smld_dummy, MRFDensityClusterConfig(graph_kind = :bogus))
        @test_throws ArgumentError cluster(smld_dummy, MRFDensityClusterConfig(inference = :graph_cuts))
        @test_throws ArgumentError cluster(smld_dummy, MRFDensityClusterConfig(graph_k = 0))
        @test_throws ArgumentError cluster(smld_dummy, MRFDensityClusterConfig(density_estimator = :bogus))
        @test_throws ArgumentError cluster(smld_dummy, MRFDensityClusterConfig(density_k = 0))
        @test_throws ArgumentError cluster(smld_dummy, MRFDensityClusterConfig(icm_iters = 0))
        @test_throws ArgumentError cluster(smld_dummy, MRFDensityClusterConfig(min_points = 0))
        @test_throws ArgumentError cluster(smld_dummy, MRFDensityClusterConfig(smoothness_lambda = -1.0))
        # Threshold length mismatch (n_regimes=2 expects length 1, given 2).
        @test_throws ArgumentError cluster(smld_dummy,
            MRFDensityClusterConfig(n_regimes = 2, regime_thresholds = [1.0, 2.0]))
        # Unsorted thresholds.
        @test_throws ArgumentError cluster(smld_dummy,
            MRFDensityClusterConfig(n_regimes = 3, regime_thresholds = [5.0, 3.0]))
        # A missing threshold: every localization would be background.
        @test_throws ArgumentError cluster(smld_dummy, MRFDensityClusterConfig(regime_thresholds = [NaN]))
        @test_throws ArgumentError cluster(smld_dummy, MRFDensityClusterConfig(regime_gaussians = (means = [0.0, 1.0],)))
        # Calibration override modes are mutually exclusive.
        @test_throws ArgumentError cluster(smld_dummy,
            MRFDensityClusterConfig(regime_thresholds = [1.0],
                                    regime_gaussians = (means = [0.0, 1.0],
                                                        vars = [1.0, 1.0],
                                                        weights = [0.5, 0.5])))
        @test_throws ArgumentError cluster(smld_dummy,
            MRFDensityClusterConfig(regime_gaussians = (means = [1.0, 0.0],
                                                        vars = [1.0, 1.0],
                                                        weights = [0.5, 0.5])))
        @test_throws ArgumentError cluster(smld_dummy,
            MRFDensityClusterConfig(regime_gaussians = (means = [0.0, 1.0],
                                                        vars = [1.0, -1.0],
                                                        weights = [0.5, 0.5])))
        @test_throws ArgumentError cluster(smld_dummy,
            MRFDensityClusterConfig(regime_gaussians = (means = [0.0, 1.0],
                                                        vars = [1.0, 1.0],
                                                        weights = [0.5, 0.0])))
    end

    @testset "use_3d=true raises ArgumentError" begin
        smld = _make_2d_smld([(0.0, 0.0, 1), (1.0, 0.0, 1), (0.0, 1.0, 1)])
        @test_throws ArgumentError cluster(smld, MRFDensityClusterConfig(use_3d = true))
    end

    @testset "duplicate (x,y) coordinates raise ArgumentError" begin
        # Need ≥3 points per group to bypass the small-group short-circuit.
        pts = [(0.0, 0.0, 1), (1.0, 0.0, 1), (0.0, 1.0, 1), (1.0, 1.0, 1),
               (0.0, 0.0, 1)]  # duplicate of first point
        smld = _make_2d_smld(pts; n_datasets = 1)
        @test_throws ArgumentError cluster(smld, MRFDensityClusterConfig(per_dataset = false))
    end

    @testset "empty SMLD: zero clusters, empty regime vector" begin
        smld = _make_2d_smld(Tuple{Float64,Float64,Int}[]; n_datasets = 1)
        smld_out, info = cluster(smld, MRFDensityClusterConfig())
        @test info.n_locs_in == 0
        @test info.n_clustered == 0
        @test info.n_clusters == 0
        @test info.algorithm === :mrf_density
        @test smld_out.metadata["mrf_regime_per_emitter"] == Int[]
    end

    @testset "non-mutation: input emitter ids untouched" begin
        rng = Xoshiro(7)
        pts = Tuple{Float64,Float64,Int}[]
        for _ in 1:30
            push!(pts, (2.0 * rand(rng), 2.0 * rand(rng), 1))
        end
        # Add a tighter blob.
        append!(pts, _blob(rng, 1.0, 1.0, 0.05, 30))
        smld = _make_2d_smld(pts; n_datasets = 1)
        @test all(e -> e.id == 0, smld.emitters)
        cluster(smld, MRFDensityClusterConfig(per_dataset = false))
        @test all(e -> e.id == 0, smld.emitters)  # input unchanged
    end

    @testset "exports" begin
        @test :MRFDensityClusterConfig in names(SMLMClustering)
        @test :calibrate_regime_gaussians in names(SMLMClustering)
        @test :calibrate_regime_thresholds in names(SMLMClustering)
    end

    @testset "soft Gaussian unaries allow neighbor rescue" begin
        x = [0.49, 1.0, 1.0]
        thresholds = [0.5]
        gaussians = (means = [0.0, 1.0],
                     vars = [1.0, 1.0],
                     weights = [0.5, 0.5])
        adj = [[2, 3], [1, 3], [1, 2]]

        labels_hard = zeros(Int, 3)
        U_hard = SMLMClustering._unary_from_thresholds(x, thresholds, 2)
        SMLMClustering._icm_potts!(labels_hard, U_hard, adj, 1.0, 10)
        @test labels_hard == [1, 2, 2]

        labels_soft = zeros(Int, 3)
        U_soft = SMLMClustering._unary_from_gmm(x, gaussians)
        SMLMClustering._icm_potts!(labels_soft, U_soft, adj, 1.0, 10)
        @test labels_soft == [2, 2, 2]
    end

    @testset "the odds of a denser regime never fall as the density rises" begin
        unary(x, fit) = SMLMClustering._hold_odds!(SMLMClustering._unary_from_gmm(x, fit), x, fit)
        best(x, fit) = [argmin(u) for u in eachrow(unary(x, fit))]
        lwn(x, m, v, w) = log(w) - 0.5 * log(2π * v) - (x - m)^2 / (2v)
        costs(x, f) = [-lwn(x, f.means[k], f.vars[k], f.weights[k]) for x in x, k in eachindex(f.means)]
        # The upper component is 100 times wider in variance, so far below the lower mean its
        # weighted density is the higher one; the mirrored fit has that above the upper mean.
        up = (means = [2.0, 4.0], vars = [0.01, 1.0], weights = [0.5, 0.5])
        @test best([-50.0, 0.0, 1.9, 2.0, 4.0, 9.0], up) == [1, 1, 1, 1, 2, 2]
        down = (means = [2.0, 4.0], vars = [1.0, 0.01], weights = [0.5, 0.5])
        @test best([-50.0, 2.0, 4.0, 4.1, 6.0, 50.0], down) == [1, 1, 2, 2, 2, 2]
        # The middle one of three is wide: it wins neither below the lowest nor above the highest.
        three = (means = [0.0, 2.0, 4.0], vars = [0.01, 4.0, 0.01], weights = [0.3, 0.4, 0.3])
        @test best([-50.0, 0.0, 2.0, 4.0, 50.0], three) == [1, 1, 2, 3, 3]
        # Up to the turn, 2 - 0.02/0.99 and 4 + 0.02/0.99 here, the costs are those of the fit.
        for (f, x) in ((up, [1.98, 2.5, 3.1, 30.0]), (down, [-30.0, 2.5, 3.1, 4.02]))
            @test unary(x, f) ≈ costs(x, f)
        end
        # A light, narrow upper component wins only beyond its own mean, on [3.32, 4.68]. It
        # keeps that range: a limit at the mean would take the whole regime away.
        light = (means = [0.0, 3.0], vars = [1.0, 0.25], weights = [400 / 401, 1 / 401])
        @test best([3.0, 3.3, 3.35, 4.0, 4.6, 9.0], light) == [1, 1, 2, 2, 2, 2]
        # Random fits: every denser regime's odds rise with the density or stay, and the
        # regimes come in the order of their means.
        rng = Xoshiro(34)
        x = sort(12 .* rand(rng, 400) .- 4)
        monotone = Bool[]; ordered = Bool[]; changed = 0
        for K in 2:5, _ in 1:100
            w = rand(rng, K); f = (means = sort(4 .* rand(rng, K)), vars = exp.(2 .* randn(rng, K)), weights = w ./ sum(w))
            U = unary(x, f)
            push!(monotone, all(k -> all(>=(-1e-9), diff(U[:, k-1] .- U[:, k])), 2:K))
            push!(ordered, issorted(best(x, f)))
            changed += best(x, f) != [argmin(u) for u in eachrow(costs(x, f))]
        end
        @test all(monotone) && all(ordered)
        @test changed > 100                                      # the fit alone breaks the order
    end

    @testset "a single cluster in a cell is found" begin
        # Its regime holds 1 % of the localizations.
        rng = Xoshiro(35)
        disc(R) = (r = R * sqrt(rand(rng)); t = 2π * rand(rng); (5 + r * cos(t), 5 + r * sin(t), 1))
        pts = [disc(3.0) for _ in 1:4241]
        append!(pts, _blob(rng, 5.4, 4.8, 0.03, 40))
        out, info = cluster(_make_2d_smld(pts), MRFDensityClusterConfig())
        own = [e.id for e in out.emitters[4242:end]]
        id = argmax(k -> count(==(k), own), 1:info.n_clusters)
        @test count(==(id), own) > 30 && info.cluster_sizes[id] < 60
    end

    @testset "localizations around a cell are not the densest regime" begin
        # A disc of 150 per µm² with 40 clusters, and 3 per µm² around it.
        rng = Xoshiro(32)
        pts = Tuple{Float64,Float64,Int}[]; kind = Symbol[]
        disc(R) = (r = R * sqrt(rand(rng)); t = 2π * rand(rng); (5 + r * cos(t), 5 + r * sin(t)))
        for _ in 1:4241; push!(pts, (disc(3.0)..., 1)); push!(kind, :cell); end
        for _ in 1:40; append!(pts, _blob(rng, disc(2.8)..., 0.03, 40)); append!(kind, fill(:cluster, 40)); end
        while count(==(:outside), kind) < 215
            x, y = 10 * rand(rng), 10 * rand(rng)
            hypot(x - 5, y - 5) > 3.1 && (push!(pts, (x, y, 1)); push!(kind, :outside))
        end
        smld = _make_2d_smld(pts)
        soft = calibrate_regime_gaussians(smld; density_estimator = :voronoi)
        for cfg in (MRFDensityClusterConfig(), MRFDensityClusterConfig(regime_gaussians = soft))
            out, info = cluster(smld, cfg)
            dense = out.metadata["mrf_regime_per_emitter"] .== 2
            @test mean(dense[kind .== :outside]) < 0.05          # 1.0 up to 0.4.4
            @test mean(dense[kind .== :cluster]) > 0.9
            @test maximum(info.cluster_sizes) < 0.1 * 4241
            # The smoothing weight is that of the fit's own costs: 0.7 here. From the held odds
            # it would be a third of that, with twice as many small false clusters.
            x = SMLMClustering._log_density_values(smld, :voronoi, 20, true)
            U = SMLMClustering._unary_from_gmm(x, soft)
            ranges = abs.(U[:, 2] .- U[:, 1])
            @test only(out.metadata["mrf_lambda_used"]) ≈ median(abs.(ranges .- median(ranges)))
        end
    end

    @testset "Bayes boundary: weighted densities equal at the threshold" begin
        lwn(x, m, v, w) = log(w) - 0.5 * log(2π * v) - (x - m)^2 / (2v)
        bnd = SMLMClustering._gaussian_decision_boundary
        # Hand case: means 0 and 3, variances 1 and 0.25, equal weights. The root of
        # -3x² + 24x - 36 + log 4 = 0 in [0, 3] is 1.8877 (the old sign gave 2.119).
        t = bnd(0.0, 1.0, 0.5, 3.0, 0.25, 0.5)
        @test t ≈ (24 - sqrt(576 - 12 * (36 - log(4)))) / 6 atol = 1e-12
        @test lwn(t, 0.0, 1.0, 0.5) ≈ lwn(t, 3.0, 0.25, 0.5) atol = 1e-10
        # Swapped variances mirror it about 1.5.
        @test bnd(0.0, 0.25, 0.5, 3.0, 1.0, 0.5) ≈ 3.0 - t atol = 1e-12
        # Random two-component fits: wherever the weighted densities cross between
        # the means, the returned threshold is that crossing (posterior 0.5).
        rng = Xoshiro(11)
        errs = Float64[]; in_range = Bool[]
        for _ in 1:500
            m1 = 4 * rand(rng); m2 = m1 + 0.5 + 3 * rand(rng)
            v1 = 0.05 + 2 * rand(rng); v2 = 0.05 + 2 * rand(rng)
            w1 = 0.1 + 0.8 * rand(rng); w2 = 1 - w1
            f = x -> lwn(x, m1, v1, w1) - lwn(x, m2, v2, w2)
            f(m1) > 0 && f(m2) < 0 || continue             # one crossing lies in [m1, m2]
            x = bnd(m1, v1, w1, m2, v2, w2)
            push!(in_range, m1 <= x <= m2)
            push!(errs, abs(f(x)))
        end
        @test length(errs) > 300
        @test all(in_range)
        @test maximum(errs) < 1e-8
    end

    @testset "Bayes boundary outside the two means" begin
        lwn(x, m, v, w) = log(w) - 0.5 * log(2π * v) - (x - m)^2 / (2v)
        bnd = SMLMClustering._gaussian_decision_boundary
        # Means 0 and 3, variances 1 and 0.25, the narrow upper component 400 times
        # lighter: it wins only on [3.32, 4.68], beyond its own mean, so the boundary is
        # 3.32, where it overtakes. The released code returned the midpoint 1.5.
        w1, w2 = 400 / 401, 1 / 401
        C = -36 + log(4) - 2 * log(w1 / w2)
        t = bnd(0.0, 1.0, w1, 3.0, 0.25, w2)
        @test t ≈ (24 - sqrt(576 + 12 * C)) / 6 atol = 1e-12
        @test t > 3.0
        @test lwn(t, 0.0, 1.0, w1) ≈ lwn(t, 3.0, 0.25, w2) atol = 1e-10
        # Mirror: a narrow, light lower component; the boundary falls below the lower mean.
        @test bnd(0.0, 0.25, w2, 3.0, 1.0, w1) ≈ 3.0 - t atol = 1e-12
        # Random fits, those with the crossing outside the means included: wherever the
        # weighted densities cross, the threshold is the crossing where the upper component
        # overtakes the lower one.
        rng = Xoshiro(12)
        errs = Float64[]; rising = Bool[]; n_outside = 0
        for _ in 1:2000
            m1 = 4 * rand(rng); m2 = m1 + 0.5 + 3 * rand(rng)
            v1 = 0.05 + 2 * rand(rng); v2 = 0.05 + 2 * rand(rng)
            a = 0.02 + 0.96 * rand(rng); b = 1 - a
            f = x -> lwn(x, m1, v1, a) - lwn(x, m2, v2, b)       # > 0: the lower one wins
            xs = range(m1 - 30, m2 + 30; length = 20001)
            (any(x -> f(x) > 0, xs) && any(x -> f(x) < 0, xs)) || continue
            n_outside += (f(m1) > 0) == (f(m2) > 0)
            x = bnd(m1, v1, a, m2, v2, b)
            push!(errs, abs(f(x)))
            push!(rising, f(x - 1e-6) > f(x + 1e-6))
        end
        @test n_outside > 100
        @test maximum(errs) < 1e-8
        @test all(rising)
    end

    @testset "Bayes boundary: nearly equal inputs, near and exact tangency" begin
        bnd = SMLMClustering._gaussian_decision_boundary
        # The rising root in 256-bit arithmetic, for reference.
        function ref(m1, v1, w1, m2, v2, w2)
            setprecision(BigFloat, 256) do
                μ1, s1, a, μ2, s2, b = big.((m1, v1, w1, m2, v2, w2))
                A = 1 / s1 - 1 / s2
                B = -2 * (μ1 / s1 - μ2 / s2)
                C = μ1^2 / s1 - μ2^2 / s2 + log(s1 / s2) - 2 * log(a / b)
                Float64(A == 0 ? -C / B : (-B + sqrt(B^2 - 4A * C)) / (2A))
            end
        end
        # A fit with nearly equal means at a tiny variance (the four-point case in the
        # calibrate_regime_thresholds tests): subtracting the squared means returned 4.0,
        # far from the boundary at 3.46044020013.
        p = (3.4604402001386956, 1e-12, 0.49999999999999867, 3.460440200138697, 1e-12, 0.5000000000000013)
        @test abs(bnd(p...) - ref(p...)) < 1e-12
        # A very narrow, light upper component that wins only within 6e-9 of its mean:
        # B² and 4AC are both near 4e24 and agree to 1e-16, so subtracting them lost the
        # two crossings; the discriminant is formed without that subtraction.
        p = (-1.0, 1.0, 1 - 6.0654e-7, 0.0, 1e-12, 6.0654e-7)
        @test bnd(p...) ≈ ref(p...) rtol = 1e-9
        @test length(SMLMClustering._gaussian_crossings(p...)) == 2
        # Variances one ulp apart (their reciprocals round to the same number) and
        # weights one ulp apart (their ratio rounds before the log).
        p = (0.0, 7.0, 0.5, 0.0, nextfloat(7.0), 0.5)
        @test bnd(p...) ≈ ref(p...) rtol = 1e-12
        p = (0.0, 1.0, 0.5, eps(1.0), 1.0, prevfloat(0.5))
        @test abs(bnd(p...) - ref(p...)) <= 4eps(0.5)
        # Equal variances and weights: the boundary is exactly the midpoint, however
        # close the means are and however far apart.
        rng = Xoshiro(17)
        midpoint = Bool[]
        for _ in 1:2000
            m1 = 1 + 9 * rand(rng)
            m2 = m1 + (rand(rng) < 0.5 ? rand(rng, 1:1000) * eps(m1) : 3 * rand(rng))
            v = 10.0^(-14 + 10 * rand(rng))
            push!(midpoint, bnd(m1, v, 0.5, m2, v, 0.5) == (m1 + m2) / 2)
        end
        @test all(midpoint)
        # Two log ratios near 32 that cancel: the broad component leads the narrow one by
        # at least 2.2e-15 everywhere, less than the rounding error of either log, so the
        # ratio is taken exactly; the narrow component gets no regime.
        f = (means = [0.0, eps(1.0)], vars = [1e-12, 100.0], weights = [9.999999000000078e-8, 0.99999990000001])
        @test SMLMClustering._regime_thresholds(f) == [-Inf]
        # A variance-and-weight ratio beyond floatmax (weight 1e-200) with a finite log:
        # the broad, light component still wins beyond ±35.07.
        p = (0.0, 4.0, 1e-200, 0.0, 1.0, 1.0)
        @test bnd(p...) ≈ -35.06984139416161 rtol = 1e-12
        @test sort(SMLMClustering._gaussian_crossings(p...)) ≈ [-35.06984139416161, 35.06984139416161] rtol = 1e-12
        p = (0.0, 1.0, 1e-150, 0.0, 1e-12, 1.0)
        @test bnd(p...) ≈ -2.6803107077629275e-5 rtol = 1e-12
        # A variance ratio of 1e312 (beyond floatmax) with weights that bring r near 4,
        # and a ratio near 1.5 whose two log ratios (about 37 each) nearly cancel.
        p = (0.0, 1e300, 1.0, 0.0, 1e-12, 2e-156)
        @test bnd(p...) ≈ ref(p...) rtol = 1e-12
        p = (0.0, 1e4, 0.9999999876373333, 0.0, 1e-12, 1.2362666666666665e-8)
        @test abs(bnd(p...) - ref(p...)) <= 4eps(abs(ref(p...)))
        # Equal variances of 1e308: the weight shift L σ²/(2δ) must not overflow.
        @test bnd(0.0, 1e308, 0.75, 2.0, 1e308, 0.25) ≈ 5.493061443340548e307 rtol = 1e-12
        @test bnd(0.0, 1e308, 0.5, 0.125, 1e308, 0.5) == 0.0625          # equal weights: the midpoint
        @test bnd(0.0, 1e308, 0.49, 0.125, 1e308, 0.51) ≈ -3.200426769095936e307 rtol = 1e-12
        # The extreme-ratio case above, mirrored: 1/σ1² − 1/σ2² must not overflow.
        p = (0.0, 1e-12, 2e-156, 0.0, 1e300, 1.0)
        @test bnd(p...) ≈ 1.177410022515475e-6 rtol = 1e-12
        # L near 0 must not depend on the global BigFloat precision.
        L = SMLMClustering._log_ratio_exact(1.0, 1.0 + 1e-9, 0.5, 0.5 + 1e-9)
        @test setprecision(() -> SMLMClustering._log_ratio_exact(1.0, 1.0 + 1e-9, 0.5, 0.5 + 1e-9), BigFloat, 2) == L
        # Equal means, the narrow component's weighted peak exactly equal to the broad
        # one's: it touches the top at the mean only, so the broad component wins
        # everywhere and the narrow one gets no regime (-Inf when the narrow one is the
        # lower component, Inf when it is the upper). The squared-mean form turned the
        # touch into a short crossing and gave it everything below the mean, and two
        # rounded log ratios still did for some pairs. Exact touches: odd a < b with
        # a + b = P a power of 2, variances a²·2^e and b²·2^e, weights a/P and b/P.
        # Nudging the narrow weight one ulp up makes it lead at the mean, so it wins a
        # short stretch and keeps a regime; one ulp down, it never wins.
        thr = SMLMClustering._regime_thresholds
        n_touch = 0
        touch_ok = Bool[]; up_ok = Bool[]; down_ok = Bool[]
        for P in (8, 32, 256, 1024), a in 1:2:(P - 1), e in (-40, -4, 0, 3), μ in (0.5, 3.4604402001386956, 7.25)
            b = P - a
            (a < b && gcd(a, b) == 1) || continue
            sn, sb, wn, wb = a^2 * 2.0^e, b^2 * 2.0^e, a / P, b / P
            n_touch += 1
            push!(touch_ok, bnd(μ, sn, wn, μ, sb, wb) == -Inf && thr((means = [μ, μ], vars = [sn, sb], weights = [wn, wb])) == [-Inf] &&
                            bnd(μ, sb, wb, μ, sn, wn) == Inf && thr((means = [μ, μ], vars = [sb, sn], weights = [wb, wn])) == [Inf])
            tu = thr((means = [μ, μ], vars = [sn, sb], weights = [nextfloat(wn), wb]))
            push!(up_ok, isfinite(only(tu)) && only(tu) > μ)
            push!(down_ok, thr((means = [μ, μ], vars = [sn, sb], weights = [prevfloat(wn), wb])) == [-Inf])
        end
        @test n_touch > 1000
        @test all(touch_ok)
        @test all(up_ok)
        @test all(down_ok)
        @test thr((means = [0.5, 0.5], vars = [3.0625, 39.0625], weights = [0.21875, 0.78125])) == [-Inf]
    end

    @testset "pairwise crossings against a 512-bit reference" begin
        cross = SMLMClustering._gaussian_crossings
        function refx(m1, v1, w1, m2, v2, w2)
            setprecision(BigFloat, 512) do
                μ1, s1, a, μ2, s2, b = big.((m1, v1, w1, m2, v2, w2))
                A = 1 / s1 - 1 / s2
                B = -2 * (μ1 / s1 - μ2 / s2)
                C = μ1^2 / s1 - μ2^2 / s2 + log(s1 / s2) - 2 * log(a / b)
                A == 0 && return B == 0 ? Float64[] : [Float64(-C / B)]
                D = B^2 - 4A * C
                D <= 0 && return Float64[]
                sort(Float64.([(-B - sqrt(D)) / (2A), (-B + sqrt(D)) / (2A)]))
            end
        end
        # Means far apart or a few ulps apart, variances from 1e-12 to 1, their ratio
        # near 1 or spread widely, any weights.
        rng = Xoshiro(18)
        ok = Bool[]; n_two = 0; n_close = 0
        for _ in 1:3000
            m1 = 10 * rand(rng)
            close = rand(rng) < 0.5
            n_close += close
            m2 = close ? m1 + rand(rng, 1:1000) * eps(m1) : m1 + 3 * rand(rng)
            v1 = 10.0^(-12 + 12 * rand(rng))
            v2 = v1 * (rand(rng) < 0.5 ? 1 + rand(rng) : exp(4 * randn(rng)))
            a, b = rand(rng), rand(rng)
            got = sort(cross(m1, v1, a, m2, v2, b))
            want = refx(m1, v1, a, m2, v2, b)
            n_two += length(want) == 2
            tol = 1e-9 * (abs(m1) + sqrt(max(v1, v2)))
            push!(ok, length(got) == length(want) && all(abs.(got .- want) .<= tol))
        end
        @test n_close > 1000 && n_two > 1000
        @test all(ok)
    end

    @testset "regime thresholds: a component that never wins gets an empty regime" begin
        lwn(x, m, v, w) = log(w) - 0.5 * log(2π * v) - (x - m)^2 / (2v)
        thr = SMLMClustering._regime_thresholds
        # Two components: the pairwise boundary.
        @test thr((means = [0.0, 3.0], vars = [1.0, 0.25], weights = [0.5, 0.5])) ==
              [SMLMClustering._gaussian_decision_boundary(0.0, 1.0, 0.5, 3.0, 0.25, 0.5)]
        # Three equal-variance components, the middle one 50 times lighter: the pairwise
        # boundaries 1|2 = 2.95 and 2|3 = 1.05 are out of order (the released code returned
        # them, and cluster rejects unsorted thresholds), so component 2 never wins and both
        # thresholds are the 1|3 boundary, 2.0.
        fit3 = (means = [0.0, 2.0, 4.0], vars = [1.0, 1.0, 1.0], weights = [0.495, 0.01, 0.495])
        @test thr(fit3) ≈ [2.0, 2.0] atol = 1e-12
        # Equal variances: the thresholds reproduce the Bayes classifier argmax_k w_k N_k
        # exactly (bins as in _unary_from_thresholds: x >= t_k is above regime k).
        rng = Xoshiro(13)
        agree = Bool[]; sorted = Bool[]; n_empty = 0
        for _ in 1:300
            K = rand(rng, 3:5)
            m = sort(6 * rand(rng, K)); v = fill(0.1 + rand(rng), K)
            w = 0.02 .+ rand(rng, K); w ./= sum(w)
            t = thr((means = m, vars = v, weights = w))
            push!(sorted, issorted(t))
            n_empty += any(k -> t[k] == t[k+1], 1:K-2)
            for x in range(m[1] - 3, m[end] + 3; length = 401)
                bayes = argmax([lwn(x, m[k], v[k], w[k]) for k in 1:K])
                push!(agree, 1 + count(<=(x), t) == bayes)
            end
        end
        @test n_empty > 20
        @test all(agree)
        # Unequal variances: always sorted, so cluster accepts them.
        for _ in 1:300
            K = rand(rng, 3:5)
            m = sort(6 * rand(rng, K)); v = 0.05 .+ 2 * rand(rng, K)
            w = 0.02 .+ rand(rng, K); w ./= sum(w)
            push!(sorted, issorted(thr((means = m, vars = v, weights = w))))
        end
        @test all(sorted)
    end

    @testset "regime thresholds: no crossing, one component wins everywhere" begin
        lwn(x, m, v, w) = log(w) - 0.5 * log(2π * v) - (x - m)^2 / (2v)
        bnd = SMLMClustering._gaussian_decision_boundary
        thr = SMLMClustering._regime_thresholds
        # The threshold is where the upper regime starts: -Inf when the upper component
        # wins everywhere, +Inf when it never does. Same mean and variance: the heavier wins
        # everywhere; identical components: no preference, any split (the shared mean).
        @test bnd(1.0, 1.0, 0.3, 1.0, 1.0, 0.7) == -Inf
        @test bnd(1.0, 1.0, 0.7, 1.0, 1.0, 0.3) == Inf
        @test bnd(1.0, 1.0, 0.5, 1.0, 1.0, 0.5) == 1.0
        # Unequal variances, no crossing: a narrow, light component under a broad one.
        f = x -> lwn(x, 0.0, 1.0, 0.999) - lwn(x, 1.0, 0.01, 0.001)
        @test all(x -> f(x) > 0, range(-50, 50; length = 10001))
        @test bnd(0.0, 1.0, 0.999, 1.0, 0.01, 0.001) == Inf
        @test bnd(-1.0, 0.01, 0.001, 0.0, 1.0, 0.999) == -Inf
        # Nearly equal variances (A ≈ 1e-13, not zero): the densities cross far out, and
        # the threshold is that crossing, not the midpoint. The inputs are ill-conditioned
        # (A loses digits in Float64), hence the loose tolerance against a BigFloat root.
        p = (0.0, 1.0, 0.9, 1e-14, 1 + 1e-13, 0.1)
        A = 1 / big(p[2]) - 1 / big(p[5])
        B = -2 * (big(p[1]) / p[2] - big(p[4]) / p[5])
        C = big(p[1])^2 / p[2] - big(p[4])^2 / p[5] + log(big(p[2]) / p[5]) - 2 * log(big(p[3]) / p[6])
        @test bnd(p...) ≈ Float64((-B + sqrt(B^2 - 4A * C)) / (2A)) rtol = 1e-2
        @test bnd(p...) > 1e6
        # A narrow, light middle component under two broad ones never wins: its regime is
        # empty and both thresholds are the 1|3 boundary, 1.0 (not the midpoints 0.5, 1.5).
        @test thr((means = [0.0, 1.0, 2.0], vars = [1.0, 0.01, 1.0],
                   weights = [0.4995, 0.001, 0.4995])) ≈ [1.0, 1.0] atol = 1e-12
        # Same mean and variance as its lower neighbor, lighter: component 3 never wins.
        t = thr((means = [0.0, 1.0, 1.0, 3.0], vars = ones(4), weights = [0.1, 0.6, 0.2, 0.1]))
        @test t[1] ≈ bnd(0.0, 1.0, 0.1, 1.0, 1.0, 0.6) atol = 1e-12
        @test t[2] == t[3]
        @test t[2] ≈ bnd(1.0, 1.0, 0.6, 3.0, 1.0, 0.1) atol = 1e-12
        # An end component that never wins: its regime is empty through an infinite threshold.
        @test thr((means = [0.0, 1.0], vars = [1.0, 0.01], weights = [0.999, 0.001])) == [Inf]
        t = thr((means = [-1.0, 0.0, 3.0], vars = [0.01, 1.0, 1.0], weights = [0.001, 0.5, 0.499]))
        @test t[1] == -Inf
        @test t[2] ≈ bnd(0.0, 1.0, 0.5, 3.0, 1.0, 0.499) atol = 1e-12
        # Dominated by a component that is not its neighbor: the broad first component is
        # above the narrow, light third one everywhere (pair boundary +Inf), so component 3
        # gets no regime, though it overtakes component 2 at 2.47. Mirrored: component 1.
        @test bnd(0.0, 1.0, 0.5, 2.0, 0.25, 0.01) == Inf
        t = thr((means = [0.0, 1.0, 2.0], vars = [1.0, 0.25, 0.25], weights = [0.5, 0.49, 0.01]))
        @test t[1] ≈ bnd(0.0, 1.0, 0.5, 1.0, 0.25, 0.49) atol = 1e-12
        @test t[2] == Inf
        t = thr((means = [0.0, 1.0, 2.0], vars = [0.25, 0.25, 1.0], weights = [0.01, 0.49, 0.5]))
        @test t[1] == -Inf
        @test t[2] ≈ bnd(1.0, 0.25, 0.49, 2.0, 1.0, 0.5) atol = 1e-12
        # Unequal variances: every component that some other component is above everywhere
        # gets an empty regime, and the thresholds stay sorted. Oracle: lwn_j - lwn_k is the
        # quadratic a x² + b x + c below; j is above k everywhere iff a > 0 and b² < 4ac.
        # Computed in 256-bit arithmetic, so the squared means cancel without loss.
        function above_everywhere(j, k, m, v, w)
            setprecision(BigFloat, 256) do
                mj, mk, vj, vk, wj, wk = big.((m[j], m[k], v[j], v[k], w[j], w[k]))
                a = 1 / (2vk) - 1 / (2vj)
                b = mj / vj - mk / vk
                c = log(wj / wk) - log(vj / vk) / 2 - mj^2 / (2vj) + mk^2 / (2vk)
                a > 0 && b^2 < 4a * c
            end
        end
        # The oracle itself: means 1e-9 apart at variances 1e-12 and 4e-12; component 1
        # is ahead at its own mean, so component 2 is not above it everywhere.
        @test !above_everywhere(2, 1, [0.1, 0.1 + 1e-9], [1e-12, 4e-12], [1 / 3, 2 / 3])
        rng = Xoshiro(15)
        ok = Bool[]; n_dom = 0
        for _ in 1:500
            K = rand(rng, 2:5)
            m = sort(4 * rand(rng, K)); v = 0.05 .+ 2 * rand(rng, K)
            w = 0.005 .+ rand(rng, K); w ./= sum(w)
            t = thr((means = m, vars = v, weights = w))
            te = [-Inf; t; Inf]                    # regime k is [te[k], te[k+1])
            for k in 1:K
                dominated = any(j -> j != k && above_everywhere(j, k, m, v, w), 1:K)
                n_dom += dominated
                dominated && push!(ok, te[k] == te[k + 1])
            end
            push!(ok, issorted(t))
        end
        @test n_dom > 50
        @test all(ok)
        # Equal variances with tied means: the thresholds still reproduce the Bayes
        # classifier argmax_k w_k N_k (bins as in _unary_from_thresholds).
        rng = Xoshiro(14)
        agree = Bool[]; n_tied = 0
        for _ in 1:300
            K = rand(rng, 2:5)
            m = sort(Float64.(rand(rng, 0:3, K))); v = fill(0.1 + rand(rng), K)
            w = 0.02 .+ rand(rng, K); w ./= sum(w)
            n_tied += !allunique(m)
            t = thr((means = m, vars = v, weights = w))
            for x in range(m[1] - 3, m[end] + 3; length = 401)
                bayes = argmax([lwn(x, m[k], v[k], w[k]) for k in 1:K])
                push!(agree, 1 + count(<=(x), t) == bayes)
            end
        end
        @test n_tied > 100
        @test all(agree)
    end

    @testset "regime thresholds: every non-empty regime holds points its component wins" begin
        lwn(x, m, v, w) = log(w) - 0.5 * log(2π * v) - (x - m)^2 / (2v)
        thr = SMLMClustering._regime_thresholds
        # Exact brute force in 512-bit arithmetic: each non-empty regime [t_{k-1}, t_k)
        # holds a stretch where component k has the highest weighted density among the
        # components `against` (all of them unless told otherwise). Between consecutive
        # pairwise crossings, computed here in 512 bits, the order of the components is
        # fixed, so one point per piece decides; each pair's vertex is a cut too, so no
        # piece is probed only at a touch. Component k wins at a point when every
        # other one is below it by more than 1e-60 (far above 512-bit rounding, so a touch
        # equal up to rounding does not count) or identical to it.
        function wins_in_own_regime(m, v, w, t; against = eachindex(m))
            setprecision(BigFloat, 512) do
                te = big.([-Inf; t; Inf])
                same(j, k) = m[j] == m[k] && v[j] == v[k] && w[j] == w[k]
                lw(j, x) = lwn(x, big(m[j]), big(v[j]), big(w[j]))
                function roots(i, j)
                    μ1, s1, a, μ2, s2, b = big.((m[i], v[i], w[i], m[j], v[j], w[j]))
                    A = 1 / s1 - 1 / s2
                    B = -2 * (μ1 / s1 - μ2 / s2)
                    C = μ1^2 / s1 - μ2^2 / s2 + log(s1 / s2) - 2 * log(a / b)
                    A == 0 && return B == 0 ? BigFloat[] : [-C / B]
                    D = B^2 - 4A * C
                    vertex = -B / (2A)                # where a touch would be
                    D > 0 ? [(-B - sqrt(D)) / (2A), vertex, (-B + sqrt(D)) / (2A)] : [vertex]
                end
                cuts = sort!(reduce(vcat, [roots(i, j) for i in eachindex(m) for j in eachindex(m) if i < j];
                                    init = BigFloat[]))
                all(eachindex(m)) do k
                    a, b = te[k], te[k + 1]
                    a < b || return true                               # empty regime
                    e = [a; filter(c -> a < c < b, cuts); b]
                    any(1:(length(e) - 1)) do i
                        lo, hi = e[i], e[i + 1]
                        x = isfinite(lo) && isfinite(hi) ? (lo + hi) / 2 :
                            isfinite(lo) ? lo + 1 + abs(lo) : isfinite(hi) ? hi - 1 - abs(hi) : big(0)
                        lk = lw(k, x)
                        all(j -> lw(j, x) < lk - big(1e-60) || same(j, k), against)
                    end
                end
            end
        end
        # The oracle itself: a regime far from the means is still checked (component 1 is
        # below component 2 everywhere, so a cut at -100 must fail), a tie between
        # identical components counts as winning, a single-point touch does not, and a
        # narrow component ahead by 5e-13 at 0 (and on a short stretch around it) does.
        mT, vT, wT = [0.0, 1.0], [0.01, 1.0], [0.001, 0.999]
        @test !wins_in_own_regime(mT, vT, wT, [-100.0])
        @test thr((means = mT, vars = vT, weights = wT)) == [-Inf]
        fI = (means = [1.0, 1.0], vars = [1.0, 1.0], weights = [0.5, 0.5])
        @test wins_in_own_regime(fI.means, fI.vars, fI.weights, thr(fI))
        @test thr(fI) == [1.0]                   # ties count: both keep a regime
        @test !wins_in_own_regime([0.0, 0.0], [1.0, 4.0], [1.0, 2.0], [1.0])
        fS = (means = [0.0, 0.0], vars = [1.0, 4.0], weights = [1 + 5e-13, 2.0])
        tS = thr(fS)
        @test only(tS) > 0
        @test wins_in_own_regime(fS.means, fS.vars, fS.weights, tS)
        # A component of variance 1e-12 wins only within 5.4e-6 of its mean.
        fN = (means = [0.0, 1.0], vars = [1e-12, 1.0], weights = [0.5, 0.5])
        @test wins_in_own_regime(fN.means, fN.vars, fN.weights, thr(fN))
        # The fit of five regimes to the densities of eight pairs: component 2
        # leads by at most 4e-9 on a stretch 1.2e-5 wide; its regime is kept and the
        # second threshold is the fit's 512-bit boundary, -0.037681622778413096, to the
        # accuracy the fit's own last digits allow (one ulp of one weight moves it up to
        # 1.3e-13), and every regime stays non-empty.
        r = [0.5166801710922055, 0.3424192850358469, 0.7616833234036463, 0.5832507982506917,
             0.34568419999805183, 0.5665954355356448, 0.4390828660759951, 0.26959845068134936]
        fit5 = SMLMClustering._gmm_em_1d(_pair_log_densities(r), 5)
        t5c = thr(fit5)
        @test wins_in_own_regime(fit5.means, fit5.vars, fit5.weights, t5c)
        @test abs(t5c[2] - -0.037681622778413096) < 4e-13
        @test all(isfinite, t5c) && all(>(0), diff(t5c))
        # An exact touch whose only probe point without the vertex cut would be the touch.
        @test thr((means = [0.0, 0.0], vars = [1.0, 9.0], weights = [0.25, 0.75])) == [-Inf]
        @test wins_in_own_regime([0.0, 0.0], [1.0, 9.0], [0.25, 0.75], [-Inf])
        # Touching the top at a single point is not winning: the narrow component equals
        # the broad one only at 0 and is below it everywhere else, so it gets no regime.
        @test thr((means = [0.0, 0.0], vars = [1.0, 4.0], weights = [1.0, 2.0])) == [-Inf]
        # Removal order. On the first pass components 3 and 5 both fail on their intervals;
        # the lower-mean one, 3, is removed first, and with 3 gone component 5 wins its
        # interval and is kept. Removing 5 first would make the last threshold Inf. The
        # guarantee is stated against the components not removed (1, 2, 4, 5): the broad
        # removed component 3 is higher than component 5 on all of regime 5, the interval
        # approximation the docstring describes.
        w5 = [5.0, 6.0, 5.0, 9.0, 1.0]; w5 ./= sum(w5)
        f5 = (means = [-1.0, -1.0, 0.0, 2.0, 2.0], vars = [1.53, 0.43, 10.91, 0.34, 0.52], weights = w5)
        t5 = thr(f5)
        @test t5[2] == t5[3]
        @test t5[4] ≈ 4.175696515855639 rtol = 1e-12
        @test wins_in_own_regime(f5.means, f5.vars, f5.weights, t5; against = [1, 2, 4, 5])
        # 4 regimes, unequal variances: the neighbor-only walk gave component 3 the range
        # [-0.83, -0.21), where component 1 is highest everywhere; now its regime is empty.
        w4 = [0.342, 0.254, 0.099, 0.304]; w4 ./= sum(w4)
        f4 = (means = [-2.506, -2.313, 0.291, 1.650], vars = [2.447, 0.496, 4.875, 0.858], weights = w4)
        t4 = thr(f4)
        @test t4[2] == t4[3]
        @test wins_in_own_regime(f4.means, f4.vars, f4.weights, t4)
        # 3 regimes: the end component 1 kept (-Inf, -0.83) though it is highest nowhere,
        # while the broad component 2, highest on most of that range, had an empty regime.
        f3 = (means = [0.433, 0.515, 0.729], vars = [0.826, 1.802, 0.663], weights = [0.234, 0.267, 0.499])
        t3 = thr(f3)
        @test t3[1] == -Inf
        @test -0.71 < t3[2] < -0.69
        @test wins_in_own_regime(f3.means, f3.vars, f3.weights, t3)
        # Random unequal-variance mixtures at 3 to 5 regimes, compared with all the
        # components: stronger than the guarantee (see the removal-order case above), and
        # it holds for these mixtures.
        rng = Xoshiro(16)
        ok = Bool[]
        for K in 3:5, _ in 1:400
            m = sort(2 .* randn(rng, K)); v = exp.(randn(rng, K)); w = rand(rng, K); w ./= sum(w)
            t = thr((means = m, vars = v, weights = w))
            push!(ok, issorted(t) && wins_in_own_regime(m, v, w, t))
        end
        @test all(ok)
    end

    @testset "calibrate_regime_thresholds: argument validation" begin
        smld = _make_2d_smld([(0.0, 0.0, 1), (1.0, 0.0, 1), (0.0, 1.0, 1),
                              (1.0, 1.0, 1), (0.5, 0.5, 1)])
        @test_throws ArgumentError calibrate_regime_thresholds(smld; n_regimes = 1)
        @test_throws ArgumentError calibrate_regime_thresholds(smld; density_estimator = :bogus)
        @test_throws ArgumentError calibrate_regime_thresholds(smld; density_k = 0)
        # Too few emitters for n_regimes.
        smld_tiny = _make_2d_smld([(0.0, 0.0, 1)])
        @test_throws ArgumentError calibrate_regime_thresholds(smld_tiny; n_regimes = 2)
        @test_throws ArgumentError calibrate_regime_gaussians(smld; n_regimes = 1)
        @test_throws ArgumentError calibrate_regime_gaussians(smld; density_estimator = :bogus)
        @test_throws ArgumentError calibrate_regime_gaussians(smld; density_k = 0)
        @test_throws ArgumentError calibrate_regime_gaussians(smld_tiny; n_regimes = 2)
    end

    # Simulated scene for the exported calibration path: a uniform background in a
    # 5 x 5 µm field plus six tight blobs.
    function _calibration_scene(seed)
        rng = Xoshiro(seed)
        pts = [(5 * rand(rng), 5 * rand(rng), 1) for _ in 1:600]
        for _ in 1:6
            append!(pts, _blob(rng, 0.5 + 4 * rand(rng), 0.5 + 4 * rand(rng), 0.03, 60))
        end
        return _make_2d_smld(pts)
    end

    @testset "calibrate_regime_thresholds: the Bayes boundary of its own fit" begin
        lwn(x, m, v, w) = log(w) - 0.5 * log(2π * v) - (x - m)^2 / (2v)
        smld = _calibration_scene(21)
        for est in (:knn, :voronoi)
            fit = calibrate_regime_gaussians(smld; n_regimes = 2, density_estimator = est)
            thr = @test_logs calibrate_regime_thresholds(smld; n_regimes = 2, density_estimator = est)
            @test thr ≈ SMLMClustering._regime_thresholds(fit) rtol = 1e-10
            @test length(thr) == 1 && isfinite(thr[1])
            # The returned threshold is where the two weighted densities cross, with the
            # lower component winning just below it and the upper just above.
            t = thr[1]
            d(x) = lwn(x, fit.means[1], fit.vars[1], fit.weights[1]) -
                   lwn(x, fit.means[2], fit.vars[2], fit.weights[2])
            @test abs(d(t)) < 1e-8
            @test d(t - 1e-3) > 0 && d(t + 1e-3) < 0
            # Three regimes: the same function of the three-component fit, sorted.
            fit3 = calibrate_regime_gaussians(smld; n_regimes = 3, density_estimator = est)
            thr3 = calibrate_regime_thresholds(smld; n_regimes = 3, density_estimator = est)
            @test thr3 ≈ SMLMClustering._regime_thresholds(fit3) rtol = 1e-10
            @test length(thr3) == 2 && issorted(thr3)
        end
    end

    @testset "calibration on several datasets of one field" begin
        # Patches of 400 per µm² on a background of 100, two recordings of one field.
        rng = Xoshiro(33)
        pts = Tuple{Float64,Float64,Int}[]; patch = Bool[]
        for ds in 1:2
            for _ in 1:2500; push!(pts, (5 * rand(rng), 5 * rand(rng), ds)); push!(patch, false); end
            for a in (0.5, 2.0, 3.5), b in (0.5, 2.0, 3.5), _ in 1:300
                push!(pts, (a + rand(rng), b + rand(rng), ds)); push!(patch, true)
            end
        end
        smld = _make_2d_smld(pts)
        cal = (; n_regimes = 2, density_k = 20)
        for est in (:knn, :voronoi)
            cfg(; kw...) = MRFDensityClusterConfig(; density_estimator = est, kw...)
            found(c) = mean(cluster(smld, c)[1].metadata["mrf_regime_per_emitter"][patch] .== 2)
            thr = calibrate_regime_thresholds(smld; cal..., density_estimator = est)
            soft = calibrate_regime_gaussians(smld; cal..., density_estimator = est)
            # 0.99; 0.35 and 0.29 up to 0.4.4
            est === :knn && @test found(cfg(regime_thresholds = thr)) > 0.9
            est === :knn && @test found(cfg(regime_gaussians = soft)) > 0.9
            # One fit to the densities of both recordings, each measured by itself.
            each = [SMLMClustering._log_density_values(_make_2d_smld(pts[[p[3] == ds for p in pts]]; n_datasets = 2),
                                                       est, 20, true) for ds in 1:2]
            @test soft[(:means, :vars, :weights)] == SMLMClustering._gmm_em_1d(vcat(each...), 2)
            # The datasets taken as one give what the same points in one dataset give.
            one = _make_2d_smld([(x, y, 1) for (x, y, _) in pts])
            pooled = calibrate_regime_gaussians(smld; cal..., density_estimator = est, per_dataset = false)
            alone = calibrate_regime_gaussians(one; cal..., density_estimator = est)
            @test pooled[(:means, :vars, :weights)] == alone[(:means, :vars, :weights)]
            @test (pooled.measured.n_added, alone.measured.n_added) == (2, 1)
            @test pooled.means[1] > soft.means[1] + 0.5              # twice as dense
            @test calibrate_regime_thresholds(smld; cal..., density_estimator = est, per_dataset = false) ==
                  calibrate_regime_thresholds(one; cal..., density_estimator = est)
            # The error of datasets too small for density_k names the cause.
            est === :knn && @test_throws "density_k = 20" calibrate_regime_gaussians(
                _make_2d_smld([(rand(rng), rand(rng), ds) for ds in 1:4 for _ in 1:18]); cal...)
            # A dataset of fewer than 3 localizations has no density, as in cluster.
            @test calibrate_regime_gaussians(_make_2d_smld([pts; (1.0, 1.0, 3); (2.0, 2.0, 3)]);
                                             cal..., density_estimator = est) == soft
        end
    end

    @testset "calibrated levels know how the density was measured" begin
        rng = Xoshiro(34)
        field(ds) = [[(5 * rand(rng), 5 * rand(rng), ds) for _ in 1:1000];
                     [(1 + rand(rng), 1 + rand(rng), ds) for _ in 1:400]]
        one, two = _make_2d_smld(field(1)), _make_2d_smld([field(1); field(2)])
        for (calibrate, key) in ((calibrate_regime_thresholds, :regime_thresholds),
                                 (calibrate_regime_gaussians, :regime_gaussians))
            run(smld, levels; kw...) = cluster(smld, MRFDensityClusterConfig(; key => levels, kw...))
            knn, voronoi = calibrate(one), calibrate(one; density_estimator = :voronoi)
            # The defaults of the calibration and of the config do not belong together.
            @test_logs (:warn, r"calibrated with the 20 nearest neighbors.*measures the density with Voronoi cells") run(one, knn)
            @test_logs (:warn, r"calibrated with Voronoi cells") run(one, voronoi; density_estimator = :knn)
            @test_logs (:warn, r"the 30 nearest") run(one, knn; density_estimator = :knn, density_k = 30)
            @test_logs run(one, knn; density_estimator = :knn)
            @test_logs run(one, voronoi; density_k = 30)                 # Voronoi densities have no k
            # Datasets taken as one add up their densities.
            pooled = calibrate(two; density_estimator = :voronoi, per_dataset = false)
            @test_logs (:warn, r"2 datasets taken as one") run(two, voronoi; per_dataset = false)
            @test_logs (:warn, r"2 datasets taken as one") run(one, pooled)
            @test_logs (:warn, r"2 datasets taken as one") run(one, pooled; per_dataset = false)
            @test_logs run(two, pooled; per_dataset = false)
            # One dataset is the same taken as one, also beside an empty one.
            @test_logs run(one, voronoi; per_dataset = false)
            @test_logs run(@filter(two, dataset == 2), voronoi; per_dataset = false)
        end
        # The thresholds are a vector like any other; without their settings nothing is compared.
        thr = calibrate_regime_thresholds(one)
        @test thr isa AbstractVector{Float64} && length(thr) == 1 && isfinite(thr[1])
        @test_logs cluster(one, MRFDensityClusterConfig(regime_thresholds = collect(thr)))
        ids(levels) = [e.id for e in cluster(one, MRFDensityClusterConfig(density_estimator = :knn, regime_thresholds = levels))[1].emitters]
        @test ids(thr) == ids(collect(thr))
        level = thr[1]
        thr[1] += log(1.2)
        @test thr == [level + log(1.2)]
        @test_logs (:warn, r"calibrated") cluster(one, MRFDensityClusterConfig(regime_thresholds = thr))
        thr .-= log(1.2)
        @test thr ≈ [level]
    end

    @testset "a fit that collapses on equal densities is no fit" begin
        # A 4 x 2 grid has two densities, each exactly equal in four points.
        smld = _make_2d_smld([(1 + 0.125i, 1 + 0.125j, 1) for i in 0:3 for j in 0:1])
        @test_throws ErrorException calibrate_regime_gaussians(smld; density_estimator = :voronoi)
        out, info = cluster(smld, MRFDensityClusterConfig(min_points = 2))
        @test info.n_clusters == 0                                       # 2 up to 0.4.4
        @test all(isnan, only(out.metadata["mrf_regime_means"]))
        # One of three components on two exactly equal densities, as each other's k-th
        # neighbors have: the others are a good fit, and it is kept.
        rng = Xoshiro(36)
        fit = SMLMClustering._fit_regimes([0.1 .* randn(rng, 40); 3 .+ 0.1 .* randn(rng, 40); 9.0; 9.0], 3)
        @test fit !== nothing && fit.vars[3] == 1e-12
        @test fit.means ≈ [0, 3, 9] atol = 0.1
    end

    @testset "metadata by dataset number" begin
        rng = Xoshiro(35)
        pts = [(5 * rand(rng), 5 * rand(rng), ds) for ds in (1, 3) for _ in 1:200]
        smld = _make_2d_smld(pts; n_datasets = 4)
        meta = cluster(smld, MRFDensityClusterConfig())[1].metadata
        @test isnan.(meta["mrf_lambda_used"]) == [false, true, false, true]
        @test [any(isnan, m) for m in meta["mrf_regime_means"]] == [false, true, false, true]
    end

    @testset "calibrate_regime_thresholds: nearly equal densities" begin
        # Two pairs 0.1 µm and 0.10000001 µm apart: the pairs' log-densities differ by 2e-7, the fit puts its two means almost on top of each
        # other at a tiny variance, and its boundary must still split the pairs. Before,
        # the boundary came out at 4.0, above all four points.
        lr = _pair_log_densities([0.1, 0.10000001])
        thr = SMLMClustering._regime_thresholds(SMLMClustering._gmm_em_1d(lr, 2))
        @test length(thr) == 1
        @test count(<(thr[1]), lr) == 2
        # The fit to four pairs at spacings 0.125, 1, 1 + 4e-16 and 10 µm: its two components
        # agree to rounding, and the upper one leads by about 1e-15 in log density far
        # out. Comparing separately rounded log densities removed it and returned Inf;
        # the comparison now uses the pair's log-odds quadratic, and the boundary is the
        # fit's own, at -1.16628667698, with two emitters below it.
        lr = _pair_log_densities([0.125, 1.0, 1.0000000000000004, 10.0])
        thr = SMLMClustering._regime_thresholds(SMLMClustering._gmm_em_1d(lr, 2))
        @test thr[1] ≈ -1.16628667698 rtol = 1e-9
        @test count(<(thr[1]), lr) == 2
        # Four pairs at 0.1, 0.125, 0.3 and 0.375 µm: the fit has equal variances and
        # equal weights, so its boundary is exactly the midpoint of its means.
        fit = SMLMClustering._gmm_em_1d(_pair_log_densities([0.1, 0.125, 0.3, 0.375]), 2)
        thr = SMLMClustering._regime_thresholds(fit)
        @test fit.vars[1] == fit.vars[2] && fit.weights[1] == fit.weights[2]
        @test thr[1] == (fit.means[1] + fit.means[2]) / 2
        # Voronoi cells as small as 1e-309 µm²: 1/area overflowed to Inf and left the fit
        # NaN; below 1/floatmax the log density is -log(area). Every other area gives
        # log(1/area) exactly as before.
        @test all(a -> SMLMClustering._log_inv_area(a) == log(1.0 / a), [1e-300, 1e-6, 0.37, 1.0, 2.5, 1e6, 1e300])
        @test SMLMClustering._log_inv_area(1e-309) ≈ -log(1e-309)
        # Through cluster: the fifth emitter's log density, log(1/area), equals the
        # threshold to the last bit, so it is foreground and the five form one cluster
        # (-log(area) is one ulp lower and left four).
        smld = _make_2d_smld([(0.0, 0.0, 1), (2.0, 0.0, 1), (0.0, 2.0, 1), (2.0, 2.0, 1), (0.8, 1.1, 1)])
        _, info = cluster(smld, MRFDensityClusterConfig(regime_thresholds = [-0.6705411482266566]))
        @test info.n_clusters == 1 && info.n_clustered == 5
        h = 2.0^-520     # a group 1e-156 µm across: its cells are below 1/floatmax
        smld = _make_2d_smld([(0.0, 0.0, 1), (h, 0.0, 1), (0.0, h, 1), (h, h, 1), (2h, h, 1)])
        lr = SMLMClustering._log_density_values(smld, :voronoi, 20, true)
        @test all(isfinite, lr)
        @test isfinite(only(SMLMClustering._regime_thresholds(SMLMClustering._gmm_em_1d(lr, 2))))
    end

    @testset "cluster with infinite and repeated thresholds" begin
        smld = _calibration_scene(22)
        n = length(smld.emitters)
        run(K, t) = cluster(smld, MRFDensityClusterConfig(n_regimes = K, regime_thresholds = t,
                                                          density_estimator = :knn,
                                                          per_dataset = false))
        counts(o, K) = [count(==(k), o.metadata["mrf_regime_per_emitter"]) for k in 1:K]
        o, info = run(2, [-Inf])                      # every emitter in the upper regime
        @test counts(o, 2) == [0, n]
        o, info = run(2, [Inf])                       # every emitter in the lower regime
        @test counts(o, 2) == [n, 0]
        @test info.n_clusters == 0
        t = only(calibrate_regime_thresholds(smld; n_regimes = 2))
        o2, info2 = run(2, [t])
        c2 = counts(o2, 2)
        @test all(>(0), c2)
        o3, info3 = run(3, [t, t])                    # empty middle regime
        @test counts(o3, 3) == [c2[1], 0, c2[2]]
        o3, _ = run(3, [-Inf, t])                     # empty lowest regime
        @test counts(o3, 3) == [0, c2[1], c2[2]]
        o3, _ = run(3, [t, Inf])                      # empty highest regime
        @test counts(o3, 3) == [c2[1], c2[2], 0]
    end

    @testset "calibrate_regime_thresholds warns on an empty regime" begin
        we = SMLMClustering._warn_empty_regimes
        @test (@test_logs we([1.0], 2)) == Int[]
        @test (@test_logs we([1.0, 2.0], 3)) == Int[]
        @test (@test_logs (:warn, r"regime\(s\) \[2\] of 2") we([Inf], 2)) == [2]
        @test (@test_logs (:warn, r"regime\(s\) \[1\] of 2") we([-Inf], 2)) == [1]
        @test (@test_logs (:warn, r"regime\(s\) \[2\] of 3") we([1.0, 1.0], 3)) == [2]
        @test (@test_logs (:warn, r"regime\(s\) \[1, 3\] of 3") we([-Inf, Inf], 3)) == [1, 3]
        @test (@test_logs (:warn,) we([-Inf, -Inf], 3)) == [1, 2]
        # The exported function warns: 60 uniform points fitted with four regimes leave
        # regime 2 empty (two equal thresholds).
        rng = Xoshiro(24)
        smld60 = _make_2d_smld([(rand(rng), rand(rng), 1) for _ in 1:60])
        thr = @test_logs (:warn, r"regime\(s\) \[2\] of 4") calibrate_regime_thresholds(smld60; n_regimes = 4)
        @test length(thr) == 3 && thr[1] == thr[2] && thr[2] < thr[3]
    end

    @testset "kNN density counts only the area inside the field" begin
        area(x, y, r) = SMLMClustering._disc_area_in_box(x, y, r, (0.0, 2.0), (0.0, 1.0))
        @test area(1.0, 0.5, 0.4) ≈ π * 0.4^2                     # inside
        @test area(1.0, 0.0, 0.4) ≈ π * 0.4^2 / 2                 # on a side
        @test area(0.0, 1.0, 0.4) ≈ π * 0.4^2 / 4                 # in a corner
        @test area(1.0, 0.5, 3.0) ≈ 2.0                           # the whole field
        # Against a fine grid of points, off a corner that the circle holds, and one it does not.
        for (x, y, r) in ((0.1, 0.15, 0.3), (0.1, 0.15, 0.17), (0.3, 0.9, 0.95))
            g = 0.0005:0.001:2
            @test area(x, y, r) ≈ 1e-6 * count(hypot(u - x, v - y) < r for u in g, v in g if v < 1) rtol = 0.002
        end
        rng = Xoshiro(1)
        X = 5 .* rand(rng, 2, 20_000)                             # 800 per µm²
        rho = SMLMClustering._knn_density(X, 20)
        rim = [min(x, y, 5 - x, 5 - y) < 0.03 for (x, y) in eachcol(X)]
        @test median(rho[rim]) ≈ 800 rtol = 0.1
        @test median(rho[.!rim]) ≈ 800 rtol = 0.05
        # When every circle covers the field, all densities are the same, to the last bit.
        few = SMLMClustering._knn_density([0.0 1.0 2.0; 0.0 3.0 7.0], 2)
        @test few == fill(2 / 14, 3)
        # Points on one line span no field; they keep the area of the circle.
        @test SMLMClustering._knn_density([1.0 2.0 3.0; 1.0 1.0 1.0], 1) ≈ fill(1 / π, 3)
    end

    @testset "the border of the field is not taken for a regime" begin
        # Five discs 2 times denser than the background of 300 per µm².
        rng = Xoshiro(1)
        discs = [(1.2, 1.2), (3.8, 1.2), (1.2, 3.8), (3.8, 3.8), (2.5, 2.5)]
        pts = Tuple{Float64,Float64,Int}[]; dense = Bool[]
        for _ in 1:15_000
            x, y = 5 * rand(rng), 5 * rand(rng)
            d = any(hypot(x - a, y - b) < 0.5 for (a, b) in discs)
            (d || rand(rng, Bool)) && (push!(pts, (x, y, 1)); push!(dense, d))
        end
        out, _ = cluster(_make_2d_smld(pts), MRFDensityClusterConfig(density_estimator = :knn))
        @test mean((out.metadata["mrf_regime_per_emitter"] .== 2) .== dense) > 0.85
    end

end

@testset "calibrated thresholds have the memory layout of a vector" begin
    t = SMLMClustering.RegimeThresholds([1.5, 2.5], (; density_estimator = :knn, density_k = 20, n_added = 1))
    @test strides(t) == (1,)
    @test GC.@preserve t unsafe_load(pointer(t, 2)) == 2.5
end
