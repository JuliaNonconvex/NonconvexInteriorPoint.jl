"""
    IPMEvaluationSelection

Selects the evaluation strategy of individual constraints through NonconvexCore's
label mechanism (`flags`): a constraint whose `flags` intersect `matrixfree` is
evaluated matrix-free (implicit products, iterative solves, no dense assembly),
and a constraint whose `flags` intersect `trace` is evaluated with randomized
trace estimation (implies matrix-free). The `_all` flags select every
constraint. An explicit label selection dominates the `_all` flags; `trace`
dominates `matrixfree`; unselected constraints use the dense strategy.
"""
struct IPMEvaluationSelection
    matrixfree::Set{Symbol}
    trace::Set{Symbol}
    matrixfree_all::Bool
    trace_all::Bool
end
function IPMEvaluationSelection(;
    matrixfree::Union{Symbol,AbstractVector{Symbol}}=Symbol[],
    trace::Union{Symbol,AbstractVector{Symbol}}=Symbol[],
    matrixfree_all::Bool=false,
    trace_all::Bool=false,
)
    mf = matrixfree isa Symbol ? Set{Symbol}([matrixfree]) : Set{Symbol}(matrixfree)
    tr = trace isa Symbol ? Set{Symbol}([trace]) : Set{Symbol}(trace)
    return IPMEvaluationSelection(mf, tr, matrixfree_all, trace_all)
end

"""
    BarrierSelection

Selects which constraints enter the barrier of [`IPMAlg`](@ref) and with
which barrier type (mirroring the constraint-relaxation selections of the
ecosystem):

- `ineq = false`: inequality constraints are excluded from the barrier and
  enforced as hard slacked constraints (`c_I(x) + s = 0`) — the per-category
  counterpart of `slacks = true`;
- `box = false`: variable bounds are excluded from the barrier (and not
  enforced);
- `sd = false`: semidefinite/set constraints are excluded from the barrier
  (and not enforced — use with care);
- `labels`: constraints carrying any of these labels are excluded from the
  barrier (inequalities become slacked, sets are not enforced);
- `ineq_type`: `:log` (`-ln t`), `:inv` (`1/t`) or `:quad` (`1/(2t²)`)
  scalar barrier on the inequality slacks;
- `box_type`: the same for the bound distances;
- `sd_type`: `:logdet` (`-log det X`, the default), `:inverse` (`tr(X⁻¹)`)
  or `:inverse_square` (`tr(X⁻²)/2`) for the semidefinite barriers
  (implemented by NonconvexSemidefinite for the dense oracle; the
  matrix-free and trace oracles support `:logdet`).
"""
struct BarrierSelection
    ineq::Bool
    box::Bool
    sd::Bool
    labels::Set{Symbol}
    ineq_type::Symbol
    box_type::Symbol
    sd_type::Symbol
end
function BarrierSelection(;
    ineq::Bool=true,
    box::Bool=true,
    sd::Bool=true,
    labels::Union{Symbol,AbstractVector{Symbol}}=Symbol[],
    ineq_type::Symbol=:log,
    box_type::Symbol=:log,
    sd_type::Symbol=:logdet,
)
    ineq_type in (:log, :inv, :quad) ||
        throw(ArgumentError("ineq_type must be :log, :inv or :quad"))
    box_type in (:log, :inv, :quad) ||
        throw(ArgumentError("box_type must be :log, :inv or :quad"))
    sd_type in (:logdet, :inverse, :inverse_square) ||
        throw(ArgumentError("sd_type must be :logdet, :inverse or :inverse_square"))
    lab = labels isa Symbol ? Set{Symbol}([labels]) : Set{Symbol}(labels)
    return BarrierSelection(ineq, box, sd, lab, ineq_type, box_type, sd_type)
end
"""
    IPMOptions

Options for [`IPMAlg`](@ref), constructed with keyword arguments
(`IPMOptions(; tol = 1e-8, mu_init = 0.1, ...)`).

## Keywords

- `tol::Real = 1e-8`: primal and (scaled) dual feasibility tolerance.
- `mu_init::Real = 0.1`: initial barrier parameter (slacked path).
- `primal_mu_init::Real = 0.75`: initial barrier parameter for the
  primal-barrier (`slacks = false`) path.
- `mu_min::Real = 1e-11`: terminal barrier parameter.
- `mu_linear_decrease_factor::Real = 0.2`: linear `μ` decrease factor.
- `mu_superlinear_decrease_power::Real = 1.5`: superlinear `μ` decrease power.
- `theta_mu::Real = 1.5`: switch to the superlinear `μ` update when the
  barrier KKT error drops below `theta_mu * μ`.
- `max_iter::Int = 3000`: maximum number of iterations.
- `linear_solver::Symbol = :auto`: `:auto` (Krylov if any matrix-free or
  trace-estimated constraint is present, dense otherwise), `:direct`
  (assembled symmetric KKT, requires no matrix-free/trace constraints) or
  `:krylov` (preconditioned MINRES on the augmented KKT).
- `slacks::Bool = false`: when `true`, inequality constraints are rewritten
  with explicit slack variables (`c_I(x) + s = 0`, `s ≥ 0`, slack barrier
  `-μ Σ ln sᵢ`), matching the Ipopt-style slacked formulation; when `false`
  (the default), inequalities and PSD constraints enter the log barrier
  directly, their gradients are assembled from adjoints (no Jacobians are
  materialized), and only the equality constraints contribute Jacobians to
  the KKT system.
- `barrier::BarrierSelection = BarrierSelection()`: which constraints enter
  the barrier and with which barrier type (see [`BarrierSelection`](@ref)).
- `inner::Union{Nothing,NonconvexCore.AbstractOptimizer} = nothing`: an
  optional inner optimizer used to solve each barrier subproblem (any
  NonconvexCore optimizer); `nothing` uses the built-in Newton solver.
  The inner-optimizer loop applies to the primal-barrier path; the slacked
  path uses its built-in slacked Newton solver.
- `inner_options = nothing`: options for the inner optimizer.
- `inner_max_iter::Int = 50`: maximum Newton iterations per barrier
  subproblem for the built-in inner solver.
- `evaluation::IPMEvaluationSelection = IPMEvaluationSelection()`: per-label
  evaluation strategy selection.
- `krylov_tol::Real = 1e-8`: relative tolerance of the Krylov KKT solve.
- `krylov_maxiter::Int = 200`: maximum Krylov iterations per KKT solve.
- `trace_nprobes::Int = 10`: number of Hutchinson/SLQ probes.
- `trace_lanczos_deg::Int = 30`: Lanczos degree in stochastic Lanczos
  quadrature.
- `trace_method::Symbol = :slq`: log-determinant estimation method for
  `:trace`-labeled PSD constraints — one of `:slq` (stochastic Lanczos
  quadrature), `:chebyshev`, `:hutchpp`, `:rational`, `:taylor`,
  `:integration`, `:lowrank` (see `NonconvexSemidefinite.logdet_estimate`).
- `trace_cg_tol::Real = 1e-6`: conjugate-gradient tolerance for `X⁻¹v` solves.
- `trace_final_exact::Bool = false`: switch trace-estimated constraints to
  the exact oracle for the final barrier iterations.
- `linear_constraints::Bool = true`: detect and handle linear constraints
  natively with cached constant Jacobians (structural `LinearFunction`
  detection plus a Jacobian-constancy probe).
- `bound_relax_factor::Real = 1e-8`: relative relaxation of the variable
  bounds at initialization.
- `relaxed_labels = nothing`: `Symbol`, vector of `Symbol`s, or `nothing`;
  constraints carrying any of these labels are moved from hard constraints
  into a quadratic penalty (relaxation).
- `relaxed_penalty_rho::Real = 1e4`: penalty weight for relaxed constraints.
- `tau::Real = 0.995`: fraction-to-the-boundary parameter.
- `line_search::Union{Nothing,Symbol} = nothing`: `:merit` (exact-penalty
  backtracking) or `:filter` (Wächter–Biegler filter acceptance with
  feasibility restoration). The default is `:filter` whenever the slacked
  path is selected (IPOPT-style: `slacks = true`, `barrier.ineq = false`, or
  excluded barrier labels) and `:merit` for the primal-barrier path.
- `filter_gamma::Real = 1e-5`: the filter margin parameter (both the
  θ- and the f-switching margins).
- `slacked_filter_gamma::Real = 1e-8`: the Wächter–Biegler filter margin
  for the slacked filter path.
- `filter_beta::Real = 0.99999`, `filter_small_infeasibility_factor::Real =
  1e-4`, `filter_upper_bound::Real = 1e4`,
  `filter_upper_bound_factor::Real = 1e4`,
  `filter_armijo_fraction::Real = 1e-8`: Wächter–Biegler
  filter constants for the slacked path.
- `switching_delta::Real = 1.0`, `switching_merit_exponent::Real = 2.3`,
  `switching_infeasibility_exponent::Real = 1.1`: switching-condition
  parameters of the slacked filter line search.
- `filter_capacity::Int = 0` (unlimited), `filter_ubd_raise_trigger::Int =
  3`, `filter_ubd_max_raises::Int = 4`,
  `filter_reset_iteration_threshold::Int = 5`,
  `max_number_filter_resets::Int = 5`, `filter_merit_max_increase::Real =
  5.0`: Wächter–Biegler filter management (capacity/upper-bound raise,
  filter reset after consecutive filter rejections, and IPOPT's `obj_max_inc`
  guard against astronomical merit increases).
- `watchdog_shortened_iterations_trigger::Int = 10`,
  `watchdog_max_trial_iterations::Int = 3`, `tiny_step_factor::Real =
  10.0`: watchdog and tiny-step parameters (the tiny-step test uses
  `tiny_step_factor * eps()`) of the line search (0 disables
  the watchdog).
- `adaptive_tau::Bool = true`, `tau_min::Real = 0.99`: use the IPOPT/Uno
  adaptive fraction-to-the-boundary rule `max(tau_min, 1 - mu)` on the
  slacked filter path; the fixed `tau` is still used when disabled or on
  the merit path.
- `max_restorations::Int = 5`, `restoration_max_iter::Int = 50`,
  `restoration_prox_weight::Real = 1e-8`,
  `restoration_reduction_factor::Real = 0.9`: elastic feasibility
  restoration parameters used when the slacked filter line search fails.
- `projected_dual_factor::Real = 10.0`,
  `projected_dual_tolerance::Real = 1e-6`: acceptance multiplier and absolute
  floor for the projected-stationarity fallback certificate.
- `barrier_k_epsilon::Real = 10.0`,
  `barrier_update_fraction::Real = 10.0`: IPOPT/Uno barrier-update quality
  threshold `E_mu <= k_epsilon * mu` and terminal barrier floor
  `max(mu_min, tol / update_fraction)`.
- `line_search_gamma_alpha::Real = 0.05`: minimum filter line-search step
  factor (IPOPT/Uno `gamma_alpha`).
- `function_scaling::Bool = true`: enable IPOPT-style gradient-based
  objective/constraint scaling on the pure evaluator slacked filter path.
- `scale_duals_with_step_length::Bool = true`: scale the constraint-dual
  Newton step by the line-search step length (otherwise take the full dual
  step, safeguarded by the `λI ≥ 0` boundary).
- `feasibility_margin::Real = 1e-2` and
  `feasibility_objective_weight::Real = 1e-8`: violation margin and weak
  objective pull for the primal-barrier feasibility stage;
  `slacked_feasibility_margin::Real = 1e-5` and
  `slacked_feasibility_objective_weight::Real = 1e-11` override them on the
  slacked path.
- `s_min::Real = 1e-8`: absolute floor used when clamping slacked
  inequality slacks after a step (bound distances are protected by the
  fraction-to-the-boundary `tau` and the outward bound relaxation).
- `max_time::Real = Inf`: time limit in seconds.
- `feasibility_max_iter::Int = 200`: maximum regularized-Newton iterations
  of the pre-barrier feasibility stage, which runs when the initial point
  violates inequalities, bounds or equalities (set to `0` to disable it —
  the smoothly extended barrier then restores feasibility on its own).
- `verbose::Bool = false`: print iteration information.
- `rng::Random.AbstractRNG = Random.default_rng()`: random number generator
  for the trace estimators.
"""
struct IPMOptions
    tol::Float64
    mu_init::Float64
    primal_mu_init::Float64
    mu_min::Float64
    mu_linear_decrease_factor::Float64
    mu_superlinear_decrease_power::Float64
    theta_mu::Float64
    max_iter::Int
    linear_solver::Symbol
    slacks::Bool
    barrier::BarrierSelection
    inner::Union{Nothing,AbstractOptimizer}
    inner_options::Any
    inner_max_iter::Int
    evaluation::IPMEvaluationSelection
    krylov_tol::Float64
    krylov_maxiter::Int
    trace_nprobes::Int
    trace_lanczos_deg::Int
    trace_method::Symbol
    trace_cg_tol::Float64
    trace_final_exact::Bool
    linear_constraints::Bool
    bound_relax_factor::Float64
    relaxed_labels::Union{Nothing,Symbol,AbstractVector{Symbol}}
    relaxed_penalty_rho::Float64
    tau::Float64
    s_min::Float64
    line_search::Symbol
    filter_gamma::Float64
    max_time::Float64
    feasibility_max_iter::Int
    verbose::Bool
    rng::Random.AbstractRNG
    slacked_filter_gamma::Float64
    filter_beta::Float64
    filter_small_infeasibility_factor::Float64
    filter_upper_bound::Float64
    filter_upper_bound_factor::Float64
    filter_armijo_fraction::Float64
    switching_delta::Float64
    switching_merit_exponent::Float64
    switching_infeasibility_exponent::Float64
    function_scaling::Bool
    scale_duals_with_step_length::Bool
    feasibility_margin::Float64
    feasibility_objective_weight::Float64
    slacked_feasibility_margin::Float64
    slacked_feasibility_objective_weight::Float64
    adaptive_tau::Bool
    tau_min::Float64
    filter_capacity::Int
    filter_ubd_raise_trigger::Int
    filter_ubd_max_raises::Int
    filter_reset_iteration_threshold::Int
    max_number_filter_resets::Int
    filter_merit_max_increase::Float64
    watchdog_shortened_iterations_trigger::Int
    watchdog_max_trial_iterations::Int
    tiny_step_factor::Float64
    max_restorations::Int
    restoration_max_iter::Int
    restoration_prox_weight::Float64
    restoration_reduction_factor::Float64
    projected_dual_factor::Float64
    projected_dual_tolerance::Float64
    barrier_k_epsilon::Float64
    barrier_update_fraction::Float64
    line_search_gamma_alpha::Float64
end
function IPMOptions(;
    tol::Real=1e-8,
    mu_init::Real=0.1,
    primal_mu_init::Real=0.75,
    mu_min::Real=1e-11,
    mu_linear_decrease_factor::Real=0.2,
    mu_superlinear_decrease_power::Real=1.5,
    theta_mu::Real=1.5,
    max_iter::Integer=3000,
    linear_solver::Symbol=:auto,
    slacks::Bool=false,
    barrier::BarrierSelection=BarrierSelection(),
    inner::Union{Nothing,AbstractOptimizer}=nothing,
    inner_options=nothing,
    inner_max_iter::Integer=50,
    evaluation::IPMEvaluationSelection=IPMEvaluationSelection(),
    krylov_tol::Real=1e-8,
    krylov_maxiter::Integer=200,
    trace_nprobes::Integer=10,
    trace_lanczos_deg::Integer=30,
    trace_method::Symbol=:slq,
    trace_cg_tol::Real=1e-6,
    trace_final_exact::Bool=false,
    linear_constraints::Bool=true,
    bound_relax_factor::Real=1e-8,
    relaxed_labels=nothing,
    relaxed_penalty_rho::Real=1e4,
    tau::Real=0.995,
    s_min::Real=1e-8,
    line_search::Union{Nothing,Symbol}=nothing,
    filter_gamma::Real=1e-5,
    max_time::Real=Inf,
    feasibility_max_iter::Integer=200,
    verbose::Bool=false,
    rng::Random.AbstractRNG=Random.default_rng(),
    slacked_filter_gamma::Real=1e-8,
    filter_beta::Real=0.99999,
    filter_small_infeasibility_factor::Real=1e-4,
    filter_upper_bound::Real=1e4,
    filter_upper_bound_factor::Real=1e4,
    filter_armijo_fraction::Real=1e-8,
    switching_delta::Real=1.0,
    switching_merit_exponent::Real=2.3,
    switching_infeasibility_exponent::Real=1.1,
    function_scaling::Bool=true,
    scale_duals_with_step_length::Bool=true,
    feasibility_margin::Real=1e-2,
    feasibility_objective_weight::Real=1e-8,
    slacked_feasibility_margin::Real=1e-5,
    slacked_feasibility_objective_weight::Real=1e-11,
    adaptive_tau::Bool=true,
    tau_min::Real=0.99,
    filter_capacity::Integer=0,
    filter_ubd_raise_trigger::Integer=3,
    filter_ubd_max_raises::Integer=4,
    filter_reset_iteration_threshold::Integer=5,
    max_number_filter_resets::Integer=5,
    filter_merit_max_increase::Real=5.0,
    watchdog_shortened_iterations_trigger::Integer=10,
    watchdog_max_trial_iterations::Integer=3,
    tiny_step_factor::Real=10.0,
    max_restorations::Integer=5,
    restoration_max_iter::Integer=50,
    restoration_prox_weight::Real=1e-8,
    restoration_reduction_factor::Real=0.9,
    projected_dual_factor::Real=10.0,
    projected_dual_tolerance::Real=1e-6,
    barrier_k_epsilon::Real=10.0,
    barrier_update_fraction::Real=10.0,
    line_search_gamma_alpha::Real=0.05,
)
    linear_solver in (:auto, :direct, :krylov) ||
        throw(ArgumentError("linear_solver must be :auto, :direct or :krylov"))
    max_iter > 0 || throw(ArgumentError("max_iter must be positive"))
    slacked_default = slacks || !barrier.ineq || !isempty(barrier.labels)
    ls = line_search === nothing ? (slacked_default ? :filter : :merit) : line_search
    ls in (:merit, :filter) ||
        throw(ArgumentError("line_search must be :merit or :filter"))
    return IPMOptions(
        Float64(tol),
        Float64(mu_init),
        Float64(primal_mu_init),
        Float64(mu_min),
        Float64(mu_linear_decrease_factor),
        Float64(mu_superlinear_decrease_power),
        Float64(theta_mu),
        Int(max_iter),
        linear_solver,
        slacks,
        barrier,
        inner,
        inner_options,
        Int(inner_max_iter),
        evaluation,
        Float64(krylov_tol),
        Int(krylov_maxiter),
        Int(trace_nprobes),
        Int(trace_lanczos_deg),
        trace_method,
        Float64(trace_cg_tol),
        trace_final_exact,
        linear_constraints,
        Float64(bound_relax_factor),
        relaxed_labels,
        Float64(relaxed_penalty_rho),
        Float64(tau),
        Float64(s_min),
        ls,
        Float64(filter_gamma),
        Float64(max_time),
        Int(feasibility_max_iter),
        verbose,
        rng,
        Float64(slacked_filter_gamma),
        Float64(filter_beta),
        Float64(filter_small_infeasibility_factor),
        Float64(filter_upper_bound),
        Float64(filter_upper_bound_factor),
        Float64(filter_armijo_fraction),
        Float64(switching_delta),
        Float64(switching_merit_exponent),
        Float64(switching_infeasibility_exponent),
        function_scaling,
        scale_duals_with_step_length,
        Float64(feasibility_margin),
        Float64(feasibility_objective_weight),
        Float64(slacked_feasibility_margin),
        Float64(slacked_feasibility_objective_weight),
        adaptive_tau,
        Float64(tau_min),
        Int(filter_capacity),
        Int(filter_ubd_raise_trigger),
        Int(filter_ubd_max_raises),
        Int(filter_reset_iteration_threshold),
        Int(max_number_filter_resets),
        Float64(filter_merit_max_increase),
        Int(watchdog_shortened_iterations_trigger),
        Int(watchdog_max_trial_iterations),
        Float64(tiny_step_factor),
        Int(max_restorations),
        Int(restoration_max_iter),
        Float64(restoration_prox_weight),
        Float64(restoration_reduction_factor),
        Float64(projected_dual_factor),
        Float64(projected_dual_tolerance),
        Float64(barrier_k_epsilon),
        Float64(barrier_update_fraction),
        Float64(line_search_gamma_alpha),
    )
end

# Labels of constraints that are relaxed (moved to a penalty) rather than
# enforced.
function _relaxed_set(opts::IPMOptions)
    l = opts.relaxed_labels
    l === nothing && return Set{Symbol}()
    l isa Symbol && return Set{Symbol}([l])
    return Set{Symbol}(l)
end
