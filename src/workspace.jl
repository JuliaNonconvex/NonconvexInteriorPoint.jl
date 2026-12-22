# Workspace and the interior-point main loop (primal barrier form).

"""
    IPMAlg

A barrier interior-point method for smooth, generally nonconvex nonlinear
programs: box bounds, inequalities and set constraints (including `PSDCone`)
enter a log-barrier objective (slacks derived exactly, keeping the iterates
on the central path), while equality constraints are enforced through the
KKT system with an inertia-correction loop. Evaluation strategies are
selectable per constraint via NonconvexCore labels
([`IPMEvaluationSelection`](@ref)). Options are set with
[`IPMOptions`](@ref).
"""
struct IPMAlg <: AbstractOptimizer end

function NonconvexCore.solver_capabilities(::IPMAlg)
    return ConstraintCapabilities(;
        linear_eq=true,
        nonlinear_eq=true,
        linear_ineq=true,
        nonlinear_ineq=true,
        linear_sd=true,
        nonlinear_sd=true,
        sets_eq=true,
        sets_ineq=true,
        sets_sd=true,
        sets_simplex=true,
        sets_product=true,
        sets_chance=false,
        variable_sets_sd=true,
        variable_sets_simplex=true,
        box=true,
        continuous=true,
        binary=false,
        integer=false,
        infinite_bounds=true,
    )
end

"""
    IPMWorkspace

Workspace of [`IPMAlg`](@ref): holds the original `VecModel`, the flattened
[`IPMModel`](@ref), the initial point, and the [`IPMOptions`](@ref).
"""
mutable struct IPMWorkspace{M,IP} <: Workspace
    model::M
    ipm::IP
    x0::Vector{Float64}
    options::IPMOptions
end

function Workspace(
    model::VecModel,
    optimizer::IPMAlg,
    x0::AbstractVector;
    options::IPMOptions=IPMOptions(),
    kwargs...,
)
    return IPMWorkspace(model, build_ipm_model(model, options), Float64.(x0), options)
end
function Workspace(model::VecModel, optimizer::IPMAlg; kwargs...)
    return Workspace(model, optimizer, getinit(model); kwargs...)
end

function optimize!(workspace::IPMWorkspace)
    m = workspace.ipm
    opts = workspace.options
    t0 = time()
    res = if opts.slacks || any_ineq_slacked(m)
        _ipm_solve_slacked!(m, opts, workspace.x0)
    elseif opts.inner isa FirstOrderInnerAlg
        _ipm_solve_inner_first_order!(m, opts, workspace.x0)
    elseif opts.inner === nothing
        r1 = _ipm_solve!(m, opts; x0=workspace.x0)
        # A terminal-μ stall with a large projected-dual residual can be a
        # basin/local-active-set artifact: restarting the barrier from the
        # returned point with a fresh μ_init (and the feasibility stage
        # disabled) often recovers the better branch without changing the
        # final unslacked barrier semantics.
        if r1 isa IPMResult &&
            r1.status !== :converged &&
            r1.status !== :time_limit &&
            !isempty(r1.minimizer)
            remaining = opts.max_time - (time() - t0)
            restart_feasible = all(
                s -> barrier_strictly_feasible(s[1], s[2], r1.minimizer), m.setcons
            )
            if remaining > 1.0 && restart_feasible
                r2 = _ipm_solve!(
                    m,
                    opts;
                    x0=r1.minimizer,
                    skip_feasibility=true,
                    max_time_budget=remaining,
                )
                if r2 isa IPMResult &&
                    (r2.status === :converged || r2.minimum <= r1.minimum)
                    r1 = r2
                end
            end
        end
        r1
    else
        _ipm_solve_inner!(m, opts, workspace.x0)
    end
    # do not leak temporary bound relaxations or function scaling into
    # subsequent solves on the same workspace/model
    _reset_bounds!(m)
    _reset_function_scaling!(m)
    elapsed = time() - t0
    if res isa IPMResult
        return IPMResult(
            res.minimizer,
            res.minimum,
            res.status,
            res.fcalls,
            res.iterations,
            res.duals,
            res.slacks,
            res.residuals,
            res.reason,
            res.barrier_mu,
            elapsed,
        )
    end
    return res
end

# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

# Resolve the linear-solver mode (:direct or :krylov) from the options and
# the presence of matrix-free/trace-estimated constraints.
function _solver_mode(m::IPMModel, opts::IPMOptions)
    opts.linear_solver === :krylov && return :krylov
    opts.linear_solver === :direct && return :direct
    # :auto
    modes = vcat(m.nleq_modes, m.nlineq_modes, Symbol[s[3] for s in m.setcons])
    return any(mode -> mode !== :dense, modes) ? :krylov : :direct
end

# Whether the evaluator-only sparse KKT path is safe for this model. The
# sparse assembly currently handles only the shared JuMP evaluator rows (plus
# linear equality rows/pins): native constraints, set constraints, relaxed
# penalties, linear inequalities, and native objectives still need the dense
# path.
function _can_use_sparse_kkt(m::IPMModel, opts::IPMOptions; slacked::Bool=false)
    m.jump === nothing && return false
    m.jump_obj || return false
    m.n_jump_ineq == m.jump.nineq || return false
    m.n_jump_eq == m.jump.neq || return false
    length(m.nleqs) == (m.n_jump_eq > 0 ? 1 : 0) || return false
    length(m.nlineqs) == (m.n_jump_ineq > 0 ? 1 : 0) || return false
    isempty(m.setcons) || return false
    isempty(m.relaxed_eqs) || return false
    isempty(m.relaxed_ineqs) || return false
    m.linAineq === nothing || return false
    if slacked && any(m.nlineq_barrier)
        # barriered rows need extra rank-one barrier Hessian terms outside
        # the cached slacked pattern; the generic sparse/dense paths handle them
        return false
    end
    return true
end

# Whether _newton_barrier_step! will solve the direct KKT system via a
# sparse path (so the dense equality Jacobian st.J is not needed).
function _direct_sparse_kkt(m::IPMModel, st::IPMState, opts::IPMOptions)
    st.n + st.mE > 600 || return false
    return _can_use_sparse_kkt(m, opts) ||
           _can_use_generic_sparse_kkt(m, opts; slacked=false)
end

function _init_x!(x::Vector{Float64}, m::IPMModel, opts::IPMOptions)
    r = opts.bound_relax_factor
    @inbounds for i in 1:m.n
        m.fixed_bounds[i] && continue # pinned by an equality row, not a barrier
        lo, hi = isfinite(m.xl[i]), isfinite(m.xu[i])
        if lo && hi
            width = m.xu[i] - m.xl[i]
            dl = max(r * (1 + abs(m.xl[i])), r)
            du = max(r * (1 + abs(m.xu[i])), r)
            # keep the perturbation strictly inside narrow intervals instead
            # of letting the two independent clamps cross
            d = min(max(dl, du), 0.25 * width)
            if x[i] < m.xl[i] + d || x[i] > m.xu[i] - d
                x[i] = clamp(x[i], m.xl[i] + d, m.xu[i] - d)
            end
        elseif lo
            d = max(r * (1 + abs(m.xl[i])), r)
            x[i] = max(x[i], m.xl[i] + d)
        elseif hi
            d = max(r * (1 + abs(m.xu[i])), r)
            x[i] = min(x[i], m.xu[i] - d)
        end
    end
    return x
end

# Equality-Jacobian-times-direction J_E dx (for the directional merit
# derivative; the JuMP-converted models read it from the evaluator).
function _jeq_prod(
    m::IPMModel, st, dx::AbstractVector, mode::Symbol; use_dense_j::Bool=false
)
    isempty(st.cE) && return zeros(0)
    Jdx = zeros(st.mE)
    if m.jump !== nothing
        return _jump_eq_jac_mul!(Jdx, m, st.x, dx)
    end
    if use_dense_j && size(st.J) == (st.mE, st.n)
        mul!(Jdx, st.J, dx)
        return Jdx
    end
    offset = 1
    for (k, c) in enumerate(m.nleqs)
        d = getdim(c)
        Jdx[offset:(offset + d - 1)] .= jacprod(c, st.x, dx)
        offset += d
    end
    if m.linAeq !== nothing
        mul!(Jdx, m.linAeq, dx)
    end
    return Jdx
end

# Minimum slack of the barriered inequalities and bounds (for the
# central-path safeguard of the pure-dual bypass: a full step must not
# crush a barriered slack against the boundary, where the barrier terms
# μ/s and the Hessian terms μ/s² explode).
function _min_barrier_slack(m::IPMModel, x::AbstractVector, opts::IPMOptions)
    mins = Inf
    nji = m.jump === nothing ? 0 : m.n_jump_ineq
    if nji > 0 && m.nlineq_barrier[1]
        # the JuMP inequality block: one evaluator pass
        jm = m.jump
        g = zeros(jm.nineq + jm.neq)
        NonconvexCore.jump_constraint_values!(jm, g, x)
        for i in 1:jm.nineq
            mins = min(mins, -g[i])
        end
    end
    for (k, c) in enumerate(m.nlineqs)
        (nji > 0 ? k > 1 : true) && m.nlineq_barrier[k] || continue
        for v in _vec(c(x))
            mins = min(mins, -v)
        end
    end
    if m.linAineq !== nothing && any(m.lin_ineq_barrier)
        v = m.linAineq * x .- m.linbineq
        for i in findall(m.lin_ineq_barrier)
            mins = min(mins, -v[i])
        end
    end
    if opts.barrier.box
        @inbounds for i in 1:m.n
            m.fixed_bounds[i] && continue
            isfinite(m.xl[i]) && (mins = min(mins, x[i] - m.xl[i]))
            isfinite(m.xu[i]) && (mins = min(mins, m.xu[i] - x[i]))
        end
    end
    return mins
end

# Transposed-equality-Jacobian-times-multipliers (for the stationarity
# residual g + J_E' λE).
function _jteq_λ!(r::AbstractVector, m::IPMModel, x::AbstractVector, lamE::AbstractVector)
    if m.jump !== nothing
        return _jump_jteq_λ!(r, m, x, lamE)
    end
    offset = 1
    for (k, c) in enumerate(m.nleqs)
        d = getdim(c)
        jtprod!(r, c, x, view(lamE, offset:(offset + d - 1)))
        offset += d
    end
    if m.linAeq !== nothing
        mul!(r, m.linAeq', view(lamE, offset:(offset + size(m.linAeq, 1) - 1)), 1.0, 1.0)
        offset += size(m.linAeq, 1)
    end
    return nothing
end

# Load the primal constraint values at st.x into st.cE/st.cI, reusing the
# evaluator pass already performed by the cached JuMP barrier gradient (and
# avoiding fresh cE/cI allocations on the hot Newton path).
function _load_slacks!(m::IPMModel, st::IPMState, opts::IPMOptions)
    jm = m.jump
    nji, nje = jm === nothing ? (0, 0) : (m.n_jump_ineq, m.n_jump_eq)
    cache = m.kkt_cache
    if jm !== nothing && nji + nje > 0
        if cache isa SparseKKTCache &&
            cache.scratch_jm === jm &&
            cache.jac_valid &&
            cache.jac_x == st.x &&
            _can_fast_jump_merit(m, opts)
            nje > 0 && copyto!(
                view(st.cE, 1:nje),
                view(cache.gvals, (jm.nineq + 1):(jm.nineq + jm.neq)),
            )
            nji > 0 && copyto!(view(st.cI, 1:nji), view(cache.gvals, 1:jm.nineq))
        else
            g = zeros(Float64, jm.nineq + jm.neq)
            NonconvexCore.jump_constraint_values!(jm, g, st.x)
            nje > 0 &&
                copyto!(view(st.cE, 1:nje), view(g, (jm.nineq + 1):(jm.nineq + jm.neq)))
            nji > 0 && copyto!(view(st.cI, 1:nji), view(g, 1:jm.nineq))
        end
    end
    m.counter[] += length(m.nleqs) + length(m.nlineqs)
    offset = nje + 1
    for c in m.nleqs[(nje > 0 ? 2 : 1):end]
        v = _vec(c(st.x))
        d = length(v)
        copyto!(view(st.cE, offset:(offset + d - 1)), v)
        offset += d
    end
    offset = nji + 1
    for c in m.nlineqs[(nji > 0 ? 2 : 1):end]
        v = _vec(c(st.x))
        d = length(v)
        copyto!(view(st.cI, offset:(offset + d - 1)), v)
        offset += d
    end
    eval_linear_cons!(st.cE, st.cI, m, st.x)
    return nothing
end

# Re-evaluate the primal-barrier state residuals at the current st.x.
function _refresh_barrier_state!(m::IPMModel, st::IPMState, opts::IPMOptions)
    st.f = _aug_objective(m, st.x)
    m.counter[] += 1 + length(m.relaxed_eqs) + length(m.relaxed_ineqs)
    barrier_gradient!(st.gf, m, st.x, st.mu, opts)
    _load_slacks!(m, st, opts)
    primal_inf = max(
        isempty(st.cE) ? 0.0 : maximum(abs, st.cE),
        isempty(st.cI) ? 0.0 : maximum(v -> max(v, 0.0), st.cI),
        _set_violation(m, st.x),
    )
    # the KKT right-hand side starts as -(gf + J_E' λE): compute it once
    # here, derive the stationarity residual from it, and keep it for the
    # next inner Newton step at the same (x, mu)
    fill_rhs!(st, m, st.gf)
    dual_inf = isempty(st.gf) ? 0.0 : maximum(abs, view(st.rhs, 1:st.n))
    st.cached_dual = dual_inf
    st.cached_primal = primal_inf
    st.eval_mu = st.mu
    st.eval_valid = true
    return dual_inf, primal_inf
end

# Set-constraint violation contribution to the feasibility measure.
function _set_violation(m::IPMModel, x::AbstractVector)
    viol = 0.0
    for (k, (c, set, mode)) in enumerate(m.setcons)
        if set isa PSDCone
            X = Symmetric(_set_value(c, set, x))
            viol = max(viol, max(0.0, -minimum(eigvals(X))))
        else
            v = barrier_value(set, _set_value(c, set, x))
            isfinite(v) || (viol = max(viol, 1.0))
        end
    end
    return viol
end

# One Newton iteration on the barrier problem at st.mu (the built-in inner
# solver): evaluates the barrier, solves the KKT system, and takes a
# backtracking step. Returns `(:ok, kkt_inf, primal_inf)` or
# `(:fail, kkt_inf, primal_inf)`.
# Constraint-violation measure for the filter: the 1-norm of the equality
# residuals plus the positive-part sum of the inequalities plus the set
# violations.
function _filter_theta(m::IPMModel, x::AbstractVector)
    cE = zeros(mE(m))
    cI = zeros(mI(m))
    eval_nonlinear_cons!(cE, cI, m, x)
    eval_linear_cons!(cE, cI, m, x)
    return sum(abs, cE) + sum(max.(cI, 0.0)) + _set_violation(m, x)
end

# Wächter–Biegler filter acceptance: a trial pair (θ, f) is acceptable if
# it improves the violation or the objective by the margin γ against every
# filter entry.
function _filter_acceptable(
    F::Vector{Tuple{Float64,Float64}}, θ::Float64, f::Float64, γ::Float64
)
    @inbounds for (θj, fj) in F
        (θ <= (1 - γ) * θj || f <= fj - γ * θj) || return false
    end
    return true
end

# Directional derivative (right derivative) of the exact-penalty merit
# φ_μ(x) + ν‖c_E(x)‖₁ along dx. With an unregularized Newton direction
# J_E dx = -c_E this collapses to g'dx - ν‖c_E‖₁; when dual regularization is
# active J_E dx differs from -c_E and the exact slope must use the actual
# J_E dx (otherwise the line search tests against the wrong directional
# derivative and rejects descent steps).
function _penalty_directional_derivative(
    gf::AbstractVector,
    dx::AbstractVector,
    cE::AbstractVector,
    JEdx::AbstractVector,
    ν::Float64,
)
    d = dot(gf, dx)
    @inbounds for i in eachindex(cE)
        ji = i <= length(JEdx) ? JEdx[i] : 0.0
        ci = cE[i]
        d += ν * (ci > 0.0 ? ji : (ci < 0.0 ? -ji : abs(ji)))
    end
    return d
end

# Filter backtracking on the Newton direction: return the accepted step
# length (without moving the state); f-type steps (Armijo on the exact
# penalty) leave the filter unchanged, θ-type steps augment it. On total
# rejection, run the restoration phase (minimize the violation measure),
# move the state to the restored point and return -1.0 as the sentinel for
# "restoration accepted, no Newton step"; return 0.0 on failure.

function _filter_backtrack!(
    m::IPMModel,
    st::IPMState,
    opts::IPMOptions,
    xt,
    dx;
    use_dense_j::Bool=false,
    deadline::Float64=Inf,
)
    γ = opts.filter_gamma
    β = opts.filter_beta
    fast_filter = m.jump !== nothing && _can_fast_jump_merit(m, opts)
    θ_cur, φ_cur = if fast_filter
        φc, θc = _jump_filter_phi_theta(m, st.x, st.mu, opts, st.merit_g)
        θc, φc
    else
        _filter_theta(m, st.x), barrier_objective(m, st.x, st.mu, opts)
    end
    dφbar = dot(st.gf, dx)
    theta_min = opts.filter_small_infeasibility_factor * max(1.0, θ_cur)
    α = _bound_step(st.x, dx, m, opts)
    while α > 1e-14
        xt .= st.x .+ α .* dx
        if fast_filter
            φt, θt = _jump_filter_phi_theta(m, xt, st.mu, opts, st.merit_g)
        else
            φt = barrier_objective(m, xt, st.mu, opts)
            if isfinite(φt)
                θt = _filter_theta(m, xt)
            else
                θt = Inf
            end
        end
        if isfinite(φt)
            pred = -α * dφbar
            switching =
                pred > 0.0 &&
                α * ((-dφbar)^opts.switching_merit_exponent) >
                opts.switching_delta * max(θ_cur, 0.0)^opts.switching_infeasibility_exponent
            if θt < β * st.theta_upper
                if switching && θ_cur <= theta_min
                    actual = φ_cur - φt
                    if actual >= opts.filter_armijo_fraction * max(0.0, pred)
                        return α
                    end
                else
                    merit_ok = true
                    if isfinite(φ_cur) && φt > φ_cur
                        mag = abs(φ_cur) > 10.0 ? log10(abs(φ_cur)) : 1.0
                        if opts.filter_merit_max_increase + mag < log10(φt - φ_cur)
                            merit_ok = false
                        end
                    end
                    θ_ok = θt <= β * θ_cur + 10 * eps() * abs(θ_cur)
                    φ_ok =
                        isfinite(φ_cur) && φt <= φ_cur - γ * θ_cur + 10 * eps() * abs(φ_cur)
                    if merit_ok &&
                        θ_cur > 0.0 &&
                        (θ_ok || φ_ok) &&
                        _slacked_filter_acceptable(st.filter, θt, φt, β, γ)
                        dropped = _slacked_filter_add!(
                            st.filter, θ_cur, φ_cur, β, γ, opts.filter_capacity
                        )
                        isfinite(dropped) && (st.theta_upper = min(st.theta_upper, dropped))
                        return α
                    end
                end
            end
        end
        α *= 0.5
    end
    # restoration: reuse the regularized-Newton feasibility stage (sparse
    # Cholesky on the violation Hessian for evaluator-backed models) instead
    # of a separate dense MINRES loop.
    time() > deadline && return 0.0
    _feasibility_stage!(
        m,
        st.x,
        opts;
        max_iter=opts.feasibility_max_iter,
        margin=opts.feasibility_margin,
        stop_tol=max(10 * opts.tol, 1e-7),
        deadline=deadline,
    )
    time() > deadline && return 0.0
    θr = _filter_theta(m, st.x)
    φr = barrier_objective(m, st.x, st.mu, opts)
    if isfinite(φr) && _slacked_filter_acceptable(st.filter, θr, φr, β, γ)
        _slacked_filter_add!(st.filter, θr, φr, β, γ, opts.filter_capacity)
        return -1.0
    end
    return 0.0
end

function _newton_barrier_step!(
    m::IPMModel,
    st::IPMState,
    opts::IPMOptions,
    mode::Symbol,
    xt::Vector{Float64};
    deadline::Float64=Inf,
)
    # --- evaluate (reuse the accepted-point state from the previous step
    # when x and mu are unchanged) ---
    reuse_eval = st.eval_valid && st.eval_mu == st.mu
    if !reuse_eval
        st.f = _aug_objective(m, st.x)
        m.counter[] += 1 + length(m.relaxed_eqs) + length(m.relaxed_ineqs)
        barrier_gradient!(st.gf, m, st.x, st.mu, opts)
        _load_slacks!(m, st, opts)
    end
    dense_j = mode === :direct && !_direct_sparse_kkt(m, st, opts)
    dense_j && assemble_jacobian!(st, m)

    # switch to strict barriers once the iterate is feasible w.r.t. the
    # inequalities and bounds
    if !m.strict[]
        infeas_viol = isempty(st.cI) ? 0.0 : maximum(v -> max(v, 0.0), st.cI)
        if infeas_viol <= 0.0
            m.strict[] = true
        end
    end

    # --- residuals and KKT right-hand side ---
    if reuse_eval
        primal_inf = st.cached_primal
        dual_inf = st.cached_dual
    else
        primal_inf = max(
            isempty(st.cE) ? 0.0 : maximum(abs, st.cE),
            isempty(st.cI) ? 0.0 : maximum(v -> max(v, 0.0), st.cI),
            _set_violation(m, st.x),
        )
        fill_rhs!(st, m, st.gf)
        dual_inf = isempty(st.gf) ? 0.0 : maximum(abs, view(st.rhs, 1:st.n))
        st.cached_dual = dual_inf
        st.cached_primal = primal_inf
        st.eval_mu = st.mu
        st.eval_valid = true
    end

    # --- KKT solve ---
    ok = if mode === :direct
        if st.n + st.mE > 600 && _can_use_sparse_kkt(m, opts)
            solve_kkt_sparse!(st, m, opts) || solve_kkt_dense!(st, m, opts)
        elseif st.n + st.mE > 600 && _can_use_generic_sparse_kkt(m, opts; slacked=false)
            solve_kkt_sparse_generic!(st, m, opts) || solve_kkt_dense!(st, m, opts)
        else
            solve_kkt_dense!(st, m, opts)
        end
    else
        solve_kkt_krylov!(st, m, opts) || solve_kkt_dense!(st, m, opts)
    end
    ok || return (:fail, dual_inf, primal_inf)
    dx = _dx(st)
    dlam = _dlam(st)
    # the Krylov solve has no inertia control: a converged MINRES solution
    # of a wrong-inertia regularized system is not a merit-descent
    # direction — detect it and re-solve with the dense factorization
    if mode !== :direct
        νchk = max(1.0, maximum(abs, st.lamE; init=0.0) + maximum(abs, dlam) + 10.0)
        JEdx_chk = _jeq_prod(m, st, dx, mode; use_dense_j=dense_j)
        if _penalty_directional_derivative(st.gf, dx, st.cE, JEdx_chk, νchk) >= 0.0
            ok = solve_kkt_dense!(st, m, opts)
            ok || return (:fail, dual_inf, primal_inf)
            dx = _dx(st)
            dlam = _dlam(st)
        end
    end

    # --- backtracking line search on the exact-penalty merit ---
    α = _bound_step(st.x, dx, m, opts)
    α0 = α
    h0 = isempty(st.cE) ? 0.0 : maximum(abs, st.cE)
    # The exact-penalty weight must dominate the *next* multipliers λ + dλ,
    # not just the current ones (otherwise the Newton direction need not be
    # a merit-descent direction). However when the equality multipliers are
    # enormous (ill-scaled models) the linear penalty term multiplies the
    # second-order equality residual of any finite trial step and can pin the
    # line search to tiny steps (Maratos effect). Use a capped weight when it
    # still yields a descent directional derivative, falling back to the full
    # multiplier-based weight otherwise.
    JEdx = _jeq_prod(m, st, dx, mode; use_dense_j=dense_j)
    ν_full = max(1.0, maximum(abs, st.lamE; init=0.0) + maximum(abs, dlam) + 10.0)
    ν = min(ν_full, 1.0e3)
    dφ = _penalty_directional_derivative(st.gf, dx, st.cE, JEdx, ν)
    if dφ >= 0.0 && ν < ν_full
        ν = ν_full
        dφ = _penalty_directional_derivative(st.gf, dx, st.cE, JEdx, ν)
    end
    cache_m = m.kkt_cache
    φ0 =
        if m.jump !== nothing &&
            _can_fast_jump_merit(m, opts) &&
            cache_m isa SparseKKTCache &&
            cache_m.scratch_jm === m.jump &&
            cache_m.jac_valid &&
            cache_m.jac_x == st.x
            _jump_penalty_merit(
                m,
                st,
                st.x,
                opts,
                ν,
                st.merit_g;
                cached_gvals=cache_m.gvals,
                cached_f=m.obj_scale * st.f,
            )
        else
            penalty_merit(m, st, st.x, opts; ν=ν)
        end
    accepted = false
    # A (near) pure-dual step, or a step that preserves the equalities to
    # first order (J_E dx ≈ 0): the exact-penalty merit is flat along dx and
    # its |cE| kink makes the Armijo test reject any step that nudges cE off
    # zero by more than a rounding unit (stalling the equality-multiplier
    # update). Accept such steps directly when the merit stays finite and
    # essentially non-increasing — this still rejects steps that would cross
    # a constraint boundary (the strict barrier makes the merit infinite).
    # (the JEdx branch only applies with equality constraints present: an
    # empty equality block would make maximum(abs, []) = 0 and accept every
    # full step through the bypass)
    if maximum(abs, dx) <= 1e-8 * (1 + maximum(abs, st.x)) ||
        (!isempty(st.cE) && maximum(abs, JEdx) <= 1e-8 * (1 + maximum(abs, st.cE)))
        xt .= st.x .+ α .* dx
        φ = penalty_merit(m, st, xt, opts; ν=ν)
        if isfinite(φ) && φ <= φ0 + 1e-3 * max(abs(φ0), 1.0)
            accepted = true
        end
    end
    if !accepted && opts.line_search === :filter
        αf = _filter_backtrack!(m, st, opts, xt, dx; use_dense_j=dense_j, deadline=deadline)
        if αf == -1.0
            accepted = true
            α = 0.0
        elseif αf > 1e-14
            accepted = true
            α = αf
        end
    end
    while !accepted && α > 1e-14
        xt .= st.x .+ α .* dx
        φ = penalty_merit(m, st, xt, opts; ν=ν)
        if isfinite(φ) && φ <= φ0 + 1e-4 * α * dφ
            accepted = true
            break
        end
        if α == α0 && mode === :direct && st.mE > 0
            # the second-order correction (Uno's compute_second_order_directions):
            # only for the first (full fraction-to-boundary) rejected trial
            # whose equality residuals did not improve (the Maratos effect)
            cE_trial, _ = _slacks(m, xt)
            h_trial = isempty(cE_trial) ? 0.0 : maximum(abs, cE_trial)
            if h_trial >= h0
                # the SOC solve overwrites st.sol (the caller's dx/dlam are
                # views into it): snapshot the main solution so a failed SOC
                # leaves the Newton direction intact for the remaining
                # backtracking trials
                sol0 = copy(st.sol)
                rhs0 = copy(st.rhs)
                ok, αsoc = _barrier_soc!(
                    m, st, opts, ν, φ0, dφ, α0, dx, dlam, xt, h_trial, cE_trial
                )
                copyto!(st.rhs, rhs0)
                if ok
                    α = αsoc
                    accepted = true
                    break
                end
                st.sol .= sol0
            end
        end
        α *= 0.5
    end
    if !accepted && opts.line_search !== :filter
        # Merit line search failed: try the Wächter–Biegler filter before
        # declaring restoration failure. The filter avoids the extreme
        # curvature of the exact-penalty term when equality multipliers are
        # very large, and its own restoration phase can move the iterate back
        # into a productive basin.
        αf = _filter_backtrack!(m, st, opts, xt, dx; use_dense_j=dense_j, deadline=deadline)
        if αf == -1.0
            accepted = true
            α = 0.0
        elseif αf > 1e-14
            accepted = true
            α = αf
        end
    end
    accepted || return (:fail, dual_inf, primal_inf)
    st.x .= st.x .+ α .* dx
    st.lamE .+= α .* dlam
    # the fraction-to-boundary can round a step exactly onto a bound once
    # the (1-τ) slack falls below the FP resolution; move the bound outward
    # instead of letting the barrier Hessian see a zero slack (Ipopt's
    # AdjustVariableBounds / Uno's relax_bounds_around)
    _relax_bounds_around!(m, st.x, st.mu)
    # return residuals at the accepted point (the old point's residuals were
    # used to compute the step and must not drive convergence/μ decisions)
    dual_new, primal_new = _refresh_barrier_state!(m, st, opts)
    return (:ok, dual_new, primal_new)
end

# Second-order correction for the barrier path (the Uno SOC structure, as in
# the slacked path's _slacked_soc!): the same factorization with only the
# equality part of the right-hand side changed, r_soc = cE(x_trial) +
# α0·cE(x_current), updated as r_soc = α_soc·r_soc + cE(x_trial_soc). The
# SOC trial is accepted against the ORIGINAL predicted reduction α0·dφ; at
# most 4 SOC steps, stopping when the trial's ‖cE‖∞ exceeds 0.99 × the
# pre-SOC residual.
function _barrier_soc!(
    m::IPMModel,
    st::IPMState,
    opts::IPMOptions,
    ν::Float64,
    φ0::Float64,
    dφ::Float64,
    α0::Float64,
    dx::AbstractVector,
    dlam::AbstractVector,
    xt::AbstractVector,
    h_trial::Float64,
    cE_trial::AbstractVector,
)
    n, mE = st.n, st.mE
    rE = cE_trial .+ α0 .* st.cE
    h_old = h_trial
    cE_new = similar(cE_trial)
    for _ in 1:4
        st.rhs[(n + 1):(n + mE)] .= .-rE
        # the WB "same factorization": solve the already-assembled st.K with
        # the SOC RHS directly. NOTE: solve_kkt_dense! must NOT be used here
        # — it re-assembles the RHS from the state and would discard the SOC
        # right-hand side.
        ok = if _can_use_sparse_kkt(m, opts) && n + mE > 600
            solve_kkt_sparse!(st, m, opts) || solve_kkt_dense!(st, m, opts; keep_rhs=true)
        else
            _scaled_eigen_kkt_solve!(st, n)
        end
        ok || return false, 0.0
        dxs = _dx(st)
        dlams = _dlam(st)
        αsoc = _bound_step(st.x, dxs, m, opts)
        αsoc > 1e-14 || return false, 0.0
        xt .= st.x .+ αsoc .* dxs
        φ = penalty_merit(m, st, xt, opts; ν=ν)
        if isfinite(φ) && φ <= φ0 + 1e-4 * α0 * dφ
            dx .= dxs
            dlam .= dlams
            return true, αsoc
        end
        cE_new, _ = _slacks(m, xt)
        h_new = isempty(cE_new) ? 0.0 : maximum(abs, cE_new)
        h_new > 0.99 * h_old && return false, 0.0
        rE .= αsoc .* rE .+ cE_new
        h_old = h_new
    end
    return false, 0.0
end

# Residual/convergence/μ bookkeeping shared by the outer loops.
function _outer_update!(
    m::IPMModel,
    st::IPMState,
    opts::IPMOptions,
    iter::Int,
    t0::Float64;
    dual_inf::Union{Nothing,Float64}=nothing,
    primal_inf::Union{Nothing,Float64}=nothing,
)
    if primal_inf === nothing
        primal_inf = max(
            isempty(st.cE) ? 0.0 : maximum(abs, st.cE),
            isempty(st.cI) ? 0.0 : maximum(v -> max(v, 0.0), st.cI),
            _set_violation(m, st.x),
        )
    end
    if dual_inf === nothing
        rstat = copy(st.gf)
        _jteq_λ!(rstat, m, st.x, st.lamE)
        dual_inf = isempty(rstat) ? 0.0 : maximum(abs, rstat)
    end
    scale = max(1.0, isempty(st.gf) ? 0.0 : maximum(abs, st.gf))
    if st.mu <= 1e-9 && primal_inf <= opts.tol && dual_inf <= max(100 * opts.tol, 1e-4)
        return (:converged, dual_inf, primal_inf)
    end
    if st.mu <= opts.mu_min && primal_inf <= opts.tol && dual_inf <= opts.tol * scale
        return (:converged, dual_inf, primal_inf)
    end
    # μ update (quality-function rule) with a stagnation escape: when the
    # barrier KKT error is not improving and the iterate is (nearly)
    # feasible, force the linear μ decrease instead of waiting — the
    # endgame plateaus otherwise pin μ and stall the multiplier updates.
    # NOTE: unlike the slacked path, the stationarity is NOT scaled by the
    # multiplier 1-norm here — the condensed barrier keeps its inequality
    # and bound duals implicit (μ/s, μ/(x - xb)) and the implied-dual norm
    # is unreliable at the deep μ, so the WB residual scalings
    # (residual_scaling_threshold = 100) do not carry over to this path.
    E_mu = max(dual_inf, primal_inf)
    stagnant = st.last_E <= 1.1 * E_mu
    st.last_E = E_mu
    if E_mu <= opts.theta_mu * st.mu ||
        E_mu <= 1e-3 ||
        primal_inf <= 100 * opts.tol ||
        (stagnant && primal_inf <= 1e-3)
        if E_mu <= opts.theta_mu * st.mu
            mu_next = st.mu^opts.mu_superlinear_decrease_power
            # a barrier parameter >= 1 would not decrease under the
            # superlinear power update; fall back to the linear factor so
            # the barrier schedule still reaches mu_min
            mu_next < st.mu || (mu_next = opts.mu_linear_decrease_factor * st.mu)
            st.mu = max(opts.mu_min, mu_next)
        else
            st.mu = max(opts.mu_min, opts.mu_linear_decrease_factor * st.mu)
        end
    end
    opts.verbose && println(
        "iter $iter: mu = $(st.mu), primal_inf = $primal_inf, dual = $dual_inf, f = $(st.f)",
    )
    if time() - t0 > opts.max_time
        return (:time_limit, dual_inf, primal_inf)
    end
    return (:continue, dual_inf, primal_inf)
end

# Sub-model for a custom inner optimizer: the (always smoothly extended)
# barrier objective, the enforced equality constraints and the bounds.
function _barrier_submodel(m::IPMModel, opts::IPMOptions, mu_ref::Base.RefValue{Float64})
    sub = Model(x -> barrier_objective_ext(m, x, mu_ref[], opts))
    addvar!(sub, m.xl, m.xu)
    for c in m.nleqs
        add_eq_constraint!(sub, c)
    end
    if m.linAeq !== nothing
        add_linear_constraint!(sub, m.linAeq, EqualTo(m.linbeq))
    end
    return sub
end

# Outer μ loop with a custom inner optimizer for the barrier subproblems.
# Inner-optimizer statuses that mean "no usable point was produced"; any
# other status (including iteration limits) is treated as a usable point
# whose quality is then verified by the primal-feasibility checks.
const _INNER_FAILED_STATUSES = (
    :diverged,
    :infeasible,
    :Diverging_Iterates,
    :Infeasible_Problem_Detected,
    :Invalid_Number_Detected,
    :Search_Direction_Becomes_Too_Small,
    :Not_Enough_Degrees_Of_Freedom,
    :Infeasible_Interior_Point,
    :Unrecoverable_Exception,
    :not_strictly_feasible,
    "Diverging_Iterates",
    "Infeasible_Problem_Detected",
    "Invalid_Number_Detected",
    "Search_Direction_Becomes_Too_Small",
    "Not_Enough_Degrees_Of_Freedom",
    "Infeasible_Interior_Point",
    "Unrecoverable_Exception",
)

# Extract a status code from results returned by different NonconvexCore
# optimizers. GenericResult (e.g. MMA) exposes `maxiter_reached` and
# `convstate`, PercivalResult wraps its native stats in `result`, while Ipopt
# and Uno expose `status` directly.
function _inner_result_status(r)
    if hasproperty(r, :status)
        return getproperty(r, :status)
    elseif hasproperty(r, :maxiter_reached)
        return getproperty(r, :maxiter_reached) ? :max_iter : :converged
    elseif hasproperty(r, :result) && hasproperty(getproperty(r, :result), :status)
        return getproperty(getproperty(r, :result), :status)
    end
    return :unknown
end

# Outer μ loop with the built-in first-order (extended-barrier) inner solver.
function _ipm_solve_inner_first_order!(m::IPMModel, opts::IPMOptions, x0::Vector{Float64})
    _reset_function_scaling!(m)
    _reset_bounds!(m)
    m.strict[] = false
    t0 = time()
    x = _init_x!(copy(x0), m, opts)
    for (k, (c, set, em)) in enumerate(m.setcons)
        barrier_strictly_feasible(c, set, x) || throw(
            ArgumentError(
                "initial point is not strictly feasible for set constraint $k " *
                "($(typeof(set))); IPMAlg requires a strictly feasible start for PSD constraints",
            ),
        )
    end
    n_eq_nl = length(m.nleqs)
    n_eq_lin_real = m.linAeq === nothing ? 0 : n_eq_lin(m) - count(m.fixed_bounds)
    (n_eq_nl == 0 && n_eq_lin_real == 0) || throw(
        ArgumentError(
            "FirstOrderInnerAlg supports models without equality constraints " *
            "(fixed bounds are allowed); use another inner optimizer such as " *
            "PercivalAlg() or IpoptAlg() for equality-constrained models",
        ),
    )
    inner_opts = if opts.inner_options === nothing
        FirstOrderInnerOptions()
    elseif opts.inner_options isa FirstOrderInnerOptions
        opts.inner_options
    else
        throw(
            ArgumentError(
                "inner_options must be FirstOrderInnerOptions() when " *
                "inner = FirstOrderInnerAlg()",
            ),
        )
    end
    feasibility_state = _FirstOrderInnerState()
    if !_strictly_feasible_zone(m, x)
        opts.verbose && println("feasibility stage: restoring feasibility")
        _first_order_feasibility_stage!(m, x, opts, inner_opts, feasibility_state, t0)
    end
    mu = opts.primal_mu_init
    st = IPMState(m, x, mu)
    fo_state = feasibility_state
    _first_order_clear!(fo_state)
    for iter in 1:opts.max_iter
        if time() - t0 > opts.max_time
            return _final_result(
                m, st, :time_limit, iter, opts; compute_projected_dual=false
            )
        end
        r = _first_order_inner_solve!(m, opts, st.x, st.mu, inner_opts, fo_state, t0)
        copyto!(st.x, r.minimizer)
        st.lamE .= 0.0
        if isfinite(r.raw_objective)
            st.f = r.raw_objective
        else
            st.f = _aug_objective(m, st.x)
            m.counter[] += 1 + length(m.relaxed_eqs) + length(m.relaxed_ineqs)
        end
        if r.gradient !== nothing
            copyto!(st.gf, r.gradient)
        else
            barrier_gradient!(st.gf, m, st.x, st.mu, opts)
            m.counter[] += 1
        end
        _load_slacks!(m, st, opts)
        if st.mu <= opts.mu_min &&
            st.mu <= 1e-9 &&
            !(r.status in _INNER_FAILED_STATUSES) &&
            isfinite(r.minimum)
            primal_inf = max(
                isempty(st.cE) ? 0.0 : maximum(abs, st.cE),
                isempty(st.cI) ? 0.0 : maximum(v -> max(v, 0.0), st.cI),
                _set_violation(m, st.x),
            )
            primal_inf <= opts.tol && return _final_result(
                m, st, :converged, iter, opts; compute_projected_dual=false
            )
        end
        status, _, _ = _outer_update!(m, st, opts, iter, t0)
        status === :continue ||
            return _final_result(m, st, status, iter, opts; compute_projected_dual=false)
    end
    return _final_result(
        m, st, :max_iter, opts.max_iter, opts; compute_projected_dual=false
    )
end

function _ipm_solve_inner!(m::IPMModel, opts::IPMOptions, x0::Vector{Float64})
    _reset_function_scaling!(m)
    _reset_bounds!(m)
    m.strict[] = false
    t0 = time()
    x = _init_x!(copy(x0), m, opts)
    for (k, (c, set, em)) in enumerate(m.setcons)
        barrier_strictly_feasible(c, set, x) || throw(
            ArgumentError(
                "initial point is not strictly feasible for set constraint $k " *
                "($(typeof(set))); IPMAlg requires a strictly feasible start for PSD constraints",
            ),
        )
    end
    # feasibility stage for infeasible starts
    if !_strictly_feasible_zone(m, x)
        opts.verbose && println("feasibility stage: restoring feasibility")
        _feasibility_stage!(m, x, opts; deadline=t0 + opts.max_time)
    end
    mu = opts.primal_mu_init
    st = IPMState(m, x, mu)
    mu_ref = Ref(st.mu)
    sub = _barrier_submodel(m, opts, mu_ref)
    for iter in 1:opts.max_iter
        if time() - t0 > opts.max_time
            return _final_result(m, st, :time_limit, iter, opts)
        end
        # solve the barrier problem at st.mu with the inner optimizer
        mu_ref[] = st.mu
        r = if opts.inner_options === nothing
            NonconvexCore.optimize(sub, opts.inner, st.x)
        else
            NonconvexCore.optimize(sub, opts.inner, st.x; options=opts.inner_options)
        end
        copyto!(st.x, r.minimizer)
        st.lamE .= 0.0
        # residuals
        st.f = _aug_objective(m, st.x)
        m.counter[] += 1 + length(m.relaxed_eqs) + length(m.relaxed_ineqs)
        barrier_gradient!(st.gf, m, st.x, st.mu, opts)
        _load_slacks!(m, st, opts)
        # Practical convergence of the inner-optimizer path: the barrier
        # subproblem solved at mu <= mu_min is O(mu_min)-close to the
        # original solution, and its dual residual (lambda = mu/s) cannot
        # be verified numerically in the endgame (the extended barrier
        # used by the inner optimizer has a kink at the epsilon transition,
        # and resolving s ~ mu near the active boundary is below the inner
        # solver's working precision). Trust the inner optimizer's own
        # success when the returned point is primal-feasible.
        if st.mu <= opts.mu_min &&
            st.mu <= 1e-9 &&
            !(_inner_result_status(r) in _INNER_FAILED_STATUSES) &&
            isfinite(r.minimum)
            primal_inf = max(
                isempty(st.cE) ? 0.0 : maximum(abs, st.cE),
                isempty(st.cI) ? 0.0 : maximum(v -> max(v, 0.0), st.cI),
                _set_violation(m, st.x),
            )
            primal_inf <= opts.tol && return _final_result(m, st, :converged, iter, opts)
        end
        status, _, _ = _outer_update!(m, st, opts, iter, t0)
        status === :continue || return _final_result(m, st, status, iter, opts)
    end
    return _final_result(m, st, :max_iter, opts.max_iter, opts)
end

# Strict-feasibility test for the scalar parts of the model (the same
# threshold the barrier uses to switch from its smooth extension to the
# strict barriers): every inequality below -ε and every finite bound at a
# distance above ε.
function _strictly_feasible_zone(m::IPMModel, x::AbstractVector; slacked::Bool=false)
    ε = 1e-6
    for (k, c) in enumerate(m.nlineqs)
        slacked && !m.nlineq_barrier[k] && continue
        for ci in _vec(c(x))
            ci <= -ε || return false
        end
    end
    if m.linAineq !== nothing
        v = m.linAineq * x .- m.linbineq
        for (i, ci) in enumerate(v)
            slacked && !m.lin_ineq_barrier[i] && continue
            ci <= -ε || return false
        end
    end
    @inbounds for i in 1:m.n
        m.fixed_bounds[i] && continue
        isfinite(m.xl[i]) && (x[i] - m.xl[i] <= ε) && return false
        isfinite(m.xu[i]) && (m.xu[i] - x[i] <= ε) && return false
    end
    for c in m.nleqs
        for ci in _vec(c(x))
            abs(ci) <= ε || return false
        end
    end
    if m.linAeq !== nothing
        maximum(abs, m.linAeq * x .- m.linbeq; init=0.0) <= ε || return false
    end
    return true
end

# C¹ measure of the constraint violation at x: ½Σ max(c_I + ε, 0)² + ½Σ c_E²
# + ½Σ bound-violation² (c_I in violation form, feasible ⇔ c_I ≤ 0). The
# margin ε = 1e-2 keeps the landing point well inside the strict-barrier
# zone: the barrier's initial multiplier μ/s (≈ μ/ε) stays moderate, so the
# first barrier iterations are not pinned to the boundary (a landing
# exactly on the boundary degenerates the barrier Hessian and stalls the
# solver).
function _violation_objective(
    m::IPMModel,
    x::AbstractVector;
    ε::Float64=1e-2,
    slacked::Bool=false,
    buf::Union{Nothing,AbstractVector}=nothing,
)
    v = 0.0
    if m.jump !== nothing
        jm = m.jump
        nji, nje = m.n_jump_ineq, m.n_jump_eq
        need_jump_ineq = nji > 0 && !(slacked && !m.nlineq_barrier[1])
        need_jump_eq = nje > 0
        if need_jump_ineq || need_jump_eq
            g = if (buf !== nothing && length(buf) >= nji + nje)
                buf
            else
                zeros(Float64, nji + nje)
            end
            NonconvexCore.jump_constraint_values!(jm, g, x)
            if need_jump_ineq
                @inbounds for i in 1:nji
                    t = g[i] + ε
                    t > 0 && (v += t * t / 2)
                end
            end
            if need_jump_eq
                @inbounds for i in 1:nje
                    t = g[nji + i]
                    v += t * t / 2
                end
            end
        end
        for (k, c) in enumerate(m.nlineqs)
            (nji > 0 ? k > 1 : true) || continue
            slacked && !m.nlineq_barrier[k] && continue
            for ci in _vec(c(x))
                ci + ε > 0 && (v += (ci + ε)^2 / 2)
            end
        end
    else
        for (k, c) in enumerate(m.nlineqs)
            slacked && !m.nlineq_barrier[k] && continue
            for ci in _vec(c(x))
                ci + ε > 0 && (v += (ci + ε)^2 / 2)
            end
        end
    end
    if m.linAineq !== nothing
        vlin = m.linAineq * x .- m.linbineq
        for (i, ci) in enumerate(vlin)
            slacked && !m.lin_ineq_barrier[i] && continue
            ci + ε > 0 && (v += (ci + ε)^2 / 2)
        end
    end
    if m.jump !== nothing
        nji, nje = m.n_jump_ineq, m.n_jump_eq
        for (k, c) in enumerate(m.nleqs)
            (nje > 0 ? k > 1 : true) || continue
            v += sum(abs2, _vec(c(x))) / 2
        end
    else
        for c in m.nleqs
            v += sum(abs2, _vec(c(x))) / 2
        end
    end
    if m.linAeq !== nothing
        v += sum(abs2, m.linAeq * x .- m.linbeq) / 2
    end
    @inbounds for i in 1:m.n
        m.fixed_bounds[i] && continue # pinned by the equality rows above
        if isfinite(m.xl[i]) && x[i] < m.xl[i] + ε
            v += (m.xl[i] + ε - x[i])^2 / 2
        end
        if isfinite(m.xu[i]) && x[i] > m.xu[i] - ε
            v += (x[i] - (m.xu[i] - ε))^2 / 2
        end
    end
    return v
end

# Regularized Hessian operator of the violation objective (for MINRES):
# (H + δI)u with H·u from AD Hessian-vector products.
mutable struct ViolationHessianOp
    f::Any
    x::Vector{Float64}
    δ::Float64
    n::Int
    w::Float64
    ε::Float64
    prox::Float64
    slacked::Bool
end
function ViolationHessianOp(
    f,
    x::Vector{Float64},
    δ::Float64,
    n::Int;
    w::Float64=0.0,
    ε::Float64=1e-2,
    prox::Float64=0.0,
    slacked::Bool=false,
)
    return ViolationHessianOp(f, x, δ, n, w, ε, prox, slacked)
end
Base.size(op::ViolationHessianOp) = (op.n, op.n)
Base.size(op::ViolationHessianOp, d::Int) = size(op)[d]
Base.eltype(::ViolationHessianOp) = Float64
function LinearAlgebra.mul!(y, op::ViolationHessianOp, u)
    fill!(y, 0.0)
    if op.f isa IPMModel
        # JuMP-converted model: the violation Hessian product comes from the
        # evaluator (the closure over the evaluator cannot be AD-traced)
        _jump_violation_hessprod!(
            y, op.f, op.x, u; w=op.w, ε=op.ε, prox=op.prox, slacked=op.slacked
        )
    else
        hvp!(y, op.f, op.x, u)
    end
    y .+= op.δ .* u
    return y
end

# Raw maximum constraint/bound/set violation (unscaled), used for
# restoration exit criteria and result diagnostics.
function _raw_violation_max(m::IPMModel, x::AbstractVector)
    cE = zeros(mE(m))
    cI = zeros(mI(m))
    eval_nonlinear_cons!(cE, cI, m, x)
    eval_linear_cons!(cE, cI, m, x)
    bviol = 0.0
    @inbounds for i in 1:m.n
        m.fixed_bounds[i] && continue
        isfinite(m.xl[i]) && (bviol = max(bviol, m.xl[i] - x[i]))
        isfinite(m.xu[i]) && (bviol = max(bviol, x[i] - m.xu[i]))
    end
    return max(
        isempty(cE) ? 0.0 : maximum(abs, cE),
        isempty(cI) ? 0.0 : maximum(v -> max(v, 0.0), cI),
        max(bviol, 0.0),
        _set_violation(m, x),
    )
end

# Feasibility stage: run before the barrier iterations when the initial
# point violates the inequalities, bounds or equalities. Minimizes the
# constraint violation with a regularized Newton method (MINRES on H + δI,
# Armijo backtracking on the violation objective) until the violation is
# within the solver tolerance, or gives up after `feasibility_max_iter`
# iterations (the C¹-extended barrier then continues from wherever the
# stage left off).
function _feasibility_stage!(
    m::IPMModel,
    x::Vector{Float64},
    opts::IPMOptions;
    slacked::Bool=false,
    max_iter::Int=opts.feasibility_max_iter,
    x_ref::Union{Nothing,AbstractVector}=nothing,
    prox::Float64=0.0,
    objective_weight::Union{Nothing,Float64}=nothing,
    margin::Union{Nothing,Float64}=nothing,
    stop_tol::Union{Nothing,Float64}=nothing,
    deadline::Float64=Inf,
)
    max_iter > 0 || return nothing
    _strictly_feasible_zone(m, x) && stop_tol === nothing && return nothing
    # a weak objective pull on the violation minimization: the pure
    # violation measure can land in a poor feasible basin (the stage IS the
    # basin-chooser for infeasible starts); the weight is small enough to
    # leave the feasibility dynamics intact. For the slacked path the
    # original inequalities are absorbed by slacks, so only the constraint
    # residuals matter and the margin must not bias active constraints.
    wstage = if objective_weight === nothing
        (
        if slacked
            opts.slacked_feasibility_objective_weight
        else
            opts.feasibility_objective_weight
        end
    )
    else
        objective_weight
    end
    ε = if margin === nothing
        (slacked ? opts.slacked_feasibility_margin : opts.feasibility_margin)
    else
        margin
    end
    stage_cons_buf =
        m.jump === nothing ? nothing : zeros(Float64, m.n_jump_ineq + m.n_jump_eq)
    fθ = z -> _violation_objective(m, z; ε=ε, buf=stage_cons_buf)
    fθ_last = Ref{Float64}(0.0)
    f! =
        z -> begin
            objval = if m.obj === nothing
                0.0
            elseif m.jump !== nothing && m.jump_obj
                m.jump.objective_sign * NonconvexCore.jump_objective_value(m.jump, z)
            else
                m.obj(z)::Real
            end
            fθval = fθ(z)
            fθval isa Float64 && (fθ_last[] = fθval)
            val = fθval + wstage * m.obj_scale * objval
            if x_ref !== nothing && prox != 0.0
                val += 0.5 * prox * sum(abs2, z .- x_ref)
            end
            val
        end
    xt = similar(x)
    g = similar(x)
    dx = similar(x)
    restarts = 0
    # Levenberg-Marquardt regularization carried across sparse Newton steps:
    # the violation Hessian is indefinite near infeasible starts (nonzero
    # constraint multipliers), so start from the previous successful shift
    # (scaled down one order) and escalate until the sparse Cholesky succeeds
    # instead of falling back to a costly MINRES solve.
    δ_sparse = 1e-10
    stage_work = (m.jump !== nothing && m.n > 512) ? _StageSparseWorkspace(m) : nothing
    stage_chol = nothing
    stage_chol_ptr = nothing
    stage_chol_row = nothing
    φ_current = NaN
    for iter in 1:max_iter
        time() > deadline && return nothing
        m.counter[] += 1 + length(m.nlineqs) + length(m.nleqs)
        Hs_pre = nothing
        if m.jump !== nothing && m.n > 512
            Hs_pre = _jump_stage_gradient_hessian_sparse!(
                g, m, x, wstage; ε=ε, x_ref=x_ref, prox=prox, work=stage_work
            )
        elseif m.jump !== nothing
            _jump_stage_gradient!(g, m, x, wstage; ε=ε, x_ref=x_ref, prox=prox)
        else
            _, gr = value_gradient(f!, x)
            gr === nothing && return nothing
            copyto!(g, gr)
        end
        # regularized Newton direction: (H + δI) dx = -g
        δ = 1e-10
        solved = false
        # Large JuMP-converted models: sparse regularized Cholesky on the
        # evaluator's sparse violation Hessian. Escalate the shift until the
        # factorization is positive definite; the inner refinement is handled
        # by CHOLMOD directly.
        if m.jump !== nothing && m.n > 512
            Hs = Hs_pre
            δ = δ_sparse
            for retry in 1:30
                okd = try
                    same_pattern =
                        stage_chol !== nothing &&
                        stage_chol_ptr === Hs.colptr &&
                        stage_chol_row === Hs.rowval
                    F = if same_pattern
                        Ftry = cholesky!(stage_chol, Symmetric(Hs); shift=δ, check=false)
                        issuccess(Ftry) || throw(LinearAlgebra.PosDefException(1))
                        Ftry
                    else
                        Fnew = cholesky(Symmetric(Hs); shift=δ, check=false)
                        issuccess(Fnew) || throw(LinearAlgebra.PosDefException(1))
                        stage_chol = Fnew
                        stage_chol_ptr = Hs.colptr
                        stage_chol_row = Hs.rowval
                        Fnew
                    end
                    ldiv!(dx, F, .-g)
                    true
                catch
                    false
                end
                if okd
                    δ_sparse = max(1e-10, δ * 1e-2)
                    solved = true
                    break
                end
                δ *= 100.0
            end
        end
        if m.jump !== nothing && m.n <= 512
            Hd = _jump_violation_hessian!(
                Matrix{Float64}(undef, m.n, m.n), m, x, wstage; ε=ε, prox=prox
            )
            for retry in 1:7
                okd = try
                    F = cholesky!(Symmetric(Hd) + δ * I)
                    ldiv!(dx, F, .-g)
                    true
                catch
                    false
                end
                if okd
                    solved = true
                    break
                end
                δ *= 100.0
            end
        end
        if !solved
            # JuMP-converted models keep the evaluator-based product in every
            # retry — AD cannot trace through the MOI evaluator, so the retry
            # loop must not fall back to the closure operator for them.
            for _ in 1:7
                op = if m.jump !== nothing
                    ViolationHessianOp(m, x, δ, m.n; w=wstage, ε=ε, prox=prox)
                else
                    ViolationHessianOp(f!, x, δ, m.n)
                end
                sol, stats = Krylov.minres(
                    op, .-g; rtol=1e-8, atol=1e-12, itmax=max(4 * m.n, 200), verbose=0
                )
                if stats.solved
                    copyto!(dx, sol)
                    solved = true
                    break
                end
                δ *= 100.0
            end
        end
        solved || return nothing
        # Armijo backtracking on the violation objective
        φ0 = isfinite(φ_current) ? φ_current : f!(x)
        α = 1.0
        dφ = dot(g, dx)
        accepted = false
        φ = NaN
        while α > 1e-14
            xt .= x .+ α .* dx
            φ = f!(xt)
            m.counter[] += 1 + length(m.nlineqs) + length(m.nleqs)
            if φ <= φ0 + 1e-4 * α * dφ
                accepted = true
                break
            end
            α *= 0.5
        end
        if !accepted
            # Stationary point of the violation measure (e.g. a symmetric
            # saddle of a flat start) with residual violation: break the
            # symmetry with a deterministic perturbation and keep going.
            restarts += 1
            restarts > 5 && return nothing
            @inbounds for i in 1:m.n
                x[i] += 1e-3 * (1 + abs(x[i])) * sin(1.7 * i + 2.3 * restarts)
            end
            φ_current = NaN
            continue
        end
        x .+= α .* dx
        φ_current = φ
        # all margins (1e-2) met: the JuMP-converted models use the dense
        # stage solve and stop at 1e-6 (deep enough for the 1e-6 strict
        # zone, and the empirically stable setting for their barrier
        # trajectories); the generic AD-traced stage keeps the tighter
        # 1e-12 polish of the historical behavior. The fixed-variable pins
        # are exact equalities (no margin): a loose stop leaves them off
        # the pin by ~1e-3, which the barrier cannot recover from.
        if stop_tol !== nothing
            viol = _raw_violation_max(m, x)
            viol <= stop_tol && return nothing
        else
            # JuMP-converted models keep the 1e-6 stage polish; the linear
            # equality/pin residual can plateau just above the old 1e-8
            # threshold (around 3e-8 on case118), so allow up to max(tol,
            # 1e-7) there. Generic AD-traced models keep their tighter polish.
            if m.jump !== nothing
                stage_tol = max(100 * opts.tol, 1e-6)
                lin_tol = max(opts.tol, 1e-7)
            else
                stage_tol = 1e-12
                lin_tol = 1e-8
            end
            if fθ_last[] <= stage_tol &&
                (m.linAeq === nothing || maximum(abs, m.linAeq * x .- m.linbeq) <= lin_tol)
                return nothing
            end
        end
    end
    return nothing
end

# Least-squares multiplier initialization for the barrier path (the WB
# EQPSolver::compute_least_squares_multipliers analog): the equality
# multipliers minimizing ‖g + J_E'λ‖², g = the barrier gradient at the
# initial point, solved through the augmented system [I, J_E'; J_E, -δ]
# with the dual regularization δ = 1e-8 when n < mE. Accepted only when
# ‖λ‖∞ ≤ 1e3 (least_square_multiplier_max_norm); otherwise the zero init
# is kept (the same reject rule as the slacked path's LSQ).
function _lsq_equality_multipliers!(st::IPMState, m::IPMModel, opts::IPMOptions)
    st.mE == 0 && return st
    st.n + st.mE > 2500 && return st
    assemble_jacobian!(st, m)
    barrier_gradient!(st.gf, m, st.x, st.mu, opts)
    λ = try
        _lsq_augmented_solve(st.J, st.gf, st.n < st.mE ? _LSQ_DUAL_REG : 0.0)
    catch err
        if err isa LinearAlgebra.SingularException
            _lsq_augmented_solve(st.J, st.gf, _LSQ_DUAL_REG)
        else
            rethrow()
        end
    end
    isfinite(maximum(abs, λ; init=0.0)) || return st
    maximum(abs, λ; init=0.0) <= _LSQ_MAX_NORM || return st
    copyto!(st.lamE, λ)
    return st
end

function _ipm_solve!(
    m::IPMModel,
    opts::IPMOptions;
    x0::Vector{Float64}=m.x0,
    skip_feasibility::Bool=false,
    max_time_budget::Float64=opts.max_time,
)
    _reset_function_scaling!(m)
    _reset_bounds!(m)
    m.strict[] = false
    n = m.n
    mode = _solver_mode(m, opts)
    if mode === :direct
        for em in vcat(m.nleq_modes, m.nlineq_modes, Symbol[s[3] for s in m.setcons])
            em === :dense || throw(
                ArgumentError(
                    "linear_solver = :direct requires all constraints to be " *
                    "dense; found mode :$(em). Use linear_solver = :krylov or :auto.",
                ),
            )
        end
    end
    t0 = time()

    # Initial point
    x = _init_x!(copy(x0), m, opts)
    for (k, (c, set, em)) in enumerate(m.setcons)
        barrier_strictly_feasible(c, set, x) || throw(
            ArgumentError(
                "initial point is not strictly feasible for set constraint $k " *
                "($(typeof(set))); IPMAlg requires a strictly feasible start for PSD constraints",
            ),
        )
    end
    # feasibility stage for infeasible starts (inequalities/bounds/equalities)
    if !skip_feasibility && !_strictly_feasible_zone(m, x)
        opts.verbose && println("feasibility stage: restoring feasibility")
        _feasibility_stage!(m, x, opts; deadline=t0 + max_time_budget)
    end
    st = IPMState(m, x, opts.primal_mu_init)
    _lsq_equality_multipliers!(st, m, opts)
    # Wächter–Biegler filter state (also used as a fallback when the merit
    # line search fails): empty history and an infeasibility ceiling
    # (IPOPT/slacked convention), raised if the initial violation is larger.
    θ0 = _filter_theta(m, x)
    st.theta_upper = max(opts.filter_upper_bound, opts.filter_upper_bound_factor * θ0)
    empty!(st.filter)
    xt = similar(x)
    nstall = 0
    fhist = fill(Inf, 5)

    for iter in 1:opts.max_iter
        if time() - t0 > max_time_budget
            return _final_result(m, st, :time_limit, iter, opts)
        end
        # inner Newton: solve the barrier problem at st.mu
        kkt_inf = Inf
        primal_inf = Inf
        status = :fail
        stagnant = 0
        prev_f = st.f
        inner_stalled = false
        for _ in 1:opts.inner_max_iter
            if time() - t0 > max_time_budget
                return _final_result(m, st, :time_limit, iter, opts)
            end
            status, kkt_inf, primal_inf = _newton_barrier_step!(
                m, st, opts, mode, xt; deadline=t0 + max_time_budget
            )
            status === :ok || break
            kkt_inf <= opts.theta_mu * st.mu && break # barrier problem solved
            # stall detection on the objective progress: near the boundary
            # the fraction-to-boundary can cap every step without improving
            # the KKT error, but as long as the objective is still moving
            # the crawl is making progress — break only when the objective
            # has genuinely frozen, and let the outer μ update (and the
            # practical-convergence check) act instead of crawling
            stagnant = abs(st.f - prev_f) <= 1e-10 * max(abs(st.f), 1.0) ? stagnant + 1 : 0
            prev_f = st.f
            if stagnant >= 5
                inner_stalled = true
                break
            end
        end
        if status !== :ok
            return if time() - t0 > max_time_budget
                _final_result(m, st, :time_limit, iter, opts)
            else
                _final_result(m, st, :diverged, iter, opts)
            end
        end
        # practical convergence when the inner Newton stalls
        if primal_inf <= opts.tol && kkt_inf <= max(100 * opts.tol, 1e-4) && st.mu <= 1e-9
            return _final_result(m, st, :converged, iter, opts)
        end
        ostatus, dual_inf, primal_inf = _outer_update!(
            m, st, opts, iter, t0; dual_inf=kkt_inf, primal_inf=primal_inf
        )
        ostatus === :continue || return _final_result(m, st, ostatus, iter, opts)
        # practical convergence once the barrier has essentially vanished:
        # when the inner Newton has genuinely stalled (frozen objective) at
        # a feasible, stationarity-close point, the primal barrier cannot
        # always polish the residual below the absolute threshold near
        # active constraints (the fraction-to-the-boundary caps the Newton
        # steps) — accept the point instead of crawling. The stall gate
        # keeps this from firing early on well-behaved problems.
        if inner_stalled && st.mu <= 1e-5
            scale = max(1.0, isempty(st.gf) ? 0.0 : maximum(abs, st.gf))
            if primal_inf <= opts.tol && dual_inf <= max(opts.tol * scale, 1e-4)
                return _final_result(m, st, :converged, iter, opts)
            end
        end
        # global stall: at the terminal barrier, the inner Newton stalls AND
        # the objective has stopped improving over the last few outer
        # iterations (a slowly-crawling state with a still-decreasing f is
        # NOT stalled — the μ → 0 relaxation keeps moving it) — then stop
        # and let _final_result apply the practical-convergence upgrade
        if inner_stalled
            nstall += 1
        else
            nstall = 0
        end
        fhist[iter % 5 + 1] = st.f
        fwindow = abs(st.f - fhist[(iter + 1) % 5 + 1]) <= 1e-8 * max(abs(st.f), 1.0)
        if st.mu <= opts.mu_min && nstall >= 3 && fwindow
            return _final_result(m, st, :max_iter, iter, opts)
        end
    end
    return _final_result(m, st, :max_iter, opts.max_iter, opts)
end

# Objective gradient only (no barrier or multiplier terms).
function _objective_gradient(m::IPMModel, x::AbstractVector, g::AbstractVector)
    if m.jump !== nothing && m.jump_obj
        NonconvexCore.jump_objective_gradient!(m.jump, g, x)
        m.obj_scale != 1.0 && (g .*= m.obj_scale)
        # the evaluator objective excludes the relaxed-constraint penalties
        for c in m.relaxed_eqs
            jtprod!(g, c, x, m.obj_scale .* m.rho .* c(x))
        end
        for c in m.relaxed_ineqs
            v = c(x)
            jtprod!(g, c, x, m.obj_scale .* m.rho .* max.(v, 0.0))
        end
    else
        _, go = value_gradient(_aug_obj_closure(m), x)
        go === nothing ? fill!(g, 0.0) : copyto!(g, go)
    end
    return g
end

# Full constraint Jacobian (all equality and inequality rows), dense.
# The full constraint Jacobian in the row order [inequality rows;
# equality rows] — the order the NNLS stationarity test expects (the
# inequality multipliers carry the λ ≥ 0 sign constraint).
function _full_jacobian(m::IPMModel, x::AbstractVector)
    nji, nje = m.jump === nothing ? (0, 0) : (m.n_jump_ineq, m.n_jump_eq)
    rows = Matrix{Float64}[]
    Jj = (nji + nje > 0) ? Matrix(NonconvexCore.jump_jacobian(m.jump, x)) : nothing
    if Jj !== nothing && nji > 0
        push!(rows, Jj[1:m.jump.nineq, :])
    end
    for c in m.nlineqs[(nji > 0 ? 2 : 1):end]
        _, J = value_jacobian(c, x)
        push!(rows, Matrix(J))
    end
    m.linAineq !== nothing && push!(rows, Matrix(m.linAineq))
    if Jj !== nothing && nje > 0
        push!(rows, Jj[(m.jump.nineq + 1):end, :])
    end
    for c in m.nleqs[(nje > 0 ? 2 : 1):end]
        _, J = value_jacobian(c, x)
        push!(rows, Matrix(J))
    end
    m.linAeq !== nothing && push!(rows, Matrix(m.linAeq))
    isempty(rows) && return zeros(0, m.n)
    return reduce(vcat, rows)
end

# Projected stationarity residual: min_λ ‖∇f + P'λ‖∞ with P = [J; E_a],
# the constraint Jacobian plus the near-active bound rows, subject to
# λ ≥ 0 on the inequality and bound rows (the equality multipliers are
# free). The nonnegative-least-squares residual is the correct testable
# quantity: an unconstrained projection is vacuous when rank(J) = n (every
# objective gradient is then representable, signs aside), and the sign
# constraints are exactly what distinguishes a KKT point from an arbitrary
# feasible point.
# Sparse full constraint Jacobian in the layout [inequalities; equalities]
# matching _full_jacobian (used by the projected-stationarity certificate).
function _full_jacobian_sparse(m::IPMModel, x::AbstractVector)
    nji, nje = m.jump === nothing ? (0, 0) : (m.n_jump_ineq, m.n_jump_eq)
    parts = SparseMatrixCSC{Float64,Int}[]
    Jj = m.jump === nothing ? nothing : NonconvexCore.jump_jacobian(m.jump, x)
    if Jj !== nothing && nji > 0
        push!(parts, Jj[1:m.jump.nineq, :])
    end
    for c in m.nlineqs[(nji > 0 ? 2 : 1):end]
        _, J = value_jacobian(c, x)
        push!(parts, sparse(J))
    end
    m.linAineq !== nothing && push!(parts, m.linAineq)
    if Jj !== nothing && nje > 0
        push!(parts, Jj[(m.jump.nineq + 1):(m.jump.nineq + m.jump.neq), :])
    end
    for c in m.nleqs[(nje > 0 ? 2 : 1):end]
        _, J = value_jacobian(c, x)
        push!(parts, sparse(J))
    end
    m.linAeq !== nothing && push!(parts, m.linAeq)
    isempty(parts) && return spzeros(0, m.n)
    return reduce(vcat, parts)
end

# Projected stationarity residual: min_λ ‖∇f + P'λ‖∞ with P = [J; E_a],
# the constraint Jacobian plus the near-active bound rows, subject to
# λ ≥ 0 on the inequality and bound rows (the equality multipliers are
# free). The nonnegative-least-squares residual is the correct testable
# quantity: an unconstrained projection is vacuous when rank(J) = n (every
# objective gradient is then representable, signs aside), and the sign
# constraints are exactly what distinguishes a KKT point from an arbitrary
# feasible point. Sparse assembly avoids dense N×N normal equations on the
# large OPF cases.
function _projected_dual(m::IPMModel, x::AbstractVector, r::AbstractVector)
    J = _full_jacobian_sparse(m, x)
    nineq = mI(m)
    cE = zeros(mE(m))
    cI = zeros(mI(m))
    eval_nonlinear_cons!(cE, cI, m, x)
    eval_linear_cons!(cE, cI, m, x)
    active_ineq = [i for i in 1:nineq if cI[i] >= -1e-6]
    parts = SparseMatrixCSC{Float64,Int}[]
    if !isempty(active_ineq)
        if size(J, 1) >= maximum(active_ineq)
            push!(parts, J[active_ineq, :])
        end
    end
    meq = max(size(J, 1) - nineq, 0)
    if meq > 0 && size(J, 1) >= nineq + meq
        push!(parts, J[(nineq + 1):(nineq + meq), :])
    end
    # near-active bound rows: sparse identity rows with ±1 entries
    bi = Int[]
    bj = Int[]
    bv = Float64[]
    nact_b = 0
    for i in 1:m.n
        m.fixed_bounds[i] && continue
        btol = 1e-6 * max(1.0, abs(x[i]))
        if isfinite(m.xl[i]) && x[i] - m.xl[i] <= btol
            nact_b += 1
            push!(bi, nact_b)
            push!(bj, i)
            push!(bv, -1.0)
        end
        if isfinite(m.xu[i]) && m.xu[i] - x[i] <= btol
            nact_b += 1
            push!(bi, nact_b)
            push!(bj, i)
            push!(bv, 1.0)
        end
    end
    if nact_b > 0
        push!(parts, sparse(bi, bj, bv, nact_b, m.n))
    end
    isempty(parts) && return maximum(abs, r; init=0.0)
    P = reduce(vcat, parts)
    nact = length(active_ineq)
    nb = nact_b
    lb = vcat(fill(0.0, nact), fill(-Inf, meq), fill(0.0, nb))
    # row-normalize the projection constraints: the different constraint
    # families (power-flow rows, bounds, scaled rows) have norms spanning
    # many orders of magnitude; normalizing rows leaves the feasible span
    # unchanged (a positive rescaling of multipliers) and keeps the normal
    # equations well conditioned.
    rn = vec(sum(abs2, P; dims=2))
    rscale = [v > 0.0 ? 1.0 / sqrt(v) : 1.0 for v in rn]
    Pn = Diagonal(rscale) * P
    G = Pn * Pn'
    b = Pn * r
    if length(lb) == 0
        return maximum(abs, r; init=0.0)
    end
    # the stationarity residual is r + P'λ, so the unconstrained multipliers
    # are λ = -(PP')⁻¹(P r); the sign constraints apply to these λ
    # a pivoted sparse LU on the unregularized normal equations is much
    # more accurate than a regularized Cholesky for the huge multipliers of
    # nearly-degenerate active sets (λ ~ 1e6 on the OPF cases)
    _gsolve! = (M, rhs) -> begin
        v = try
            F = lu(M; check=false)
            F \ rhs
        catch
            nothing
        end
        if v === nothing || !all(isfinite, v)
            v = try
                F = lu(M + 1e-12 * I; check=false)
                F \ rhs
            catch
                zeros(length(rhs))
            end
        end
        return v
    end
    λ = -_gsolve!(G, b)
    active = λ .< lb
    for _ in 1:20
        any(active) || break
        free = .!active
        if any(free)
            Gf = G[free, free]
            rhs = b[free] + G[free, active] * lb[active]
            λ[free] .= -_gsolve!(Gf, rhs)
        end
        λ[active] .= lb[active]
        activem = λ .< lb .- 1e-12
        activem == active && break
        active = activem
    end
    rp = r + Pn' * λ
    return maximum(abs, rp)
end

function _final_result(
    m::IPMModel,
    st::IPMState,
    status::Symbol,
    iterations::Int,
    opts::IPMOptions;
    reason::Union{Nothing,Symbol}=nothing,
    compute_projected_dual::Bool=true,
)
    primal_inf = max(
        isempty(st.cE) ? 0.0 : maximum(abs, st.cE),
        isempty(st.cI) ? 0.0 : maximum(v -> max(v, 0.0), st.cI),
        _set_violation(m, st.x),
    )
    rstat = copy(st.gf)
    _jteq_λ!(rstat, m, st.x, st.lamE)
    dual_inf = isempty(rstat) ? 0.0 : maximum(abs, rstat)
    dual_proj = NaN
    if compute_projected_dual
        gf_true = zeros(m.n)
        _objective_gradient(m, st.x, gf_true)
        m.obj_scale != 1.0 && (gf_true ./= m.obj_scale)
        dual_proj = _projected_dual(m, st.x, gf_true)
        proj_scale = max(1.0, maximum(abs, gf_true; init=0.0))
        proj_tol = max(
            opts.projected_dual_factor * opts.tol * proj_scale,
            opts.projected_dual_tolerance,
        )
    end
    # Practical-convergence upgrade: the endgame can stall the μ schedule or
    # the line search at a point that is already primal-feasible and
    # stationarity-close; report it as converged instead of a failure.
    upgraded = false
    if compute_projected_dual && status in (:diverged, :max_iter)
        if primal_inf <= max(100 * opts.tol, 1e-6) && dual_proj <= proj_tol
            status = :converged
            upgraded = true
        end
    end
    fmin = m.obj === nothing ? 0.0 : Float64(m.obj(st.x))
    reason_final = if reason !== nothing
        reason
    elseif status === :converged
        upgraded ? :acceptable : :optimal
    elseif status === :diverged
        :restoration_failed
    else
        status
    end
    duals = (; equality=copy(st.lamE))
    residuals = (;
        primal_inf,
        dual_inf,
        projected_dual_inf=dual_proj,
        complementarity=NaN,
        barrier_mu=st.mu,
        scaled=false,
    )
    return IPMResult(
        copy(st.x),
        fmin,
        status,
        m.counter[],
        iterations,
        duals,
        Float64[],
        residuals,
        reason_final,
        st.mu,
        0.0,
    )
end

# Step bound from the variable bounds (fraction-to-the-boundary). The bounds
# are skipped when excluded from the barrier selection.
function _bound_step(x::AbstractVector, dx::AbstractVector, m::IPMModel, opts::IPMOptions)
    αmax = 1.0
    if opts.barrier.box
        @inbounds for i in 1:m.n
            m.fixed_bounds[i] && continue # pinned by an equality row
            if dx[i] < -1e-16 && isfinite(m.xl[i])
                αmax = min(αmax, (m.xl[i] - x[i]) / dx[i])
            elseif dx[i] > 1e-16 && isfinite(m.xu[i])
                αmax = min(αmax, (m.xu[i] - x[i]) / dx[i])
            end
        end
    end
    α = opts.tau * αmax
    return α < 0.0 ? 0.0 : min(α, 1.0)
end

# Fill the KKT right-hand side (shared by the direct and Krylov paths).
function fill_rhs!(st::IPMState, m::IPMModel, g::AbstractVector)
    n, mE = st.n, st.mE
    r = view(st.rhs, 1:n)
    copyto!(r, g)
    _jteq_λ!(r, m, st.x, st.lamE)
    r .*= -1.0
    st.rhs[(n + 1):(n + mE)] .= .-st.cE
    return nothing
end
