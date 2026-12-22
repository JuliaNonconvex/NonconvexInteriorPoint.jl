# KKT system for the primal barrier form.
#
# Inequalities (including box bounds) enter the barrier objective
#
#   φ_μ(x) = f(x) - μ Σ ln sᵢ - μ Σ ln(xᵢ - xlᵢ) - μ Σ ln(xuᵢ - xᵢ) + Σ φ_K(c_K(x)),
#
# with the slacks derived exactly, sᵢ = -cIᵢ(x) (so the duals are λIᵢ = μ/sᵢ
# and the iterates stay on the central path by construction). Only the
# equality constraints remain as hard constraints, giving the symmetric
# augmented system in (dx, dλE):
#
#   [ H_φ + δw I    J_E' ] [dx ]   [ -g ]
#   [ J_E         -δc I  ] [dλE] = [ -cE ]
#
# with g = ∇φ_μ, H_φ = ∇²φ_μ, and desired inertia (n, 0, 0).

# Relative pivot-range threshold for the sparse LDL solves.
const _SPARSE_PIVOT_RATIO = 1e-12

# Solver state: primal iterate and evaluation buffers.
mutable struct IPMState
    n::Int
    mE::Int
    mI::Int
    x::Vector{Float64}
    lamE::Vector{Float64} # equality multipliers
    gf::Vector{Float64} # ∇φ_μ (barrier gradient)
    cE::Vector{Float64}
    cI::Vector{Float64}
    J::Matrix{Float64} # dense equality Jacobian (direct mode only)
    f::Float64
    barvals::Vector{Float64}
    setg::Vector{Vector{Float64}}
    mu::Float64
    last_E::Float64 # previous barrier KKT error (stagnation detection)
    filter::Vector{Tuple{Float64,Float64}} # (θ, f) filter pairs (:filter line search)
    # buffers (dense K/J allocated lazily; sparse/Krylov paths skip them)
    K::Matrix{Float64}
    rhs::Vector{Float64}
    sol::Vector{Float64}
    dense_work::Any
    merit_g::Vector{Float64}
    theta_upper::Float64
    # cached evaluation state (x, mu) from _refresh_barrier_state!: lets the
    # next inner Newton step reuse the just-evaluated gradient/constraints
    # and KKT right-hand side instead of recomputing them at the same point
    eval_valid::Bool
    eval_mu::Float64
    cached_dual::Float64
    cached_primal::Float64
end

function IPMState(m::IPMModel, x::Vector{Float64}, mu::Float64)
    n = m.n
    mE = NonconvexInteriorPoint.mE(m)
    mI = NonconvexInteriorPoint.mI(m)
    N = n + mE
    st = IPMState(
        n,
        mE,
        mI,
        copy(x),
        zeros(mE),
        zeros(n),
        zeros(mE),
        zeros(mI),
        zeros(mE, n),
        0.0,
        fill(0.0, length(m.setcons)),
        [zeros(n) for _ in m.setcons],
        mu,
        Inf,
        [(1e8, -Inf)],
        zeros(0, 0),
        zeros(N),
        zeros(N),
        nothing,
        m.jump === nothing ? Float64[] : zeros(Float64, m.jump.nineq + m.jump.neq),
        1.0e4,
        false,
        NaN,
        0.0,
        0.0,
    )
    return st
end

function _ensure_ipm_jacobian!(st::IPMState)
    if size(st.J) != (st.mE, st.n)
        st.J = zeros(st.mE, st.n)
    end
    return st.J
end
function _ensure_ipm_kkt!(st::IPMState)
    N = st.n + st.mE
    if size(st.K) != (N, N)
        st.K = zeros(N, N)
    end
    return st.K
end

# Slack values at x (exact): sᵢ = -cIᵢ(x), box distances. (Called outside AD.)
function _slacks(m::IPMModel, x::AbstractVector)
    cI = zeros(NonconvexInteriorPoint.mI(m))
    cE = zeros(NonconvexInteriorPoint.mE(m))
    eval_nonlinear_cons!(cE, cI, m, x)
    eval_linear_cons!(cE, cI, m, x)
    return cE, cI
end

# Smooth C¹ extension of the scalar log barrier -ln(t) beyond t ≤ ε
# (linear extension with slope -1/ε, so the curvature stays bounded for
# deeply infeasible starts — the extension acts as a strong feasibility
# penalty whose strength μ/ε shrinks with μ).
function _log_barrier_ext(t::Real, ε::Real)
    t > ε && return -log(t)
    return -log(ε) - (t - ε) / ε
end

# Scalar barrier functions on a positive slack t (with the μ scaling):
#   :log -> -μ ln t,  :inv -> μ/t,  :quad -> μ/(2t²)
function _scalar_barrier(t::Real, mu::Real, type::Symbol)
    if type === :log
        -mu * log(t)
    elseif type === :inv
        mu / t
    elseif type === :quad
        mu / (2 * t^2)
    else
        throw(ArgumentError("unknown scalar barrier type :$(type)"))
    end
end
# Their derivatives φ'(t) (the adjoint weight for the gradient is -φ'(t)).
function _scalar_barrier_deriv(t::Real, mu::Real, type::Symbol)
    if type === :log
        -mu / t
    elseif type === :inv
        -mu / t^2
    elseif type === :quad
        -mu / t^3
    else
        throw(ArgumentError("unknown scalar barrier type :$(type)"))
    end
end

# Barrier objective φ_μ(x). Non-mutating (called inside AD). On the feasible
# side the barrier is strict (returns Inf on violation, so the line search
# keeps the iterates feasible); on the infeasible side a smooth C¹ extension
# pulls the iterate back to feasibility. PSD constraints always require
# strict interiority. The [`BarrierSelection`](@ref) decides which
# constraints are barrierified and with which type.
"""
    barrier_objective(m::IPMModel, x, mu, opts::IPMOptions)

The barrier objective `φ_μ(x) = f(x) + μ·(scalar and set barrier terms)`
of [`IPMAlg`](@ref): inequalities and box bounds contribute `μ`-scaled
scalar barriers, set constraints (PSD cones) their `sd_type` barrier.
Returns `Inf` on a violated constraint when the iterate is in the feasible
regime (so line searches reject infeasible points); infeasible starts use a
smooth C¹ extension of the log barrier.
"""
function barrier_objective(m::IPMModel, x::AbstractVector, mu::Float64, opts::IPMOptions)
    φ = _scalar_barrier_objective(m, x, mu, opts)
    isfinite(φ) || return φ
    sel = opts.barrier
    for (k, (c, set, mode)) in enumerate(m.setcons)
        bv = sd_barrier_value_c(
            c, set, x, Val(_eff_mode(mode, mu, opts)), sel.sd_type, opts
        )
        isfinite(bv) || return Inf
        φ += mu * bv
    end
    return φ
end

# Evaluator-backed scalar barrier value (JuMP-converted models): identical
# semantics to `_scalar_barrier_objective`, reading all constraint values
# from the shared evaluator in one pass.
function _jump_scalar_barrier_value(
    m::IPMModel,
    x::AbstractVector,
    mu::Float64,
    opts::IPMOptions;
    gvals::Union{Nothing,AbstractVector}=nothing,
)
    sel = opts.barrier
    jm = m.jump
    nji = m.n_jump_ineq
    # objective (and the relaxed penalties it carries): from the evaluator
    # when JuMP-backed, otherwise the generic closure
    φ = if m.jump_obj
        f = m.obj === nothing ? 0.0 : Float64(m.obj(x))
        isfinite(f) || return Inf
        # the evaluator objective excludes the relaxed-constraint penalties
        for c in m.relaxed_eqs
            v = c(x)
            f += (m.rho / 2) * sum(abs2, v)
        end
        for c in m.relaxed_ineqs
            v = c(x)
            f += (m.rho / 2) * sum(abs2, max.(v, 0.0))
        end
        f
    else
        f = _aug_objective(m, x)
        isfinite(f) || return Inf
        f
    end
    g = if gvals === nothing
        gg = zeros(jm.nineq + jm.neq)
        NonconvexCore.jump_constraint_values!(jm, gg, x)
        gg
    else
        gvals
    end
    rowsbar = ineq_barrier_rows(m)
    # native inequality values (masked: barriered rows only)
    native_vals = vcat(
        [
            _vec(c(x)) for (k, c) in enumerate(m.nlineqs) if
            (nji > 0 ? k > 1 : true) && m.nlineq_barrier[k]
        ]...,
        if (m.linAineq === nothing || !any(m.lin_ineq_barrier))
            Float64[]
        else
            (v=m.linAineq * x .- m.linbineq; v[m.lin_ineq_barrier])
        end,
    )
    ε = 1e-6
    feasible = true
    @inbounds for i in 1:jm.nineq
        rowsbar[i] && g[i] > -ε && (feasible = false)
    end
    feasible &= all(v -> v <= -ε, native_vals)
    if sel.box
        @inbounds for i in 1:m.n
            m.fixed_bounds[i] && continue
            isfinite(m.xl[i]) && (x[i] - m.xl[i] <= ε && (feasible = false))
            isfinite(m.xu[i]) && (m.xu[i] - x[i] <= ε && (feasible = false))
        end
    end
    if m.strict[] || feasible
        @inbounds for i in 1:jm.nineq
            rowsbar[i] || continue
            v = g[i]
            v < 0 || return Inf
            φ += _scalar_barrier(-v, mu, sel.ineq_type)
        end
        for v in native_vals
            v < 0 || return Inf
            φ += _scalar_barrier(-v, mu, sel.ineq_type)
        end
        if sel.box
            @inbounds for i in 1:m.n
                m.fixed_bounds[i] && continue
                if isfinite(m.xl[i])
                    d = x[i] - m.xl[i]
                    d <= 0 && return Inf
                    φ += _scalar_barrier(d, mu, sel.box_type)
                end
                if isfinite(m.xu[i])
                    d = m.xu[i] - x[i]
                    d <= 0 && return Inf
                    φ += _scalar_barrier(d, mu, sel.box_type)
                end
            end
        end
    else
        @inbounds for i in 1:jm.nineq
            rowsbar[i] || continue
            φ += mu * _log_barrier_ext(-g[i], ε)
        end
        for v in native_vals
            φ += mu * _log_barrier_ext(-v, ε)
        end
        if sel.box
            @inbounds for i in 1:m.n
                m.fixed_bounds[i] && continue
                isfinite(m.xl[i]) && (φ += mu * _log_barrier_ext(x[i] - m.xl[i], ε))
                isfinite(m.xu[i]) && (φ += mu * _log_barrier_ext(m.xu[i] - x[i], ε))
            end
        end
    end
    return φ
end

# The scalar part of the barrier objective (objective, relaxed penalties,
# inequality and bound barriers — no set barriers). Non-mutating and
# AD-differentiable: used for the Hessian(-vector) products of the KKT
# operators, which add the set-barrier Hessian products through the
# analytic oracle hooks instead of differentiating the (possibly
# matrix-free or trace-estimated) set-barrier values.
# Analytic Hessian data for the linear inequalities that remain in the
# barrier. Linear constraints are excluded from the AD-traced scalar barrier
# Hessian because sparse linear algebra does not support the forward-over-
# reverse dual path; their curvature is rank-one per active row.
function _linear_ineq_barrier_weights(
    m::IPMModel, x::AbstractVector, mu::Float64, opts::IPMOptions
)
    (m.linAineq === nothing || !any(m.lin_ineq_barrier)) && return nothing, Float64[]
    mask = m.lin_ineq_barrier
    A = m.linAineq[mask, :]
    v = A * x .- m.linbineq[mask]
    ε = 1e-6
    strict = m.strict[] || all(val -> val <= -ε, v)
    type = opts.barrier.ineq_type
    w = zeros(Float64, length(v))
    @inbounds for i in eachindex(v)
        t = -v[i]
        if strict
            t > 0.0 || continue
            w[i] = if type === :log
                mu / t^2
            elseif type === :inv
                2 * mu / t^3
            else
                3 * mu / t^4
            end
        elseif t > ε
            w[i] = mu / t^2
        end
    end
    return A, w
end

function _add_linear_ineq_barrier_hessian!(
    H::AbstractMatrix, m::IPMModel, x::AbstractVector, mu::Float64, opts::IPMOptions
)
    A, w = _linear_ineq_barrier_weights(m, x, mu, opts)
    A === nothing && return H
    At = sparse(transpose(A))
    @inbounds for i in eachindex(w)
        wi = w[i]
        wi == 0.0 && continue
        p1 = At.colptr[i]
        p2 = At.colptr[i + 1] - 1
        for p in p1:p2
            j = At.rowval[p]
            aj = At.nzval[p]
            waj = wi * aj
            for q in p1:p2
                H[j, At.rowval[q]] += waj * At.nzval[q]
            end
        end
    end
    return H
end

function _linear_ineq_barrier_hprod!(
    y::AbstractVector,
    m::IPMModel,
    x::AbstractVector,
    dx::AbstractVector,
    mu::Float64,
    opts::IPMOptions,
)
    A, w = _linear_ineq_barrier_weights(m, x, mu, opts)
    A === nothing && return y
    Ad = A * dx
    tmp = zeros(Float64, length(w))
    @inbounds for i in eachindex(w)
        tmp[i] = w[i] * Ad[i]
    end
    mul!(y, A', tmp, 1.0, 1.0)
    return y
end

function _scalar_barrier_objective(
    m::IPMModel, x::AbstractVector, mu::Float64, opts::IPMOptions; include_linear::Bool=true
)
    if m.jump !== nothing
        # the evaluator computes every constraint value in one pass
        return _jump_scalar_barrier_value(m, x, mu, opts)
    end
    f = _aug_objective(m, x)
    isfinite(f) || return Inf
    sel = opts.barrier
    φ = f
    ε = 1e-6
    # inequality values (masked: only the barriered ones); vcat is
    # differentiable (no mutation inside the AD closure)
    ineq_vals = vcat(
        [_vec(c(x)) for (k, c) in enumerate(m.nlineqs) if m.nlineq_barrier[k]]...,
        if !include_linear || m.linAineq === nothing || !any(m.lin_ineq_barrier)
            Float64[]
        else
            (v=m.linAineq * x .- m.linbineq; v[m.lin_ineq_barrier])
        end,
    )
    feasible = all(v -> v <= -ε, ineq_vals)
    if sel.box
        @inbounds for i in 1:m.n
            m.fixed_bounds[i] && continue
            isfinite(m.xl[i]) && (x[i] - m.xl[i] <= ε && (feasible = false))
            isfinite(m.xu[i]) && (m.xu[i] - x[i] <= ε && (feasible = false))
        end
    end
    if m.strict[] || feasible
        # strict barriers
        for v in ineq_vals
            v < 0 || return Inf
            φ += _scalar_barrier(-v, mu, sel.ineq_type)
        end
        if sel.box
            @inbounds for i in 1:m.n
                m.fixed_bounds[i] && continue
                if isfinite(m.xl[i])
                    d = x[i] - m.xl[i]
                    d <= 0 && return Inf
                    φ += _scalar_barrier(d, mu, sel.box_type)
                end
                if isfinite(m.xu[i])
                    d = m.xu[i] - x[i]
                    d <= 0 && return Inf
                    φ += _scalar_barrier(d, mu, sel.box_type)
                end
            end
        end
    else
        # smooth extensions pull the iterate back to feasibility
        for v in ineq_vals
            φ += mu * _log_barrier_ext(-v, ε)
        end
        if sel.box
            @inbounds for i in 1:m.n
                m.fixed_bounds[i] && continue
                if isfinite(m.xl[i])
                    φ += mu * _log_barrier_ext(x[i] - m.xl[i], ε)
                end
                if isfinite(m.xu[i])
                    φ += mu * _log_barrier_ext(m.xu[i] - x[i], ε)
                end
            end
        end
    end
    return φ
end

# Exact-penalty merit for the line search: the barrier objective plus an
# ℓ₁ penalty on the equality-constraint violation (so the Newton direction
# is a descent direction even when the objective is locally flat).
function penalty_merit(
    m::IPMModel, st::IPMState, x::AbstractVector, opts::IPMOptions; ν=nothing
)
    ν = ν === nothing ? max(1.0, maximum(abs, st.lamE; init=0.0) + 10.0) : ν
    if m.jump !== nothing && _can_fast_jump_merit(m, opts)
        return _jump_penalty_merit(m, st, x, opts, ν, st.merit_g)
    end
    φ = barrier_objective(m, x, st.mu, opts)
    isfinite(φ) || return Inf
    cE = zeros(st.mE)
    cI = zeros(st.mI)
    eval_nonlinear_cons!(cE, cI, m, x)
    eval_linear_cons!(cE, cI, m, x)
    return φ + ν * sum(abs, cE)
end

function _penalty_closure(m::IPMModel, st::IPMState, opts::IPMOptions)
    return x -> penalty_merit(m, st, x, opts)
end

function _barrier_closure(m::IPMModel, mu::Float64, opts::IPMOptions)
    return x -> barrier_objective(m, x, mu, opts)
end

"""
    barrier_objective_ext(m, x, mu, opts)

Smoothly-extended variant of [`barrier_objective`](@ref) for custom inner
optimizers that cannot handle `Inf` values: feasible constraints get the
strict log barrier, near-boundary values the C¹ linear extension, and
violated values a hard quadratic penalty (so the inner solve cannot escape
to infeasibility). PSD violations are still rejected with `Inf`.
"""
function barrier_objective_ext(
    m::IPMModel, x::AbstractVector, mu::Float64, opts::IPMOptions
)
    f = _aug_objective(m, x)
    isfinite(f) || return Inf
    sel = opts.barrier
    φ = f
    ε = 1e-6
    PEN = 1e8
    for (k, c) in enumerate(m.nlineqs)
        m.nlineq_barrier[k] || continue
        for v in _vec(c(x))
            t = -v
            if t > ε
                φ -= mu * log(t)
            elseif t > 0
                φ += mu * (-log(ε) - (t - ε) / ε)
            else
                φ += PEN * t^2
            end
        end
    end
    if m.linAineq !== nothing && any(m.lin_ineq_barrier)
        for v in (m.linAineq * x .- m.linbineq)[m.lin_ineq_barrier]
            t = -v
            if t > ε
                φ -= mu * log(t)
            elseif t > 0
                φ += mu * (-log(ε) - (t - ε) / ε)
            else
                φ += PEN * t^2
            end
        end
    end
    if sel.box
        @inbounds for i in 1:m.n
            m.fixed_bounds[i] && continue
            if isfinite(m.xl[i])
                t = x[i] - m.xl[i]
                if t > ε
                    φ -= mu * log(t)
                elseif t > 0
                    φ += mu * (-log(ε) - (t - ε) / ε)
                else
                    φ += PEN * t^2
                end
            end
            if isfinite(m.xu[i])
                t = m.xu[i] - x[i]
                if t > ε
                    φ -= mu * log(t)
                elseif t > 0
                    φ += mu * (-log(ε) - (t - ε) / ε)
                else
                    φ += PEN * t^2
                end
            end
        end
    end
    for (k, (c, set, mode)) in enumerate(m.setcons)
        bv = sd_barrier_value_c(
            c, set, x, Val(_eff_mode(mode, mu, opts)), sel.sd_type, opts
        )
        isfinite(bv) || return Inf
        φ += mu * bv
    end
    return φ
end

"""
    barrier_gradient!(g, m, x, mu, opts)

Gradient `∇φ_μ(x)` of the barrier objective, assembled from adjoints
(transposed-Jacobian-vector products): the vector-inequality barrier terms
contribute `J_c'(μ/s)`, which requires only the pullback/adjoint of each
constraint function — the Jacobian is never materialized. This keeps the
gradient path first-order-compatible (usable without any second-order
machinery) and label-aware (matrix-free-labeled constraints contribute
through their adjoint exactly as in the KKT operator).

At an infeasible point (before the strict-barrier mode is established) the
smooth C² extension has no closed-form adjoint assembly, so the scalar
closure is differentiated there instead (also reverse-mode).
"""
function barrier_gradient!(
    g::AbstractVector, m::IPMModel, x::AbstractVector, mu::Float64, opts::IPMOptions
)
    if m.jump !== nothing
        cache = m.kkt_cache
        if cache isa SparseKKTCache &&
            cache.scratch_jm === m.jump &&
            _can_fast_jump_merit(m, opts)
            return _jump_barrier_gradient_cached!(g, m, x, mu, opts, cache)
        end
        return _jump_barrier_gradient!(g, m, x, mu, opts)
    end
    # objective part (pullback-based scalar differentiation)
    _, gobj = value_gradient(_aug_obj_closure(m), x)
    gobj === nothing ? fill!(g, 0.0) : copyto!(g, gobj)
    sel = opts.barrier

    # inequality values (masked: only the barriered ones)
    ineq_vals = vcat(
        [_vec(c(x)) for (k, c) in enumerate(m.nlineqs) if m.nlineq_barrier[k]]...,
        if (m.linAineq === nothing || !any(m.lin_ineq_barrier))
            Float64[]
        else
            (v=m.linAineq * x .- m.linbineq; v[m.lin_ineq_barrier])
        end,
    )
    ε = 1e-6
    feasible = all(v -> v <= -ε, ineq_vals)
    if sel.box
        @inbounds for i in 1:m.n
            m.fixed_bounds[i] && continue
            isfinite(m.xl[i]) && (x[i] - m.xl[i] <= ε && (feasible = false))
            isfinite(m.xu[i]) && (m.xu[i] - x[i] <= ε && (feasible = false))
        end
    end
    if !(m.strict[] || feasible)
        # infeasible start: differentiate the extended barrier closure
        _, gext = value_gradient(x -> barrier_objective_ext(m, x, mu, opts), x)
        gext === nothing ? fill!(g, 0.0) : copyto!(g, gext)
        return g
    end

    # vector-inequality barrier terms: g += J_c'(w), w = -φ'(s), s = -c(x),
    # via the adjoint (pullback) of each constraint function (masked)
    for (k, c) in enumerate(m.nlineqs)
        m.nlineq_barrier[k] || continue
        v = _vec(c(x))
        w = -_scalar_barrier_deriv.(-v, mu, sel.ineq_type)
        jtprod!(g, c, x, w)
    end
    if m.linAineq !== nothing && any(m.lin_ineq_barrier)
        v = m.linAineq * x .- m.linbineq
        w = -_scalar_barrier_deriv.(-v, mu, sel.ineq_type)
        mask = m.lin_ineq_barrier
        mul!(g, m.linAineq[mask, :]', w[mask], 1.0, 1.0)
    end
    # bound barriers (diagonal, masked)
    if sel.box
        @inbounds for i in 1:m.n
            m.fixed_bounds[i] && continue
            if isfinite(m.xl[i])
                g[i] += _scalar_barrier_deriv(x[i] - m.xl[i], mu, sel.box_type)
            end
            if isfinite(m.xu[i])
                g[i] -= _scalar_barrier_deriv(m.xu[i] - x[i], mu, sel.box_type)
            end
        end
    end
    # set barriers (mode-aware, type-aware, scaled by μ)
    for (k, (c, set, mode)) in enumerate(m.setcons)
        effm = _eff_mode(mode, mu, opts)
        grad = similar(g)
        sd_barrier_grad_x!(grad, c, set, x, Val(effm), sel.sd_type, opts)
        g .+= mu .* grad
    end
    return g
end

# Assemble the dense KKT matrix and right-hand side (primal barrier form).

# Equality-multiplier Lagrangian Σₖ λE_k·c_E,k(x). The unslacked Newton system
# is the Newton step of L = φ_μ + λEᵀ c_E (its stationarity residual is
# g + J_Eᵀ λE), so the Hessian block must include ∇²(λEᵀ c_E). The slacked
# path already includes it (_slacked_lagrangian); the objective and the
# barrier terms are excluded here so nothing is counted twice.
function _eq_lagrangian_closure(m::IPMModel, lamE::AbstractVector)
    nje = m.jump === nothing ? 0 : m.n_jump_eq
    isempty(m.nleqs) && return nothing
    nat = m.nleqs[(nje > 0 ? 2 : 1):end]
    isempty(nat) && return nothing
    return function (x)
        L = 0.0
        offset = nje + 1
        for c in nat
            d = getdim(c)
            L += dot(view(lamE, offset:(offset + d - 1)), _vec(c(x)))
            offset += d
        end
        return L
    end
end

# Accumulate the equality-multiplier Lagrangian Hessian (JuMP and native
# parts) into W.
function _add_eq_lagrangian_hessian!(
    W::AbstractMatrix, m::IPMModel, x::AbstractVector, lamE::AbstractVector
)
    if m.jump !== nothing && m.jump.neq > 0
        jm = m.jump
        w = zeros(jm.nineq + jm.neq)
        @inbounds for i in 1:min(jm.neq, length(lamE))
            w[jm.nineq + i] = lamE[i]
        end
        hvals = zeros(length(jm.hess_rows))
        NonconvexCore.jump_hessian_lagrangian!(jm, hvals, x, 0.0, w)
        @inbounds for k in eachindex(jm.hess_rows)
            i, j = jm.hess_rows[k], jm.hess_cols[k]
            W[i, j] += hvals[k]
            i == j || (W[j, i] += hvals[k])
        end
    end
    cl = _eq_lagrangian_closure(m, lamE)
    cl === nothing || (W .+= value_hessian(cl, x))
    return W
end

# Dense Hessian of the equality-multiplier Lagrangian (JuMP and native parts).
function _eq_lagrangian_hessian!(
    W::AbstractMatrix, m::IPMModel, x::AbstractVector, lamE::AbstractVector
)
    fill!(W, 0.0)
    return _add_eq_lagrangian_hessian!(W, m, x, lamE)
end

# Matrix-free product of the equality-multiplier Lagrangian Hessian with dx.
function _eq_lagrangian_hvp(
    m::IPMModel, x::AbstractVector, lamE::AbstractVector, dx::AbstractVector
)
    y = zeros(length(x))
    if m.jump !== nothing && m.jump.neq > 0
        jm = m.jump
        w = zeros(jm.nineq + jm.neq)
        @inbounds for i in 1:jm.neq
            w[jm.nineq + i] = lamE[i]
        end
        hvals = zeros(length(jm.hess_rows))
        NonconvexCore.jump_hessian_lagrangian!(jm, hvals, x, 0.0, w)
        @inbounds for k in eachindex(jm.hess_rows)
            i, j = jm.hess_rows[k], jm.hess_cols[k]
            y[i] += hvals[k] * dx[j]
            i == j || (y[j] += hvals[k] * dx[i])
        end
    end
    cl = _eq_lagrangian_closure(m, lamE)
    cl === nothing || (y .+= hvp(cl, x, dx))
    return y
end

function _assemble_kkt_hessian_dense!(
    H::AbstractMatrix, m::IPMModel, st::IPMState, opts::IPMOptions
)
    n = st.n
    m.counter[] += 2 * (length(m.nleqs) + length(m.nlineqs) + length(m.setcons))
    if m.jump !== nothing
        _jump_barrier_hessian!(H, m, st.x, st.mu, opts)
        for (k, (c, set, mode)) in enumerate(m.setcons)
            Hh = similar(H)
            sd_barrier_hess_x!(
                Hh,
                c,
                set,
                st.x,
                Val(_eff_mode(mode, st.mu, opts)),
                opts.barrier.sd_type,
                opts,
            )
            H .+= st.mu .* Hh
        end
    else
        fill!(H, 0.0)
        copyto!(
            H,
            value_hessian(
                z -> _scalar_barrier_objective(m, z, st.mu, opts; include_linear=false),
                st.x,
            ),
        )
        _add_linear_ineq_barrier_hessian!(H, m, st.x, st.mu, opts)
        for (k, (c, set, mode)) in enumerate(m.setcons)
            Hh = similar(H)
            sd_barrier_hess_x!(
                Hh,
                c,
                set,
                st.x,
                Val(_eff_mode(mode, st.mu, opts)),
                opts.barrier.sd_type,
                opts,
            )
            H .+= st.mu .* Hh
        end
    end
    _add_eq_lagrangian_hessian!(H, m, st.x, st.lamE)
    return H
end

function assemble_kkt_dense!(
    st::IPMState, m::IPMModel, opts::IPMOptions, δw::Float64, δc::Float64
)
    n, mE = st.n, st.mE
    N = n + mE
    assemble_jacobian!(st, m)
    _ensure_ipm_kkt!(st)
    fill!(st.K, 0.0)
    K11 = view(st.K, 1:n, 1:n)
    _assemble_kkt_hessian_dense!(K11, m, st, opts)
    @inbounds for i in 1:n
        K11[i, i] += δw
    end
    copyto!(view(st.K, 1:n, (n + 1):N), st.J')
    copyto!(view(st.K, (n + 1):N, 1:n), st.J)
    K22 = view(st.K, (n + 1):N, (n + 1):N)
    for i in 1:mE
        K22[i, i] = -δc
    end
    # stationarity residual: -(g + J_E' λE)
    r = view(st.rhs, 1:n)
    copyto!(r, st.gf)
    _jteq_λ!(r, m, st.x, st.lamE)
    r .*= -1.0
    st.rhs[(n + 1):N] .= .-st.cE
    return nothing
end

# Assemble the dense equality Jacobian (rows: nl eq; lin eq).
function assemble_jacobian!(st::IPMState, m::IPMModel)
    _ensure_ipm_jacobian!(st)
    nji, nje = m.jump === nothing ? (0, 0) : (m.n_jump_ineq, m.n_jump_eq)
    if nji + nje > 0
        # the evaluator's Jacobian in one pass for the JuMP rows (which
        # come first in the layout); the native rows follow through their
        # per-constraint value_jacobian closures
        jm = m.jump
        Jfull = Matrix(NonconvexCore.jump_jacobian(jm, st.x))
        nje > 0 && copyto!(
            view(st.J, 1:nje, :), view(Jfull, (jm.nineq + 1):(jm.nineq + jm.neq), :)
        )
    end
    row = nje + 1
    for c in m.nleqs[(nje > 0 ? 2 : 1):end]
        d = getdim(c)
        _, J = value_jacobian(c, st.x)
        copyto!(view(st.J, row:(row + d - 1), :), J)
        row += d
    end
    if m.linAeq !== nothing
        copyto!(view(st.J, row:(row + size(m.linAeq, 1) - 1), :), m.linAeq)
        row += size(m.linAeq, 1)
    end
    return st.J
end

# Solve the dense KKT system with the inertia-correction loop. Returns true
# on success (and fills st.sol with (dx, dλE)).
# One symmetric-diagonally-scaled eigen solve with inertia check on the
# assembled KKT: the barrier curvature μ/s² near an active constraint makes
# the raw KKT entries span ~1e14 relative to the objective blocks, which
# destroys an unscaled eigendecomposition; the congruent scaling
# K → D⁻¹ᐟ² K D⁻¹ᐟ² (inertia-invariant) brings every block to unit scale,
# where the eigen solve is numerically sound. Components with |λ| < 1e-14
# are truncated (minimum-norm behavior on the near-singular directions).
# Inertia of a Bunch–Kaufman LDLᵀ factorization from the pivot vector:
# 1×1 pivots carry D on the diagonal; 2×2 pivots are recovered from the
# block determinant and trace.
function _ldl_inertia(A::Matrix{Float64}, ipiv::AbstractVector{<:Integer})
    N = length(ipiv)
    npos = 0
    nneg = 0
    nzero = 0
    diagscale = 1.0
    @inbounds for i in 1:N
        diagscale = max(diagscale, abs(A[i, i]))
    end
    tol0 = 1e-12 * diagscale
    k = 1
    @inbounds while k <= N
        if ipiv[k] > 0
            d = A[k, k]
            if d > tol0
                npos += 1
            elseif d < -tol0
                nneg += 1
            else
                nzero += 1
            end
            k += 1
        else
            a = A[k, k]
            b = A[k + 1, k]
            c = A[k + 1, k + 1]
            det = a * c - b * b
            if det > 0
                a + c > 0 ? (npos += 2) : (nneg += 2)
            elseif det < 0
                npos += 1
                nneg += 1
            else
                nzero += 2
            end
            k += 2
        end
    end
    return npos, nneg, nzero
end

# Magnitude range of the D-block diagonal entries of an LDLᵀ factorization
# (the pivot-health measure for the back-solve).
function _ldl_pivot_range(A::Matrix{Float64}, ipiv::AbstractVector{<:Integer})
    N = length(ipiv)
    pmin = Inf
    pmax = 0.0
    k = 1
    @inbounds while k <= N
        if ipiv[k] > 0
            d = abs(A[k, k])
            pmin = min(pmin, d)
            pmax = max(pmax, d)
            k += 1
        else
            d = max(abs(A[k, k]), abs(A[k + 1, k + 1]), abs(A[k + 1, k]))
            pmin = min(pmin, d)
            pmax = max(pmax, d)
            k += 2
        end
    end
    return pmin, pmax
end

function _scaled_eigen_kkt_solve!(st, n::Int)
    N = size(st.K, 1)
    work = st.dense_work
    if !(work isa NamedTuple) || work.N != N
        work = (
            N=N,
            s=Vector{Float64}(undef, N),
            Ks=Matrix{Float64}(undef, N, N),
            F=Matrix{Float64}(undef, N, N),
            rhs=Vector{Float64}(undef, N),
            res=Vector{Float64}(undef, N),
        )
        st.dense_work = work
    end
    s = work.s
    Ks = work.Ks
    F = work.F
    rhs_s = work.rhs
    res = work.res
    K = st.K
    @inbounds for i in 1:N
        s[i] = sqrt(max(abs(K[i, i]), 1e-20))
    end
    @inbounds for j in 1:N
        sj = s[j]
        for i in 1:N
            Ks[i, j] = K[i, j] / (s[i] * sj)
        end
    end
    # fast path: LDLᵀ with inertia from the factorization (the congruent
    # scaling keeps every block at unit scale; the pivot range flags the
    # near-singular directions where the plain back-solve would amplify)
    copyto!(F, Ks)
    Af, ipiv, info = LAPACK.sytrf!('U', F)
    if info == 0
        npos, _, nzero = _ldl_inertia(Af, ipiv)
        if npos == n && nzero == 0
            pmin, pmax = _ldl_pivot_range(Af, ipiv)
            if pmin > 1e-10 * pmax
                @inbounds for i in 1:N
                    rhs_s[i] = st.rhs[i] / s[i]
                end
                LAPACK.sytrs!('U', Af, ipiv, rhs_s)
                @inbounds for i in 1:N
                    st.sol[i] = rhs_s[i] / s[i]
                end
                for _ in 1:2
                    mul!(res, K, st.sol)
                    @inbounds for i in 1:N
                        res[i] = st.rhs[i] - res[i]
                    end
                    norm(res) <= 1e-12 * max(norm(st.rhs), 1.0) && break
                    @inbounds for i in 1:N
                        rhs_s[i] = res[i] / s[i]
                    end
                    LAPACK.sytrs!('U', Af, ipiv, rhs_s)
                    @inbounds for i in 1:N
                        st.sol[i] += rhs_s[i] / s[i]
                    end
                end
                return true
            end
        end
    end
    # Inertia/pivot failures return false so the caller escalates the
    # regularization rather than paying for a dense O(N³) eigendecomposition.
    return false
end

# Cached sparse-KKT structure for JuMP-converted models: the KKT sparsity
# pattern is static (the evaluator's Hessian/Jacobian structures, the union
# of all rank-one curvature pairs, the bound and regularization diagonals),
# so the sorted pattern, the position index, the value buffer and the
# symbolic LDL factorization are built once and the per-step work is a
# positional value fill plus the numeric factorization.
mutable struct SparseKKTCache
    I::Vector{Int}
    J::Vector{Int}
    pos::Dict{Tuple{Int,Int},Int}
    F::Any # LDLFactorizations.LDLFactorization
    vals::Vector{Float64}
    N::Int
    colptr::Vector{Int}
    # Symmetric upper-triangle MUMPS view of the cached KKT pattern.
    mumps_irn::Vector{Int32}
    mumps_jcn::Vector{Int32}
    mumps_K_pos::Vector{Int}
    mumps_primal_diag::Vector{Int}
    mumps_eq_diag::Vector{Int}
    mumps_ws::Any
    mumps_valid::Bool
    # Reusable evaluator and MUMPS scratch buffers (built lazily on the
    # unslacked sparse path).
    scratch_jm::Any
    mu_w::Vector{Float64}
    r1_w::Vector{Float64}
    gvals::Vector{Float64}
    hvals::Vector{Float64}
    Jmat::Any
    Jtmat::Any
    jac_vals::Vector{Float64}
    jac_pos::Vector{Int}
    Jt_map::Vector{Int}
    mumps_sol::Vector{Float64}
    mumps_res::Vector{Float64}
    mumps_corr::Vector{Float64}
    jac_x::Vector{Float64}
    jac_valid::Bool
    grad_w::Vector{Float64}
    barrier_rows::Vector{Bool}
    h_pos1::Vector{Int}
    h_pos2::Vector{Int}
    rank_off::Vector{Int}
    rank_pos::Vector{Int}
    eq_src::Vector{Int}
    eq_pos1::Vector{Int}
    eq_pos2::Vector{Int}
    Kbuf::Any
end

function _fixed_sparse_pattern(I::Vector{Int}, J::Vector{Int}, rows::Int, cols::Int)
    if isempty(I)
        return SparseMatrixCSC(rows, cols, ones(Int, cols + 1), Int[], Float64[])
    end
    return sparse(I, J, ones(Float64, length(I)), rows, cols)
end

function _csc_pos(colptr::Vector{Int}, rowval::Vector{Int}, r::Int, c::Int)
    lo = colptr[c]
    hi = colptr[c + 1] - 1
    @inbounds while lo <= hi
        mid = (lo + hi) >>> 1
        rv = rowval[mid]
        if rv == r
            return mid
        elseif rv < r
            lo = mid + 1
        else
            hi = mid - 1
        end
    end
    return 0
end

function _ensure_sparse_kkt_scratch!(cache::SparseKKTCache, m::IPMModel)
    jm = m.jump
    jm === nothing && return cache
    if cache.scratch_jm === jm
        return cache
    end
    nineq, neq = jm.nineq, jm.neq
    cache.mu_w = zeros(Float64, nineq + neq)
    cache.r1_w = zeros(Float64, nineq + neq)
    cache.gvals = zeros(Float64, nineq + neq)
    cache.hvals = zeros(Float64, length(jm.hess_rows))
    jr, jc = NonconvexCore.jump_jacobian_structure(jm)
    Jmat = _fixed_sparse_pattern(collect(Int, jr), collect(Int, jc), nineq + neq, m.n)
    fill!(Jmat.nzval, 0.0)
    jac_pos = zeros(Int, length(jr))
    @inbounds for k in eachindex(jr)
        jac_pos[k] = _csc_pos(Jmat.colptr, Jmat.rowval, Int(jr[k]), Int(jc[k]))
    end
    Jtmat = SparseMatrixCSC(Jmat')
    fill!(Jtmat.nzval, 0.0)
    Jt_map = zeros(Int, length(Jmat.nzval))
    @inbounds for col in 1:size(Jmat, 2)
        for p in nzrange(Jmat, col)
            row = Jmat.rowval[p]
            Jt_map[p] = _csc_pos(Jtmat.colptr, Jtmat.rowval, col, row)
        end
    end
    cache.Jmat = Jmat
    cache.Jtmat = Jtmat
    cache.jac_vals = zeros(Float64, length(jr))
    cache.jac_pos = jac_pos
    cache.Jt_map = Jt_map
    cache.mumps_sol = zeros(Float64, cache.N)
    cache.mumps_res = zeros(Float64, cache.N)
    cache.mumps_corr = zeros(Float64, cache.N)
    cache.jac_x = zeros(Float64, m.n)
    cache.jac_valid = false
    cache.grad_w = zeros(Float64, nineq + neq)
    cache.barrier_rows = ineq_barrier_rows(m)
    hpos1 = zeros(Int, length(jm.hess_rows))
    hpos2 = zeros(Int, length(jm.hess_rows))
    @inbounds for k in eachindex(jm.hess_rows)
        a, b = jm.hess_rows[k], jm.hess_cols[k]
        hpos1[k] = cache.pos[(a, b)]
        a == b || (hpos2[k] = cache.pos[(b, a)])
    end
    cache.h_pos1 = hpos1
    cache.h_pos2 = hpos2
    # Equality-block positions in the cached KKT pattern (fixed Jacobian
    # sparsity, so the mapping is constant across Newton iterations).
    eq_src = Int[]
    eq_p1 = Int[]
    eq_p2 = Int[]
    @inbounds for c in 1:size(Jmat, 2)
        for k in nzrange(Jmat, c)
            row = Jmat.rowval[k]
            row > nineq || continue
            r = row - nineq
            push!(eq_src, k)
            push!(eq_p1, cache.pos[(m.n + r, c)])
            push!(eq_p2, cache.pos[(c, m.n + r)])
        end
    end
    cache.eq_src = eq_src
    cache.eq_pos1 = eq_p1
    cache.eq_pos2 = eq_p2
    # Rank-one barrier curvature positions: for each inequality row, the
    # positions of all ordered pairs in its Jacobian support. Precompute the
    # flat position table when it fits a modest memory budget; larger/denser
    # rows retain the dictionary lookup fallback.
    rank_off = zeros(Int, nineq + 1)
    total_pairs = 0
    @inbounds for i in 1:nineq
        d = length(nzrange(Jtmat, i))
        total_pairs += d * d
        rank_off[i + 1] = total_pairs
    end
    if total_pairs <= 2_000_000
        rank_pos = zeros(Int, total_pairs)
        idx = 0
        @inbounds for i in 1:nineq
            rng = nzrange(Jtmat, i)
            for ia in rng
                a = Jtmat.rowval[ia]
                for ib in rng
                    b = Jtmat.rowval[ib]
                    idx += 1
                    rank_pos[idx] = cache.pos[(a, b)]
                end
            end
        end
        cache.rank_off = rank_off
        cache.rank_pos = rank_pos
    else
        cache.rank_off = Int[]
        cache.rank_pos = Int[]
    end
    cache.Kbuf = SparseMatrixCSC(
        cache.N, cache.N, copy(cache.colptr), copy(cache.I), zeros(length(cache.vals))
    )
    cache.scratch_jm = jm
    return cache
end

function _update_sparse_kkt_jacobian!(cache::SparseKKTCache, m::IPMModel, x::AbstractVector)
    J = cache.Jmat::SparseMatrixCSC{Float64,Int}
    Jt = cache.Jtmat::SparseMatrixCSC{Float64,Int}
    if cache.jac_valid && cache.jac_x == x
        return J, Jt
    end
    jm = m.jump
    fill!(J.nzval, 0.0)
    NonconvexCore.jump_jacobian!(jm, cache.jac_vals, x)
    @inbounds for k in eachindex(cache.jac_pos)
        p = cache.jac_pos[k]
        p == 0 || (J.nzval[p] += cache.jac_vals[k])
    end
    fill!(Jt.nzval, 0.0)
    @inbounds for p in eachindex(J.nzval)
        q = cache.Jt_map[p]
        q == 0 || (Jt.nzval[q] = J.nzval[p])
    end
    copyto!(cache.jac_x, x)
    cache.jac_valid = true
    return J, Jt
end

function _sparse_colptr(I::AbstractVector{<:Integer}, J::AbstractVector{<:Integer}, N::Int)
    cp = zeros(Int, N + 1)
    @inbounds for j in J
        cp[j + 1] += 1
    end
    cumsum!(cp, cp)
    cp .+= 1
    return cp
end

function _sparse_kkt_cache(m::IPMModel, st::IPMState)
    jm = m.jump
    n, mE = st.n, st.mE
    N = n + mE
    entries = Dict{Tuple{Int,Int},Nothing}()
    for k in eachindex(jm.hess_rows)
        a, b = jm.hess_rows[k], jm.hess_cols[k]
        entries[(a, b)] = nothing
        a != b && (entries[(b, a)] = nothing)
    end
    jr, jc = NonconvexCore.jump_jacobian_structure(jm)
    Jsp = sparse(jr, jc, ones(length(jr)), jm.nineq + jm.neq, m.n)
    Jt = SparseMatrixCSC(Jsp')
    for i in 1:jm.nineq
        rng = nzrange(Jt, i)
        for ia in rng
            a = Jt.rowval[ia]
            for ib in rng
                entries[(a, Jt.rowval[ib])] = nothing
            end
        end
    end
    for i in 1:n
        entries[(i, i)] = nothing
    end
    Jeq = Jsp[(jm.nineq + 1):end, :]
    for c in 1:size(Jeq, 2)
        for k in nzrange(Jeq, c)
            r = Jeq.rowval[k]
            entries[(n + r, c)] = nothing
            entries[(c, n + r)] = nothing
        end
    end
    if m.linAeq !== nothing
        A = m.linAeq
        rowoff = n + size(Jeq, 1)
        for c in 1:size(A, 2)
            for k in nzrange(A, c)
                r = A.rowval[k]
                entries[(rowoff + r, c)] = nothing
                entries[(c, rowoff + r)] = nothing
            end
        end
    end
    for i in 1:mE
        entries[(n + i, n + i)] = nothing
    end
    I = Int[]
    J = Int[]
    for ij in keys(entries)
        push!(I, ij[1])
        push!(J, ij[2])
    end
    perm = sortperm(collect(1:length(I)); by=k -> (J[k], I[k]))
    I .= I[perm]
    J .= J[perm]
    pos = Dict{Tuple{Int,Int},Int}()
    for k in eachindex(I)
        pos[(I[k], J[k])] = k
    end
    # LDLFactorizations requires only the upper triangle of the symmetric
    # matrix (row <= col); storing both triangles double-counts off-diagonals
    iu = findall(k -> I[k] <= J[k], eachindex(I))
    F = LDLFactorizations.ldl(Symmetric(sparse(I[iu], J[iu], ones(length(iu)), N, N)))
    cp = _sparse_colptr(I, J, N)
    return SparseKKTCache(
        I,
        J,
        pos,
        F,
        zeros(length(I)),
        N,
        cp,
        Int32[],
        Int32[],
        Int[],
        Int[],
        Int[],
        nothing,
        false,
        nothing,
        Float64[],
        Float64[],
        Float64[],
        Float64[],
        nothing,
        nothing,
        Float64[],
        Int[],
        Int[],
        Float64[],
        Float64[],
        Float64[],
        Float64[],
        false,
        Float64[],
        Bool[],
        Int[],
        Int[],
        Int[],
        Int[],
        Int[],
        Int[],
        Int[],
        nothing,
    )
end

# Sparse KKT assembly and solve for JuMP-converted models (the Jacobian
# and the barrier Hessian come from the evaluator's sparse structures; the
# rank-one curvature terms are outer products of sparse Jacobian rows, so
# the whole KKT stays sparse). The LDLᵀ factorization (LDLFactorizations)
# reports the inertia from the D pivots, driving the δw/δc regularization
# the same way the dense scaled-eigen path does.
function _fill_kkt_sparse!(
    cache::SparseKKTCache,
    m::IPMModel,
    st::IPMState,
    opts::IPMOptions,
    δw::Float64,
    δc::Float64,
)
    jm = m.jump
    n, mE = st.n, st.mE
    _ensure_sparse_kkt_scratch!(cache, m)
    fill!(cache.vals, 0.0)
    v = cache.vals
    pos = cache.pos
    sel = opts.barrier
    mu_w = cache.mu_w
    r1_w = cache.r1_w
    gvals = cache.gvals
    values_cached = cache.jac_valid && cache.jac_x == st.x
    _jump_barrier_weights!(
        mu_w,
        r1_w,
        gvals,
        m,
        st.x,
        st.mu,
        opts;
        skip_values=values_cached,
        rowsbar=cache.barrier_rows,
    )
    # equality-constraint curvature: the equality row weights are lamE
    @inbounds for i in 1:min(jm.neq, length(st.lamE))
        mu_w[jm.nineq + i] += st.lamE[i]
    end
    hvals = cache.hvals
    NonconvexCore.jump_hessian_lagrangian!(jm, hvals, st.x, m.jump_obj ? 1.0 : 0.0, mu_w)
    hp1 = cache.h_pos1
    hp2 = cache.h_pos2
    @inbounds for k in eachindex(hvals)
        p1 = hp1[k]
        p1 == 0 || (v[p1] += hvals[k])
        p2 = hp2[k]
        p2 == 0 || (v[p2] += hvals[k])
    end
    Jsp, Jt = _update_sparse_kkt_jacobian!(cache, m, st.x)
    if !isempty(cache.rank_pos)
        roff = cache.rank_off
        rpos = cache.rank_pos
        @inbounds for i in 1:jm.nineq
            wi = r1_w[i]
            wi == 0.0 && continue
            rng = nzrange(Jt, i)
            p = roff[i]
            for ia in rng
                va = wi * Jt.nzval[ia]
                for ib in rng
                    p += 1
                    v[rpos[p]] += va * Jt.nzval[ib]
                end
            end
        end
    else
        @inbounds for i in 1:jm.nineq
            r1_w[i] == 0.0 && continue
            rng = nzrange(Jt, i)
            for ia in rng
                a = Jt.rowval[ia]
                va = Jt.nzval[ia]
                for ib in rng
                    v[pos[(a, Jt.rowval[ib])]] += r1_w[i] * va * Jt.nzval[ib]
                end
            end
        end
    end
    ε = 1e-6
    strict_b =
        m.strict[] || all(
            i ->
                m.fixed_bounds[i] || (
                    (!isfinite(m.xl[i]) || st.x[i] - m.xl[i] > ε) &&
                    (!isfinite(m.xu[i]) || m.xu[i] - st.x[i] > ε)
                ),
            1:n,
        )
    @inbounds for i in 1:n
        v[pos[(i, i)]] += _jump_bound_curvature(m, st.x, i, st.mu, opts, strict_b) + δw
    end
    @inbounds for q in eachindex(cache.eq_src)
        val = Jsp.nzval[cache.eq_src[q]]
        v[cache.eq_pos1[q]] += val
        v[cache.eq_pos2[q]] += val
    end
    if m.linAeq !== nothing
        A = m.linAeq
        rowoff = n + jm.neq
        @inbounds for c in 1:size(A, 2)
            for k in nzrange(A, c)
                r = A.rowval[k]
                v[pos[(rowoff + r, c)]] += A.nzval[k]
                v[pos[(c, rowoff + r)]] += A.nzval[k]
            end
        end
    end
    @inbounds for i in 1:mE
        v[pos[(n + i, n + i)]] -= δc
    end
    # fixed CSC pattern preserving explicit structural zeros (diagonal
    # regularization slots and evaluator entries that happen to vanish)
    Kbuf = cache.Kbuf::SparseMatrixCSC{Float64,Int}
    copyto!(Kbuf.nzval, cache.vals)
    return Kbuf
end

function assemble_kkt_sparse!(
    m::IPMModel, st::IPMState, opts::IPMOptions, δw::Float64, δc::Float64
)
    jm = m.jump
    n, mE = st.n, st.mE
    sel = opts.barrier
    mu_w = zeros(jm.nineq + jm.neq)
    r1_w = zeros(jm.nineq + jm.neq)
    gvals = zeros(jm.nineq + jm.neq)
    _jump_barrier_weights!(mu_w, r1_w, gvals, m, st.x, st.mu, opts)
    @inbounds for i in 1:min(jm.neq, length(st.lamE))
        mu_w[jm.nineq + i] += st.lamE[i]
    end
    hvals = zeros(length(jm.hess_rows))
    NonconvexCore.jump_hessian_lagrangian!(jm, hvals, st.x, m.jump_obj ? 1.0 : 0.0, mu_w)
    # (1,1) entries: the sparse barrier Hessian + the sparse rank-one terms
    # + the bound diagonals + δw
    I = Int[]
    J = Int[]
    V = Float64[]
    @inbounds for k in eachindex(jm.hess_rows)
        a, b = jm.hess_rows[k], jm.hess_cols[k]
        push!(I, a)
        push!(J, b)
        push!(V, hvals[k])
        a != b && (push!(I, b); push!(J, a); push!(V, hvals[k]))
    end
    Jsp = NonconvexCore.jump_jacobian(jm, st.x)
    # the rank-one terms: the outer product of each active row's support
    # (CSC is column-major; iterate the rows through the transposed view)
    Jt = SparseMatrixCSC(Jsp')
    @inbounds for i in 1:jm.nineq
        r1_w[i] == 0.0 && continue
        rng = nzrange(Jt, i)
        for ia in rng
            a = Jt.rowval[ia]
            va = Jt.nzval[ia]
            for ib in rng
                b = Jt.rowval[ib]
                push!(I, a)
                push!(J, b)
                push!(V, r1_w[i] * va * Jt.nzval[ib])
            end
        end
    end
    ε = 1e-6
    strict_b =
        m.strict[] || all(
            i ->
                m.fixed_bounds[i] || (
                    (!isfinite(m.xl[i]) || st.x[i] - m.xl[i] > ε) &&
                    (!isfinite(m.xu[i]) || m.xu[i] - st.x[i] > ε)
                ),
            1:n,
        )
    @inbounds for i in 1:n
        push!(I, i)
        push!(J, i)
        push!(V, _jump_bound_curvature(m, st.x, i, st.mu, opts, strict_b) + δw)
    end
    # (1,2)/(2,1): the equality rows of the sparse Jacobian, then the
    # fixed-variable pins (identity rows in the linear equality block)
    Jeq = Jsp[(jm.nineq + 1):end, :]
    @inbounds for c in 1:size(Jeq, 2)
        for k in nzrange(Jeq, c)
            r = Jeq.rowval[k]
            push!(I, n + r)
            push!(J, c)
            push!(V, Jeq.nzval[k])
            push!(I, c)
            push!(J, n + r)
            push!(V, Jeq.nzval[k])
        end
    end
    if m.linAeq !== nothing
        A = m.linAeq
        rowoff = n + size(Jeq, 1)
        @inbounds for c in 1:size(A, 2)
            for k in nzrange(A, c)
                r = A.rowval[k]
                push!(I, rowoff + r)
                push!(J, c)
                push!(V, A.nzval[k])
                push!(I, c)
                push!(J, rowoff + r)
                push!(V, A.nzval[k])
            end
        end
    end
    # (2,2): -δc
    @inbounds for i in 1:mE
        push!(I, n + i)
        push!(J, n + i)
        push!(V, -δc)
    end
    N = n + mE
    return sparse(I, J, V, N, N)
end

# The LDLᵀ solve with the minimum-norm truncation on the D pivots at or
# below the numerical noise floor — the sparse equivalent of the dense
# scaled-eigen truncation, keeping the near-singular directions from
# amplifying the residual.
# The scaled KKT in the cached (column, row)-sorted triple order, built
# directly as a CSC (the sparse() constructor would re-sort the 15k+ triples
# per solve, ~1s at the case118 scale).
function _scaled_kkt_csc(cache::SparseKKTCache, s::AbstractVector)
    N = cache.N
    # LDLFactorizations expects only the upper triangle (row <= col). The
    # cache stores the full symmetric pattern for value fill/residuals; build
    # the upper-triangle CSC here (the pattern is already column/row sorted).
    up = [k for k in eachindex(cache.I) if cache.I[k] <= cache.J[k]]
    colptr = zeros(Int, N + 1)
    @inbounds for k in up
        colptr[cache.J[k] + 1] += 1
    end
    cumsum!(colptr, colptr)
    colptr .+= 1
    rows = Int[cache.I[k] for k in up]
    vals = Float64[cache.vals[k] / s[cache.I[k]] / s[cache.J[k]] for k in up]
    return Symmetric(SparseMatrixCSC(N, N, colptr, rows, vals))
end

function _ldl_truncated_solve!(sol::AbstractVector, F, rhs::AbstractVector, thresh::Float64)
    n = F.n
    y = rhs[F.P]
    Lp, Li, Lx, D = F.Lp, F.Li, F.Lx, F.d
    # forward solve L y = b with L stored by columns: scatter each solved entry
    # into the rows below it (gathering from unsolved entries is wrong)
    @inbounds for j in 1:n
        yj = y[j]
        for p in Lp[j]:(Lp[j + 1] - 1)
            y[Li[p]] -= Lx[p] * yj
        end
    end
    dmax = maximum(abs, D)
    @inbounds for j in 1:n
        if abs(D[j]) <= thresh * dmax
            y[j] = 0.0
        else
            y[j] /= D[j]
        end
    end
    @inbounds for j in n:-1:1
        for p in Lp[j]:(Lp[j + 1] - 1)
            y[j] -= Lx[p] * y[Li[p]]
        end
    end
    # y is in the factorization's permuted order: scatter back to the original
    # unknowns (the LDLFactorizations convention, b[P] = y)
    sol[F.P] .= y
    return sol
end

# Generic sparse KKT path for models that are not eligible for the cached
# pure-evaluator pattern (mixed JuMP/native models, native-only models,
# linear-inequality rows, relaxed penalties). The dense Hessian/Jacobian
# blocks are converted to sparse triplets, so the O(N³) dense factorization
# is avoided on large mixed/native models.
function _can_use_generic_sparse_kkt(m::IPMModel, opts::IPMOptions; slacked::Bool=false)
    # set/PSD constraints contribute dense semidefinite Hessians; keep the
    # dense path for them
    isempty(m.setcons) || return false
    return true
end

function _scaled_sparse_kkt_matrices(
    H::AbstractMatrix,
    J::AbstractMatrix,
    s::AbstractVector,
    δw::Float64,
    δc::Float64,
    n::Int,
    mE::Int,
    mI::Int;
    slacked::Bool=false,
    sval::AbstractVector=Float64[],
    mu::Float64=1.0,
)
    N = n + mE + mI
    If = Int[]
    Jf = Int[]
    Vf = Float64[]
    Iu = Int[]
    Ju = Int[]
    Vu = Float64[]
    add_sym! = (i::Int, j::Int, val::Float64) -> begin
        val == 0.0 && return nothing
        val2 = val / (s[i] * s[j])
        push!(If, i)
        push!(Jf, j)
        push!(Vf, val2)
        if i != j
            push!(If, j)
            push!(Jf, i)
            push!(Vf, val2)
        end
        if i <= j
            push!(Iu, i)
            push!(Ju, j)
            push!(Vu, val2)
        else
            push!(Iu, j)
            push!(Ju, i)
            push!(Vu, val2)
        end
    end
    if H isa SparseMatrixCSC
        @inbounds for col in 1:n
            for p in nzrange(H, col)
                row = H.rowval[p]
                row <= col || continue
                add_sym!(row, col, H.nzval[p])
            end
        end
        @inbounds for i in 1:n
            add_sym!(i, i, δw)
        end
    else
        @inbounds for j in 1:n
            for i in 1:j
                val = H[i, j]
                i == j && (val += δw)
                add_sym!(i, j, val)
            end
        end
    end
    mcon = size(J, 1)
    if J isa SparseMatrixCSC
        @inbounds for j in 1:n
            for p in nzrange(J, j)
                r = J.rowval[p]
                add_sym!(j, n + r, J.nzval[p])
            end
        end
    else
        @inbounds for j in 1:n
            for r in 1:mcon
                val = J[r, j]
                val == 0.0 && continue
                add_sym!(j, n + r, val)
            end
        end
    end
    @inbounds for i in 1:mE
        add_sym!(n + i, n + i, -δc)
    end
    @inbounds for i in 1:mI
        d = -δc - (slacked ? sval[i]^2 / mu : 0.0)
        add_sym!(n + mE + i, n + mE + i, d)
    end
    Kfull = sparse(If, Jf, Vf, N, N)
    Kupper = sparse(Iu, Ju, Vu, N, N)
    return Kfull, Kupper
end

function solve_kkt_sparse_generic!(
    st::IPMState, m::IPMModel, opts::IPMOptions; δc0::Float64=1e-8
)
    n, mE = st.n, st.mE
    _ensure_ipm_jacobian!(st)
    assemble_jacobian!(st, m)
    H = zeros(n, n)
    _assemble_kkt_hessian_dense!(H, m, st, opts)
    δc = δc0
    δw = 1e-10
    for trial in 1:14
        diagK = Vector{Float64}(undef, n + mE)
        @inbounds for i in 1:n
            diagK[i] = H[i, i] + δw
        end
        @inbounds for i in 1:mE
            diagK[n + i] = -δc
        end
        svec = sqrt.(max.(abs.(diagK), 1e-20))
        Kfull, Kupper = _scaled_sparse_kkt_matrices(
            H, st.J, svec, δw, δc, n, mE, 0; slacked=false
        )
        okf = try
            F = LDLFactorizations.ldl(Symmetric(Kupper))
            D = F.d
            dmax = maximum(abs, D)
            npos = count(>(1e-12 * dmax), D)
            nneg = count(<(-1e-12 * dmax), D)
            if npos == n &&
                npos + nneg == size(Kupper, 1) &&
                minimum(abs, D) > _SPARSE_PIVOT_RATIO * dmax
                rhs_s = st.rhs ./ svec
                sols = zeros(length(rhs_s))
                _ldl_truncated_solve!(sols, F, rhs_s, 1e-14)
                for _ in 1:2
                    r = rhs_s .- Kfull * sols
                    norm(r) <= 1e-12 * max(norm(rhs_s), 1.0) && break
                    corr = zeros(length(rhs_s))
                    _ldl_truncated_solve!(corr, F, r, 1e-14)
                    sols .+= corr
                end
                relres = norm(Kfull * sols - rhs_s) / max(norm(rhs_s), 1.0)
                if isfinite(relres) && relres <= 1e-8
                    st.sol .= sols ./ svec
                    true
                else
                    false
                end
            else
                false
            end
        catch
            false
        end
        okf && return true
        δc *= 10.0
        δw = max(δw * 100.0, 1e-4)
    end
    return false
end

# Build (once per cache) the symmetric MUMPS pattern and diagonal slot maps
# from the fixed sparse KKT cache. The unslacked normal equations have no
# explicit slack block; the equality diagonal carries the dual regularization
# and the primal diagonal carries the inertia-controlling primal shift.
function _get_uns_mumps_ws!(cache::SparseKKTCache, n::Int, mE::Int, K::SparseMatrixCSC)
    if cache.mumps_ws === nothing
        irn = Int32[]
        jcn = Int32[]
        kpos = Int[]
        pd = Int[]
        ed = Int[]
        N = cache.N
        @inbounds for col in 1:N
            for p in nzrange(K, col)
                row = K.rowval[p]
                if row >= col
                    push!(irn, Int32(row))
                    push!(jcn, Int32(col))
                    push!(kpos, p)
                end
                if row == col
                    row <= n ? push!(pd, p) : push!(ed, p)
                end
            end
        end
        length(pd) == n && length(ed) == mE || return nothing
        ws = _MumpsWorkspace(N, irn, jcn)
        cache.mumps_irn = irn
        cache.mumps_jcn = jcn
        cache.mumps_K_pos = kpos
        cache.mumps_primal_diag = pd
        cache.mumps_eq_diag = ed
        cache.mumps_ws = ws
        cache.mumps_valid = false
    end
    ws = cache.mumps_ws::_MumpsWorkspace
    ws.initialized || _mumps_initialize!(ws)
    return ws
end

function _uns_mumps_load_values!(
    cache::SparseKKTCache, ws::_MumpsWorkspace, K::SparseMatrixCSC
)
    @inbounds for i in eachindex(cache.mumps_K_pos)
        ws.a[i] = K.nzval[cache.mumps_K_pos[i]]
    end
    return ws
end

function _uns_mumps_solve_checked!(
    st::IPMState, K::SparseMatrixCSC, ws::_MumpsWorkspace, cache::SparseKKTCache
)
    N = length(st.rhs)
    sol = cache.mumps_sol
    ok = _mumps_solve!(ws, st.rhs, sol)
    ok && all(isfinite, sol) || return false, Inf
    res = cache.mumps_res
    corr = cache.mumps_corr
    rhs_norm = maximum(abs, st.rhs; init=0.0)
    ratio = function ()
        mul!(res, K, sol)
        @inbounds for i in eachindex(res)
            res[i] = st.rhs[i] - res[i]
        end
        rn = maximum(abs, res; init=0.0)
        sn = maximum(abs, sol; init=0.0)
        return (rhs_norm + sn == 0.0) ? rn : rn / (min(sn, 1e6 * rhs_norm) + rhs_norm)
    end
    rel = ratio()
    steps = 0
    tol = 1e-8
    while steps < 10 && isfinite(rel) && rel > tol
        previous = rel
        if _mumps_solve!(ws, res, corr) && all(isfinite, corr)
            @inbounds for i in eachindex(sol)
                sol[i] += corr[i]
            end
            steps += 1
            rel = ratio()
            isfinite(rel) && 0.999999999 * previous < rel && break
        else
            break
        end
    end
    copyto!(st.sol, sol)
    return (isfinite(rel) && rel <= tol), rel
end

# MUMPS-based sparse KKT solve mirroring the slacked path: zero initial
# regularization, a small dual shift only when singular/missing-negative
# inertia, and primal-shift escalation to recover the (n, mE) inertia.
function _solve_kkt_sparse_mumps!(
    st::IPMState, m::IPMModel, opts::IPMOptions, cache::SparseKKTCache, δc0::Float64
)
    n, mE = st.n, st.mE
    K = _fill_kkt_sparse!(cache, m, st, opts, 0.0, 0.0)
    ws = _get_uns_mumps_ws!(cache, n, mE, K)
    ws === nothing && return false
    δw = 0.0
    δc = 0.0
    previous_primal = ws.prev_primal_reg
    dual_active = false
    pivtol = 1e-6
    piv_tried = false
    _mumps_set_pivtol!(ws, pivtol)
    cache.mumps_valid = false
    for attempt in 1:80
        _uns_mumps_load_values!(cache, ws, K)
        status = _mumps_factorize!(ws)
        status === :error && return false
        if status === :singular
            pos, neg, zero = 0, 0, cache.N
            singular = true
            missing_neg = true
            missing_pos = true
        else
            pos, neg, zero = _mumps_inertia(ws)
            singular = zero > 0
            missing_neg = neg < mE
            missing_pos = pos < n
            if pos == n && neg == mE && zero == 0
                ok_sol, rel = _uns_mumps_solve_checked!(st, K, ws, cache)
                if ok_sol || (isfinite(rel) && rel <= 1e-5 && piv_tried)
                    δw > 0.0 && (ws.prev_primal_reg = δw)
                    cache.mumps_valid = true
                    opts.verbose &&
                        attempt > 1 &&
                        println(
                            "  uns mumps KKT attempt=",
                            attempt,
                            " relres=",
                            rel,
                            " pw=",
                            δw,
                            " dc=",
                            δc,
                        )
                    return true
                end
                if !piv_tried && pivtol < 1e-1 - eps(Float64)
                    pivtol = min(1e-1, max(pivtol * 10.0, 1e-6))
                    _mumps_set_pivtol!(ws, pivtol)
                    piv_tried = true
                    continue
                end
                if isfinite(rel) && rel <= 1e-5
                    δw > 0.0 && (ws.prev_primal_reg = δw)
                    cache.mumps_valid = true
                    opts.verbose &&
                        attempt > 1 &&
                        println(
                            "  uns mumps KKT attempt=",
                            attempt,
                            " relres=",
                            rel,
                            " pw=",
                            δw,
                            " dc=",
                            δc,
                        )
                    return true
                end
                singular = true
                missing_neg = false
                missing_pos = true
            end
        end
        dual_added = false
        dual_value = δc0 > 0.0 ? 1e-8 * st.mu^0.25 : 0.0
        if (singular || missing_neg) && !dual_active && dual_value > 0.0
            δc = dual_value
            dual_active = true
            dual_added = true
            @inbounds for p in cache.mumps_eq_diag
                K.nzval[p] -= δc
            end
            piv_tried = false
            pivtol = 1e-6
            _mumps_set_pivtol!(ws, pivtol)
        end
        if missing_pos || !dual_added
            old_δw = δw
            if δw == 0.0
                δw = previous_primal == 0.0 ? 1e-4 : max(1e-20, previous_primal / 3.0)
            elseif previous_primal == 0.0 || attempt > 8
                δw *= 100.0
            else
                δw *= 8.0
            end
            δw > 1e20 && return false
            dδw = δw - old_δw
            @inbounds for p in cache.mumps_primal_diag
                K.nzval[p] += dδw
            end
            piv_tried = false
            pivtol = 1e-6
            _mumps_set_pivtol!(ws, pivtol)
        end
    end
    return false
end

function solve_kkt_sparse!(st::IPMState, m::IPMModel, opts::IPMOptions; δc0::Float64=1e-8)
    n = st.n
    δc = δc0
    δw = 1e-10
    cache = if m.kkt_cache === nothing
        c = _sparse_kkt_cache(m, st)
        m.kkt_cache = c
        c
    else
        m.kkt_cache::SparseKKTCache
    end
    # MUMPS is the preferred symmetric-indefinite backend (same path as the
    # slacked solver); fall back to the scaled LDL solve if unavailable or
    # factorization fails.
    try
        _solve_kkt_sparse_mumps!(st, m, opts, cache, δc0) && return true
    catch
    end
    for trial in 1:14
        K = _fill_kkt_sparse!(cache, m, st, opts, δw, δc)
        # diagonal-congruent scaling (inertia-invariant): the unscaled
        # pivots span ~1e-8 (the δc block) to ~1e10 (the barrier curvature),
        # which triggers the factorization's pivot regularization and
        # mangles the equality-multiplier directions
        s = Vector(sqrt.(max.(abs.(diag(K)), 1e-20)))
        Ks = _scaled_kkt_csc(cache, s)
        F = cache.F
        okf = try
            LDLFactorizations.ldl_factorize!(Ks, F)
            true
        catch
            false
        end
        if okf
            D = F.d # the diagonal vector (F.D is a Diagonal matrix)
            dmax = maximum(abs, D)
            npos = count(>(1e-12 * dmax), D)
            nneg = count(<(-1e-12 * dmax), D)
            if npos == n && npos + nneg == size(K, 1)
                # pivot-range check: reject near-singular factorizations and
                # escalate the regularization instead of truncating into noise
                dmin = minimum(abs, D)
                if dmin > _SPARSE_PIVOT_RATIO * dmax
                    rhs_s = st.rhs ./ s
                    sols = zeros(length(rhs_s))
                    _ldl_truncated_solve!(sols, F, rhs_s, 1e-14)
                    # a couple of iterative-refinement steps with the same
                    # factorization (cheap relative to refactorizing)
                    for _ in 1:2
                        r = rhs_s .- Ks * sols
                        norm(r) <= 1e-12 * max(norm(rhs_s), 1.0) && break
                        corr = zeros(length(rhs_s))
                        _ldl_truncated_solve!(corr, F, r, 1e-14)
                        sols .+= corr
                    end
                    # reject numerically unreliable solves (the scaled KKT
                    # can be very ill-conditioned); escalate or fall back dense
                    relres = norm(Ks * sols - rhs_s) / max(norm(rhs_s), 1.0)
                    if isfinite(relres) && relres <= 1e-8
                        st.sol .= sols ./ s
                        return true
                    end
                end
            end
        end
        δc *= 10.0
        δw = max(δw * 100.0, 1e-4)
    end
    return false
end

function solve_kkt_dense!(
    st::IPMState, m::IPMModel, opts::IPMOptions; δc0::Float64=1e-8, keep_rhs::Bool=false
)
    n = st.n
    δc = δc0
    # δw escalates together with δc: structural null directions in the
    # barrier Hessian (variables without objective or constraint curvature)
    # can only be regularized by δw, so a δc-only trial loop would reject
    # the same inertia on every trial and burn an assembly per retry
    δw = 1e-10
    rhs0 = keep_rhs ? copy(st.rhs) : nothing
    for trial in 1:14
        assemble_kkt_dense!(st, m, opts, δw, δc)
        rhs0 === nothing || copyto!(st.rhs, rhs0)
        _scaled_eigen_kkt_solve!(st, n) && return true
        δc *= 10.0
        δw = max(δw * 100.0, 1e-4)
    end
    return false
end

function _eigen_solve!(sol, V, vals, rhs)
    y = V' * rhs
    @inbounds for i in eachindex(y)
        y[i] = abs(vals[i]) < 1e-14 ? 0.0 : y[i] / vals[i]
    end
    mul!(sol, V, y)
    return sol
end

# ---------------------------------------------------------------------------
# Krylov (matrix-free) KKT operator
# ---------------------------------------------------------------------------

# Implicit KKT operator for preconditioned MINRES (primal barrier form).
mutable struct KKTLinearOp
    m::IPMModel
    st::IPMState
    opts::IPMOptions
    δw::Float64
    δc::Float64
    precond::Vector{Float64}
    Jfull::Any # cached evaluator Jacobian (JuMP models)
    Jeq::Any    # cached equality Jacobian (JuMP models)
end

function KKTLinearOp(m::IPMModel, st::IPMState, opts::IPMOptions, δw::Float64, δc::Float64)
    n, mE = st.n, st.mE
    d = fill(max(δc, 1.0), n + mE)
    for i in 1:n
        d[i] = max(δw, 1.0)
    end
    Jfull = m.jump === nothing ? nothing : Matrix(NonconvexCore.jump_jacobian(m.jump, st.x))
    Jeq = m.jump === nothing ? nothing : _jump_eq_jacobian(m, st.x)
    return KKTLinearOp(m, st, opts, δw, δc, d, Jfull, Jeq)
end

Base.size(op::KKTLinearOp) = (op.st.n + op.st.mE, op.st.n + op.st.mE)
Base.size(op::KKTLinearOp, d::Int) = size(op)[d]
Base.eltype(::KKTLinearOp) = Float64

function LinearAlgebra.mul!(y, op::KKTLinearOp, u)
    m = op.m
    st = op.st
    n, mE = st.n, st.mE
    dx = view(u, 1:n)
    dλ = view(u, (n + 1):(n + mE))
    yx = view(y, 1:n)
    yλ = view(y, (n + 1):(n + mE))
    # (1,1): Hessian of the barrier objective times dx — the scalar part
    # (objective, relaxed penalties, inequality/bound barriers) through AD,
    # the set barriers through the analytic oracle Hessian products (their
    # matrix-free/trace-estimated values are not AD-differentiable)
    if m.jump !== nothing
        _jump_barrier_hessprod!(yx, m, st.x, dx, st.mu, op.opts; J=op.Jfull)
    else
        hvp!(
            yx,
            z -> _scalar_barrier_objective(m, z, st.mu, op.opts; include_linear=false),
            st.x,
            dx,
        )
        _linear_ineq_barrier_hprod!(yx, m, st.x, dx, st.mu, op.opts)
    end
    for (k, (c, set, mode)) in enumerate(m.setcons)
        effm = _eff_mode(mode, st.mu, op.opts)
        bar = similar(yx)
        sd_barrier_hess_x_prod!(
            bar, c, set, st.x, dx, Val(effm), op.opts.barrier.sd_type, op.opts
        )
        yx .+= st.mu .* bar
    end
    yx .+= _eq_lagrangian_hvp(m, st.x, st.lamE, dx)
    yx .+= op.δw .* dx
    # (1,2): J_E' dλ
    offset = 1
    if m.jump !== nothing
        Jeq = op.Jeq::Matrix{Float64}
        mul!(yx, Jeq', dλ, 1.0, 1.0)
    else
        for (k, c) in enumerate(m.nleqs)
            d = getdim(c)
            jtprod!(yx, c, st.x, view(dλ, offset:(offset + d - 1)))
            offset += d
        end
        if m.linAeq !== nothing
            mul!(yx, m.linAeq', view(dλ, offset:(offset + size(m.linAeq, 1) - 1)), 1.0, 1.0)
            offset += size(m.linAeq, 1)
        end
    end
    # (2,1): J_E dx
    offset = 1
    if m.jump !== nothing
        Jeq = op.Jeq::Matrix{Float64}
        mul!(yλ, Jeq, dx)
    else
        for (k, c) in enumerate(m.nleqs)
            d = getdim(c)
            v = jacprod(c, st.x, dx)
            yλ[offset:(offset + d - 1)] .= v
            offset += d
        end
        if m.linAeq !== nothing
            mul!(view(yλ, offset:(offset + size(m.linAeq, 1) - 1)), m.linAeq, dx)
            offset += size(m.linAeq, 1)
        end
    end
    # (2,2)
    @inbounds for i in 1:mE
        yλ[i] -= op.δc * dλ[i]
    end
    return y
end

# Diagonal preconditioner applied by division (MINRES SPD preconditioner).
struct KKTDiagPrecond
    d::Vector{Float64}
end
function LinearAlgebra.ldiv!(y::AbstractVector, P::KKTDiagPrecond, x::AbstractVector)
    @inbounds for i in eachindex(y, x, P.d)
        y[i] = x[i] / P.d[i]
    end
    return y
end
function LinearAlgebra.ldiv!(P::KKTDiagPrecond, x::AbstractVector)
    @inbounds for i in eachindex(x, P.d)
        x[i] /= P.d[i]
    end
    return x
end
Base.size(P::KKTDiagPrecond) = (length(P.d), length(P.d))
Base.size(P::KKTDiagPrecond, d::Int) = size(P)[d]

# Block preconditioner for the KKT MINRES: the (1,1) block is factorized
# exactly (the barrier curvature dominates the ill-conditioning), the (2,2)
# block keeps the diagonal approximation (λ/s scaling included).
struct KKTBlockPrecond
    F::Cholesky{Float64,Matrix{Float64}}
    d2::Vector{Float64}
    n::Int
end

function KKTBlockPrecond(H::Matrix{Float64}, d2::AbstractVector{Float64}, n::Int)
    F = nothing
    for shift in (1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1.0)
        F = try
            cholesky(Symmetric(H) + shift * I)
        catch
            nothing
        end
        F === nothing || break
    end
    F === nothing && return nothing
    return KKTBlockPrecond(F, d2, n)
end

function LinearAlgebra.ldiv!(y::AbstractVector, P::KKTBlockPrecond, x::AbstractVector)
    n = P.n
    copyto!(view(y, 1:n), P.F \ view(x, 1:n))
    @inbounds for i in (n + 1):length(x)
        y[i] = x[i] / P.d2[i - n]
    end
    return y
end
function LinearAlgebra.ldiv!(P::KKTBlockPrecond, x::AbstractVector)
    y = P \ x
    copyto!(x, y)
    return x
end
Base.size(P::KKTBlockPrecond) = (P.n + length(P.d2), P.n + length(P.d2))
Base.size(P::KKTBlockPrecond, d::Int) = size(P)[d]

# Solve the KKT system with preconditioned MINRES, increasing the
# regularization when the solve stalls.
function solve_kkt_krylov!(st::IPMState, m::IPMModel, opts::IPMOptions)
    δc = 1e-8
    δw = 1e-10
    for trial in 1:6
        op = KKTLinearOp(m, st, opts, δw, δc)
        prec = if st.n + st.mE <= 1500
            H = if m.jump !== nothing
                _jump_barrier_hessian!(zeros(st.n, st.n), m, st.x, st.mu, opts)
            else
                Hsc = value_hessian(
                    z -> _scalar_barrier_objective(m, z, st.mu, opts; include_linear=false),
                    st.x,
                )
                _add_linear_ineq_barrier_hessian!(Hsc, m, st.x, st.mu, opts)
                Hsc
            end
            for (k, (c, set, mode)) in enumerate(m.setcons)
                Hh = similar(H)
                sd_barrier_hess_x!(
                    Hh,
                    c,
                    set,
                    st.x,
                    Val(_eff_mode(mode, st.mu, opts)),
                    opts.barrier.sd_type,
                    opts,
                )
                H .+= st.mu .* Hh
            end
            _add_eq_lagrangian_hessian!(H, m, st.x, st.lamE)
            @inbounds for i in 1:st.n
                H[i, i] += δw
            end
            bp = KKTBlockPrecond(H, view(op.precond, (st.n + 1):(st.n + st.mE)), st.n)
            bp === nothing ? KKTDiagPrecond(op.precond) : bp
        else
            KKTDiagPrecond(op.precond)
        end
        sol, stats = Krylov.minres(
            op,
            st.rhs;
            M=prec,
            ldiv=true,
            rtol=opts.krylov_tol,
            atol=opts.krylov_tol,
            itmax=opts.krylov_maxiter,
            verbose=0,
        )
        if stats.solved
            st.sol .= sol
            return true
        end
        δc *= 100.0
        δw = max(δw, 1e-10 * δc)
    end
    return false
end

# Solution views: (dx, dλE) = (sol[1:n], sol[n+1:end]).
_dx(st::IPMState) = view(st.sol, 1:st.n)
_dlam(st::IPMState) = view(st.sol, (st.n + 1):(st.n + st.mE))
