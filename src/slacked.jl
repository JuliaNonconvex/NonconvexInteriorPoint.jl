# Slacked (Ipopt-style) mode: inequality constraints are rewritten with
# explicit slack variables, `c_I(x) + s = 0`, `s ≥ 0`, with the slack barrier
# `-μ Σ ln sᵢ`. Which inequalities are slacked is selected per constraint by
# [`BarrierSelection`](@ref): the remaining inequalities stay in the
# (possibly typed) barrier together with the bounds and the set (PSD)
# constraints. Only the slacked inequality Jacobians enter the KKT system
# (they are part of the extended equality set).
#
# The KKT system is the slack-eliminated Ipopt form in (dx, dλ):
#
#   [ H + Σx + δw I     J'                ] [dx ]   [ rhs_x ]
#   [ J               -δc I - diag(s²/μ) ] [dλ ] = [ rhs_λ ]
#
# with J = [J_E; J_I(slacked)], diag(s²/μ) on the slacked rows only,
#
#   rhs_x = -(g + J'λ),   rhs_λ = [ -cE ; -cI + s²λI/μ - 2s ],
#
# and the slack step recovered as `ds = -(s²/μ) dλI - (s²λI/μ - s)`.

mutable struct SlackedState
    n::Int
    mE::Int
    mI::Int
    x::Vector{Float64}
    s::Vector{Float64}
    lamE::Vector{Float64} # the equality row multipliers yE (unrestricted)
    lamI::Vector{Float64} # the slacked inequality row multipliers yI (unrestricted)
    zS::Vector{Float64}   # the slack bound duals (> 0)
    zL::Vector{Float64}   # the lower x-bound duals (>= 0; 0 where unbounded)
    zU::Vector{Float64}   # the upper x-bound duals (>= 0; 0 where unbounded)
    gf::Vector{Float64} # the objective gradient in x (no barrier terms)
    cE::Vector{Float64}
    cI::Vector{Float64} # slacked ineq rows only
    J::Matrix{Float64} # (mE + mI) × n
    f::Float64
    mu::Float64
    last_E::Float64 # previous barrier KKT error (stagnation detection)
    K::Matrix{Float64}  # the condensed (n + mE) system
    rhs::Vector{Float64}
    sol::Vector{Float64}
    vals::Vector{Float64}
    V::Matrix{Float64}
end

function SlackedState(m::IPMModel, x::Vector{Float64}, s::Vector{Float64}, mu::Float64)
    n = m.n
    mE = NonconvexInteriorPoint.mE(m)
    mI = length(s)
    N = n + mE
    st = SlackedState(
        n,
        mE,
        mI,
        copy(x),
        copy(s),
        zeros(mE),
        zeros(mI),
        zeros(mI),
        zeros(n),
        zeros(n),
        zeros(n),
        zeros(mE),
        zeros(mI),
        zeros(mE + mI, n),
        0.0,
        mu,
        Inf,
        zeros(N, N),
        zeros(N),
        zeros(N),
        zeros(N),
        zeros(N, N),
    )
    return st
end

# Per-inequality masks: true = slacked (excluded from the barrier).
_nl_slacked(m::IPMModel) = .!m.nlineq_barrier
_lin_slacked(m::IPMModel) = .!m.lin_ineq_barrier
function n_slacked_rows(m::IPMModel)
    return count(!, ineq_barrier_rows(m))
end

# ---------------------------------------------------------------------------
# Barrier and Lagrangian evaluations (barriered inequalities included)
# ---------------------------------------------------------------------------

function slacked_barrier_value(
    m::IPMModel, x::AbstractVector, s::AbstractVector, mu::Float64, opts::IPMOptions
)
    f = _aug_objective(m, x)
    isfinite(f) || return Inf
    any(<=(0.0), s) && return Inf
    sel = opts.barrier
    φ = f - mu * (isempty(s) ? 0.0 : sum(log, s))
    ε = 1e-6
    # barriered inequality values
    ineq_vals = if m.jump !== nothing
        jm = m.jump
        nji = m.n_jump_ineq
        g = zeros(jm.nineq + jm.neq)
        NonconvexCore.jump_constraint_values!(jm, g, x)
        rowsbar = ineq_barrier_rows(m)
        vcat(
            g[findall(rowsbar)],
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
    else
        vcat(
            [_vec(c(x)) for (k, c) in enumerate(m.nlineqs) if m.nlineq_barrier[k]]...,
            if (m.linAineq === nothing || !any(m.lin_ineq_barrier))
                Float64[]
            else
                (v=m.linAineq * x .- m.linbineq; v[m.lin_ineq_barrier])
            end,
        )
    end
    bounds_feasible = true
    feasible = all(v -> v <= -ε, ineq_vals)
    if sel.box
        @inbounds for i in 1:m.n
            m.fixed_bounds[i] && continue
            isfinite(m.xl[i]) &&
                (x[i] - m.xl[i] <= ε && (bounds_feasible=false; feasible=false))
            isfinite(m.xu[i]) &&
                (m.xu[i] - x[i] <= ε && (bounds_feasible=false; feasible=false))
        end
    end
    if m.strict[] || feasible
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
        for v in ineq_vals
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
    for (k, (c, set, mode)) in enumerate(m.setcons)
        bv = sd_barrier_value_c(
            c, set, x, Val(_eff_mode(mode, mu, opts)), sel.sd_type, opts
        )
        isfinite(bv) || return Inf
        φ += mu * bv
    end
    return φ
end

_slacked_barrier_closure(m, s, mu, opts) = x -> slacked_barrier_value(m, x, s, mu, opts)

# Barrier gradient in x (adjoint-based: no inequality Jacobians, only the
# objective pullback, the bound diagonals, the barriered-inequality adjoints
# and the set-barrier adjoints).
function slacked_barrier_gradient!(
    g::AbstractVector,
    m::IPMModel,
    x::AbstractVector,
    s::AbstractVector,
    mu::Float64,
    opts::IPMOptions,
)
    if m.jump !== nothing
        return _jump_barrier_gradient!(g, m, x, mu, opts)
    end
    _, gobj = value_gradient(_aug_obj_closure(m), x)
    gobj === nothing ? fill!(g, 0.0) : copyto!(g, gobj)
    sel = opts.barrier
    ε = 1e-6
    ineq_vals = vcat(
        [_vec(c(x)) for (k, c) in enumerate(m.nlineqs) if m.nlineq_barrier[k]]...,
        if (m.linAineq === nothing || !any(m.lin_ineq_barrier))
            Float64[]
        else
            (v=m.linAineq * x .- m.linbineq; v[m.lin_ineq_barrier])
        end,
    )
    feasible = all(v -> v <= -ε, ineq_vals)
    if sel.box
        @inbounds for i in 1:m.n
            isfinite(m.xl[i]) && (x[i] - m.xl[i] <= ε && (feasible = false))
            isfinite(m.xu[i]) && (m.xu[i] - x[i] <= ε && (feasible = false))
        end
    end
    if !(m.strict[] || feasible)
        _, gext = value_gradient(_slacked_barrier_closure(m, s, mu, opts), x)
        gext === nothing ? fill!(g, 0.0) : copyto!(g, gext)
        return g
    end
    for (k, c) in enumerate(m.nlineqs)
        m.nlineq_barrier[k] || continue
        v = _vec(c(x))
        w = -_scalar_barrier_deriv.(-v, mu, sel.ineq_type)
        jtprod!(g, c, x, w)
    end
    if m.linAineq !== nothing && any(.!m.lin_ineq_barrier)
        v = m.linAineq * x .- m.linbineq
        mask = m.lin_ineq_barrier
        w = -_scalar_barrier_deriv.(-v[mask], mu, sel.ineq_type)
        mul!(g, m.linAineq[mask, :]', w, 1.0, 1.0)
    end
    if sel.box
        @inbounds for i in 1:m.n
            if isfinite(m.xl[i])
                g[i] += _scalar_barrier_deriv(x[i] - m.xl[i], mu, sel.box_type)
            end
            if isfinite(m.xu[i])
                g[i] -= _scalar_barrier_deriv(m.xu[i] - x[i], mu, sel.box_type)
            end
        end
    end
    for (k, (c, set, mode)) in enumerate(m.setcons)
        effm = _eff_mode(mode, mu, opts)
        grad = similar(g)
        sd_barrier_grad_x!(grad, c, set, x, Val(effm), sel.sd_type, opts)
        g .+= mu .* grad
    end
    return g
end

# Lagrangian closure over the equality constraints and the slacked
# inequalities (their multipliers come from the extended equality set).
# Whether the native slacked-Lagrangian part carries anything.
function _has_native_slacked_lagrangian(m::IPMModel)
    m.jump === nothing && return true
    m.jump_obj || return true
    !isempty(m.relaxed_eqs) && return true
    !isempty(m.relaxed_ineqs) && return true
    nji, nje = m.n_jump_ineq, m.n_jump_eq
    for c in m.nleqs[(nje > 0 ? 2 : 1):end]
        return true
    end
    for (k, c) in enumerate(m.nlineqs)
        (nji > 0 ? k > 1 : true) && !m.nlineq_barrier[k] && return true
    end
    return false
end

# The native part of the slacked Lagrangian (mixed models): the objective
# and relaxed penalties when not JuMP-backed, the native equality
# multiplier terms, and the native slacked-inequality multiplier terms.
# The λ vectors carry the JuMP rows first (λE: jump eq rows; λI: jump
# slacked rows).
function _native_slacked_lagrangian_value(
    m::IPMModel, x::AbstractVector, lamE::AbstractVector, lamI::AbstractVector
)
    nji, nje = m.n_jump_ineq, m.n_jump_eq
    L = if m.jump_obj
        φ = 0.0
        for c in m.relaxed_eqs
            v = c(x)
            φ += (m.rho / 2) * sum(abs2, v)
        end
        for c in m.relaxed_ineqs
            v = c(x)
            φ += (m.rho / 2) * sum(abs2, max.(v, 0.0))
        end
        φ
    else
        _aug_objective(m, x)
    end
    offsetE = nje + 1
    for c in m.nleqs[(nje > 0 ? 2 : 1):end]
        d = getdim(c)
        L += dot(view(lamE, offsetE:(offsetE + d - 1)), _vec(c(x)))
        offsetE += d
    end
    n_jump_sl = m.nlineq_barrier[1] ? 0 : nji
    offsetI = n_jump_sl + 1
    for (k, c) in enumerate(m.nlineqs)
        (nji > 0 ? k > 1 : true) && !m.nlineq_barrier[k] || continue
        d = getdim(c)
        L += dot(view(lamI, offsetI:(offsetI + d - 1)), _vec(c(x)))
        offsetI += d
    end
    return L
end

function _slacked_lagrangian(m::IPMModel, lamE::AbstractVector, lamI::AbstractVector)
    return function (x)
        L = _aug_objective(m, x)
        offsetE = 1
        for (k, c) in enumerate(m.nleqs)
            d = getdim(c)
            L += dot(view(lamE, offsetE:(offsetE + d - 1)), _vec(c(x)))
            offsetE += d
        end
        offsetI = 1
        for (k, c) in enumerate(m.nlineqs)
            m.nlineq_barrier[k] && continue
            d = getdim(c)
            L += dot(view(lamI, offsetI:(offsetI + d - 1)), _vec(c(x)))
            offsetI += d
        end
        return L
    end
end

# Evaluate the equality constraints (all rows) and the slacked inequality
# rows into preallocated vectors.
function eval_slacked_cons!(
    cE::AbstractVector, cI::AbstractVector, m::IPMModel, x::AbstractVector
)
    if m.jump !== nothing
        # the evaluator computes the JuMP rows in one pass (they come first
        # in the layout); the native rows follow through their closures
        jm = m.jump
        nji, nje = m.n_jump_ineq, m.n_jump_eq
        g = zeros(jm.nineq + jm.neq)
        NonconvexCore.jump_constraint_values!(jm, g, x)
        nje > 0 && copyto!(view(cE, 1:jm.neq), view(g, (jm.nineq + 1):(jm.nineq + jm.neq)))
        rowsbar = ineq_barrier_rows(m)
        rows = [i for i in 1:jm.nineq if !rowsbar[i]]
        nji > 0 && copyto!(view(cI, 1:length(rows)), view(g, rows))
        offset = nje + 1
        for c in m.nleqs[(nje > 0 ? 2 : 1):end]
            v = _vec(c(x))
            d = length(v)
            copyto!(view(cE, offset:(offset + d - 1)), v)
            offset += d
        end
        if m.linAeq !== nothing
            r = offset:(offset + size(m.linAeq, 1) - 1)
            mul!(view(cE, r), m.linAeq, x)
            view(cE, r) .-= m.linbeq
        end
        offset = length(rows) + 1
        for (k, c) in enumerate(m.nlineqs)
            (nji > 0 ? k > 1 : true) && !m.nlineq_barrier[k] || continue
            v = _vec(c(x))
            d = length(v)
            copyto!(view(cI, offset:(offset + d - 1)), v)
            offset += d
        end
        if m.linAineq !== nothing && any(.!m.lin_ineq_barrier)
            mask = m.lin_ineq_barrier
            v = m.linAineq * x .- m.linbineq
            r = offset:(offset + count(!, mask) - 1)
            copyto!(view(cI, r), v[.!mask])
        end
        return nothing
    end
    # eq rows (all)
    offset = 1
    for c in m.nleqs
        v = _vec(c(x))
        d = length(v)
        copyto!(view(cE, offset:(offset + d - 1)), v)
        offset += d
    end
    if m.linAeq !== nothing
        r = (offset):(offset + size(m.linAeq, 1) - 1)
        mul!(view(cE, r), m.linAeq, x)
        view(cE, r) .-= m.linbeq
        offset += size(m.linAeq, 1)
    end
    # slacked ineq rows
    offset = 1
    for (k, c) in enumerate(m.nlineqs)
        m.nlineq_barrier[k] && continue
        v = _vec(c(x))
        d = length(v)
        copyto!(view(cI, offset:(offset + d - 1)), v)
        offset += d
    end
    if m.linAineq !== nothing && any(.!m.lin_ineq_barrier)
        mask = m.lin_ineq_barrier
        v = m.linAineq * x .- m.linbineq
        r = offset:(offset + count(!, mask) - 1)
        copyto!(view(cI, r), v[.!mask])
        offset += count(!, mask)
    end
    return nothing
end

# Assemble the dense Jacobian of the extended equality set:
# rows [nl eq; lin eq; slacked nl ineq; slacked lin ineq].
function assemble_slacked_jacobian!(st::SlackedState, m::IPMModel)
    if m.jump !== nothing
        # the evaluator's Jacobian in one pass for the JuMP rows (first in
        # the layout), the native rows through their value_jacobian
        # closures, in the dense layout [equality rows; linear-eq rows;
        # slacked ineq rows; linear ineq rows] matching st.cE/st.cI and the
        # λE/λI block split
        jm = m.jump
        nji, nje = m.n_jump_ineq, m.n_jump_eq
        J = Matrix(NonconvexCore.jump_jacobian(jm, st.x))
        row = 1
        if nje > 0
            copyto!(
                view(st.J, row:(row + jm.neq - 1), :),
                view(J, (jm.nineq + 1):(jm.nineq + jm.neq), :),
            )
            row += jm.neq
        end
        for c in m.nleqs[(nje > 0 ? 2 : 1):end]
            d = getdim(c)
            _, Jc = value_jacobian(c, st.x)
            copyto!(view(st.J, row:(row + d - 1), :), Jc)
            row += d
        end
        if m.linAeq !== nothing
            copyto!(view(st.J, row:(row + size(m.linAeq, 1) - 1), :), Matrix(m.linAeq))
            row += size(m.linAeq, 1)
        end
        rowsbar = ineq_barrier_rows(m)
        rows = [i for i in 1:jm.nineq if !rowsbar[i]]
        for i in rows
            copyto!(view(st.J, row, :), view(J, i, :))
            row += 1
        end
        for (k, c) in enumerate(m.nlineqs)
            (nji > 0 ? k > 1 : true) && !m.nlineq_barrier[k] || continue
            d = getdim(c)
            _, Jc = value_jacobian(c, st.x)
            copyto!(view(st.J, row:(row + d - 1), :), Jc)
            row += d
        end
        if m.linAineq !== nothing && any(.!m.lin_ineq_barrier)
            mask = m.lin_ineq_barrier
            As = m.linAineq[.!mask, :]
            copyto!(view(st.J, row:(row + size(As, 1) - 1), :), Matrix(As))
            row += size(As, 1)
        end
        return st.J
    end
    row = 1
    for (k, c) in enumerate(m.nleqs)
        d = getdim(c)
        _, J = value_jacobian(c, st.x)
        copyto!(view(st.J, row:(row + d - 1), :), J)
        row += d
    end
    if m.linAeq !== nothing
        copyto!(view(st.J, row:(row + size(m.linAeq, 1) - 1), :), m.linAeq)
        row += size(m.linAeq, 1)
    end
    for (k, c) in enumerate(m.nlineqs)
        m.nlineq_barrier[k] && continue
        d = getdim(c)
        _, J = value_jacobian(c, st.x)
        copyto!(view(st.J, row:(row + d - 1), :), J)
        row += d
    end
    if m.linAineq !== nothing && any(.!m.lin_ineq_barrier)
        mask = m.lin_ineq_barrier
        As = m.linAineq[.!mask, :]
        copyto!(view(st.J, row:(row + size(As, 1) - 1), :), As)
        row += size(As, 1)
    end
    return st.J
end

# Bound-barrier Hessian diagonal Σx (type-aware).
function _slacked_sigma_x(st::SlackedState, m::IPMModel, opts::IPMOptions)
    σ = similar(st.x)
    t = opts.barrier.box_type
    @inbounds for i in 1:st.n
        m.fixed_bounds[i] && (σ[i]=0.0; continue) # pinned by an equality row
        σ[i] =
            (
                if opts.barrier.box && isfinite(m.xl[i])
                    _scalar_barrier_second(x0=st.x[i], d=m.xl[i], mu=st.mu, type=t)
                else
                    0.0
                end
            ) + (
                if opts.barrier.box && isfinite(m.xu[i])
                    _scalar_barrier_second(x0=st.x[i], d=m.xu[i], mu=st.mu, type=t)
                else
                    0.0
                end
            )
    end
    return σ
end

# Second derivative of the bound barrier φ(x - d) w.r.t. x: φ''(x - d).
function _scalar_barrier_second(; x0::Real, d::Real, mu::Real, type::Symbol)
    dist = type === :log ? abs(x0 - d) : abs(x0 - d)
    t = type
    return if t === :log
        mu / dist^2
    elseif t === :inv
        2 * mu / dist^3
    else
        3 * mu / dist^4
    end
end

# Assemble the dense reduced KKT matrix and right-hand side.
# The Ipopt gradient-based constraint scaling (nlp_scaling_max_gradient =
# 100, nlp_scaling_min_value = 1e-8): d_i = clamp(‖∇c_i‖∞, 1e-8, 100). A
# zero row (the unassembled Jacobian on the krylov fallback, or a constant
# constraint) gets no scaling.
function _row_weights(J::AbstractMatrix)
    m, cols = size(J)
    w = Vector{Float64}(undef, m)
    @inbounds for i in 1:m
        r = 0.0
        for j in 1:cols
            a = abs(J[i, j])
            a > r && (r = a)
        end
        w[i] = r == 0.0 ? 1.0 : clamp(r, 1e-8, 100.0)
    end
    return w
end

# Undo the constraint-block row scaling: the scaled KKT solves for w·dλ.
function _unscale_slacked_duals!(st::SlackedState)
    w = _row_weights(st.J)
    n = st.n
    @inbounds for i in 1:(st.mE + st.mI)
        st.sol[n + i] /= w[i]
    end
    return st.sol
end

function assemble_slacked_kkt!(
    st::SlackedState, m::IPMModel, opts::IPMOptions, δw::Float64, δc::Float64
)
    n, mE, mI = st.n, st.mE, st.mI
    N = n + mE
    fill!(st.K, 0.0)
    # (1,1): the Lagrangian Hessian (the slacked constraints) + the set
    # barrier Hessians
    H = if m.jump !== nothing
        _jump_slacked_lagrangian_hessian!(zeros(n, n), m, st.x, st.lamE, st.lamI)
    else
        try
            value_hessian(_slacked_lagrangian(m, st.lamE, st.lamI), st.x)
        catch
            zeros(n, n)
        end
    end
    for (k, (c, set, mode)) in enumerate(m.setcons)
        Hh = similar(H)
        sd_barrier_hess_x!(
            Hh, c, set, st.x, Val(_eff_mode(mode, st.mu, opts)), opts.barrier.sd_type, opts
        )
        H .+= st.mu .* Hh
    end
    K11 = view(st.K, 1:n, 1:n)
    copyto!(K11, H)
    # the slacked-ineq Gram: Σ_i (zS_i/s_i)·J_i J_i'
    @inbounds for i in 1:mI
        g = min(st.zS[i] / st.s[i], 1e10)
        g == 0.0 && continue
        Ji = view(st.J, mE + i, :)
        for a in 1:n
            ga = g * Ji[a]
            ga == 0.0 && continue
            for b in 1:n
                K11[a, b] += ga * Ji[b]
            end
        end
    end
    σx = _slacked_sigma_x(st, m, opts)
    # the bound curvature zL/(x - xL) + zU/(xU - x) + σx + δw
    @inbounds for i in 1:n
        d = σx[i] + δw
        if !m.fixed_bounds[i]
            # the curvature is capped: the κ_Σ bracket can push the bound
            # duals to κ_Σ·μ/d at the deep μ, and the dense factorization
            # cannot absorb the resulting 1e21-scale entries
            isfinite(m.xl[i]) && (d += min(st.zL[i] / (st.x[i] - m.xl[i]), 1e10))
            isfinite(m.xu[i]) && (d += min(st.zU[i] / (m.xu[i] - st.x[i]), 1e10))
        end
        K11[i, i] += d
    end
    # (1,2)/(2,1): the equality rows; (2,2): -δc
    copyto!(view(st.K, 1:n, (n + 1):N), view(st.J, 1:mE, :)')
    copyto!(view(st.K, (n + 1):N, 1:n), view(st.J, 1:mE, :))
    for i in 1:mE
        st.K[n + i, n + i] = -δc
    end
    # the condensed right-hand side:
    # -∇f - JE'yE - JI'(μ/s + (zS/s)(cI+s)) + μ/(x-xL) - μ/(xU-x)
    st.rhs[1:n] .= .-st.gf
    mE > 0 && mul!(view(st.rhs, 1:n), view(st.J, 1:mE, :)', st.lamE, -1.0, 1.0)
    @inbounds for i in 1:mI
        coeff = st.mu / st.s[i] + (st.zS[i] / st.s[i]) * (st.cI[i] + st.s[i])
        coeff == 0.0 && continue
        Ji = view(st.J, mE + i, :)
        for a in 1:n
            st.rhs[a] -= coeff * Ji[a]
        end
    end
    @inbounds for i in 1:n
        if !m.fixed_bounds[i]
            isfinite(m.xl[i]) && (st.rhs[i] += st.mu / (st.x[i] - m.xl[i]))
            isfinite(m.xu[i]) && (st.rhs[i] -= st.mu / (m.xu[i] - st.x[i]))
        end
    end
    st.rhs[(n + 1):(n + mE)] .= .-st.cE
    return nothing
end

# Cached sparse slacked-KKT structure: the pattern is static (the
# slacked-lagrangian Hessian structure, the slacked Jacobian structure,
# the σx and Σ diagonals); the symbolic LDL factorization is built once.
function _slacked_sparse_cache(m::IPMModel, st::SlackedState)
    jm = m.jump
    n, mE, mI = st.n, st.mE, st.mI
    N = n + mE + mI
    entries = Dict{Tuple{Int,Int},Nothing}()
    for k in eachindex(jm.hess_rows)
        a, b = jm.hess_rows[k], jm.hess_cols[k]
        entries[(a, b)] = nothing
        a != b && (entries[(b, a)] = nothing)
    end
    for i in 1:n
        entries[(i, i)] = nothing
    end
    # the slacked Jacobian rows: the non-barriered ineq rows then the eq
    # rows (the λ layout [λE; λI] with the slacked rows last)
    Jsl = _jump_slacked_jacobian_sparse(m, st.x)
    for c in 1:size(Jsl, 2)
        for k in nzrange(Jsl, c)
            r = Jsl.rowval[k]
            entries[(n + r, c)] = nothing
            entries[(c, n + r)] = nothing
        end
    end
    for i in 1:(mE + mI)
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
    F = LDLFactorizations.ldl(Symmetric(sparse(I, J, ones(length(I)), N, N)))
    return SparseKKTCache(I, J, pos, F, zeros(length(I)), N)
end

# The sparse slacked Jacobian: the slacked ineq rows (non-barriered) then
# the equality rows, in the λ = [λE; λI] split order the dense path uses.
# The sparse slacked Jacobian in the dense λ layout [equality rows; linear
# pins; slacked ineq rows], matching st.cE/st.cI and the λE/λI block split.
function _jump_slacked_jacobian_sparse(m::IPMModel, x::AbstractVector)
    jm = m.jump
    J = NonconvexCore.jump_jacobian(jm, x)
    rowsbar = ineq_barrier_rows(m)
    rows = [i for i in 1:jm.nineq if !rowsbar[i]]
    parts = SparseMatrixCSC{Float64,Int}[]
    push!(parts, J[(jm.nineq + 1):end, :])
    if m.linAeq !== nothing
        push!(parts, m.linAeq)
    end
    isempty(rows) || push!(parts, J[rows, :])
    return isempty(parts) ? spzeros(0, m.n) : reduce(vcat, parts)
end

function _fill_slacked_kkt_sparse!(
    cache::SparseKKTCache,
    m::IPMModel,
    st::SlackedState,
    opts::IPMOptions,
    δw::Float64,
    δc::Float64,
)
    jm = m.jump
    n, mE, mI = st.n, st.mE, st.mI
    fill!(cache.vals, 0.0)
    v = cache.vals
    pos = cache.pos
    w = _jump_slacked_weights(m, st.lamE, st.lamI)
    hvals = zeros(length(jm.hess_rows))
    NonconvexCore.jump_hessian_lagrangian!(jm, hvals, st.x, m.jump_obj ? 1.0 : 0.0, w)
    @inbounds for k in eachindex(jm.hess_rows)
        a, b = jm.hess_rows[k], jm.hess_cols[k]
        v[pos[(a, b)]] += hvals[k]
        a != b && (v[pos[(b, a)]] += hvals[k])
    end
    σx = _slacked_sigma_x(st, m, opts)
    @inbounds for i in 1:n
        v[pos[(i, i)]] += σx[i] + δw
    end
    Jsl = _jump_slacked_jacobian_sparse(m, st.x)
    @inbounds for c in 1:size(Jsl, 2)
        for k in nzrange(Jsl, c)
            r = Jsl.rowval[k]
            v[pos[(n + r, c)]] += Jsl.nzval[k]
            v[pos[(c, n + r)]] += Jsl.nzval[k]
        end
    end
    # (2,2): -δc on the eq rows, -δc - s²/μ on the slacked rows
    @inbounds for i in 1:mE
        v[pos[(n + i, n + i)]] -= δc
    end
    @inbounds for i in 1:mI
        v[pos[(n + mE + i, n + mE + i)]] -= δc + st.s[i]^2 / st.mu
    end
    # the Ipopt gradient-based constraint scaling (as in the dense
    # assembly): the J-block entries scale by 1/w, the (2,2) diagonals by
    # 1/w²
    w = _row_weights(st.J)
    @inbounds for k in eachindex(cache.I)
        a = cache.I[k]
        b = cache.J[k]
        if a > n
            v[k] /= w[a - n]
        end
        if b > n
            v[k] /= w[b - n]
        end
    end
    return sparse(cache.I, cache.J, cache.vals, cache.N, cache.N)
end

function solve_slacked_kkt_sparse!(
    st::SlackedState, m::IPMModel, opts::IPMOptions; δc0::Float64=1e-8
)
    n = st.n
    δc = δc0
    δw = 1e-10
    cache = if m.slacked_kkt_cache === nothing
        c = _slacked_sparse_cache(m, st)
        m.slacked_kkt_cache = c
        c
    else
        m.slacked_kkt_cache::SparseKKTCache
    end
    for trial in 1:14
        K = _fill_slacked_kkt_sparse!(cache, m, st, opts, δw, δc)
        # diagonal-congruent scaling (inertia-invariant), as in the dense
        # path: the unscaled pivots span ~1e-8 (δc) to ~1e10 (the barrier
        # curvature), which would trigger the factorization's pivot
        # regularization and mangle the equality-multiplier directions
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
            D = F.D
            dmax = maximum(abs, D)
            npos = count(>(1e-12 * dmax), D)
            nneg = count(<(-1e-12 * dmax), D)
            if npos == n && npos + nneg == size(K, 1)
                # the pivot-range check (as in the dense path): the right
                # inertia alone is not enough — a nearly singular K slips
                # through with the null-space pivots, and the truncated
                # solve then drops the components the direction needs
                # (the case300 first-step failure: the stage exit leaves
                # the rank-deficient power-flow Jacobian). Escalate the
                # regularization instead of truncating into the noise.
                dmin = minimum(abs, D)
                if dmin > 1e-10 * dmax
                    sols = zeros(size(K, 1))
                    _ldl_truncated_solve!(sols, F, copy(st.rhs) ./ s, 1e-14)
                    st.sol .= sols ./ s
                    _unscale_slacked_duals!(st)
                    return true
                end
            end
        end
        δc *= 10.0
        # the primal regularization must be able to reach the scale of the
        # Jacobian's null-space directions (the m > n rank deficiency):
        # the old 1e-4 cap left the pivot check failing through all the
        # trials and fell into the dense eigen fallback (~800s per solve
        # on case300's early phase)
        δw = max(δw * 100.0, 1e-2)
    end
    return false
end

function solve_slacked_kkt_dense!(
    st::SlackedState, m::IPMModel, opts::IPMOptions; δc0::Float64=1e-8
)
    n = st.n
    δc = δc0
    δw = 1e-10
    for trial in 1:14
        assemble_slacked_kkt!(st, m, opts, δw, δc)
        if _scaled_eigen_kkt_solve!(st, n) &&
            isfinite(maximum(abs, st.sol; init = 0.0))
            return true
        end
        δc *= 10.0
        # the primal regularization must be able to reach the scale of the
        # Hessian's null-space directions (the degenerate active sets):
        # below that scale the regularized direction stays flat and the
        # line search deadlocks (the case5 endgame)
        δw = max(δw * 100.0, 1e-2)
    end
    return false
end

# Slack step recovered from the eliminated slack equation.
# The directional change of the slack-consistency residual c_I + s along
# (dx, ds): J_I dx + ds for the slacked inequality rows.
function _slacked_cons_change(
    m::IPMModel, st::SlackedState, dx::AbstractVector, ds::AbstractVector
)
    if m.jump !== nothing
        Jsl = _jump_slacked_jacobian(m, st.x)
        return Jsl[1:st.mI, :] * dx .+ ds
    end
    Jdx = zeros(st.mI)
    offset = 1
    for (k, c) in enumerate(m.nlineqs)
        m.nlineq_barrier[k] && continue
        d = getdim(c)
        Jdx[offset:(offset + d - 1)] .= jacprod(c, st.x, dx)
        offset += d
    end
    if m.linAineq !== nothing && any(.!m.lin_ineq_barrier)
        mask = m.lin_ineq_barrier
        As = m.linAineq[.!mask, :]
        mul!(Jdx, As, dx)
    end
    return Jdx .+ ds
end

# Recover the eliminated directions from the condensed solution (the
# primal-dual condensation algebra, matching the full uncondensed Newton
# system):
#   ds  = -(cI + s) - JI dx
#   dzS = μ/s - zS - (zS/s) ds
#   dyI = μ/s - yI - (zS/s) ds
#   dzL = μ/(x-xL) - zL - zL/(x-xL) dx   (the finite lowers)
#   dzU = μ/(xU-x) - zU + zU/(xU-x) dx   (the finite uppers)
function _slacked_recover!(
    st::SlackedState, m::IPMModel, dx::AbstractVector,
    ds::AbstractVector, dzS::AbstractVector, dyI::AbstractVector,
    dzL::AbstractVector, dzU::AbstractVector,
)
    n, mE, mI = st.n, st.mE, st.mI
    JI = view(st.J, (mE + 1):(mE + mI), :)
    finite_dx = all(isfinite, dx)
    @inbounds for i in 1:mI
        dsi = 0.0
        for a in 1:n
            dsi += JI[i, a] * dx[a]
        end
        ds[i] = -(st.cI[i] + st.s[i]) - dsi
        c = st.zS[i] / st.s[i]
        dzS[i] = st.mu / st.s[i] - st.zS[i] - c * ds[i]
        dyI[i] = st.mu / st.s[i] - st.lamI[i] - c * ds[i]
        # the non-finite directions (the degenerate factorization) must
        # not poison the dual state: zero them — the κ_Σ reset re-centers
        # the duals next iteration
        if !finite_dx || !isfinite(dzS[i])
            dzS[i] = 0.0
            dyI[i] = 0.0
        end
    end
    @inbounds for i in 1:n
        m.fixed_bounds[i] && continue
        if isfinite(m.xl[i])
            dzL[i] = st.mu / (st.x[i] - m.xl[i]) - st.zL[i] -
                (st.zL[i] / (st.x[i] - m.xl[i])) * dx[i]
            isfinite(dzL[i]) || (dzL[i] = 0.0)
        end
        if isfinite(m.xu[i])
            dzU[i] = st.mu / (m.xu[i] - st.x[i]) - st.zU[i] +
                (st.zU[i] / (m.xu[i] - st.x[i])) * dx[i]
            isfinite(dzU[i]) || (dzU[i] = 0.0)
        end
    end
    return nothing
end

# Exact-penalty merit for the line search.
function slacked_merit(
    m::IPMModel,
    st::SlackedState,
    x::AbstractVector,
    s::AbstractVector,
    opts::IPMOptions;
    ν=nothing,
)
    φ = slacked_barrier_value(m, x, s, st.mu, opts)
    isfinite(φ) || return Inf
    cE = zeros(st.mE)
    cI = zeros(st.mI)
    eval_slacked_cons!(cE, cI, m, x)
    ν = if ν === nothing
        max(1.0, maximum(abs, st.lamE; init=0.0), maximum(abs, st.lamI; init=0.0) + 10.0)
    else
        ν
    end
    return φ + ν * (sum(abs, cE) + sum(abs, cI .+ s))
end

# Step bound from the variable bounds and the slacks (the primal
# fraction-to-boundary; the duals take the line-search-scaled step, as in
# Uno's assemble_trial_iterate with scale_duals_with_step_length = true).
function _slacked_bound_step(
    x::AbstractVector,
    s::AbstractVector,
    dx::AbstractVector,
    ds::AbstractVector,
    m::IPMModel,
    opts::IPMOptions,
    mu::Float64,
)
    αmax = 1.0
    @inbounds for i in 1:m.n
        m.fixed_bounds[i] && continue
        if dx[i] < -1e-16 && isfinite(m.xl[i])
            αmax = min(αmax, (m.xl[i] - x[i]) / dx[i])
        elseif dx[i] > 1e-16 && isfinite(m.xu[i])
            αmax = min(αmax, (m.xu[i] - x[i]) / dx[i])
        end
    end
    @inbounds for i in eachindex(s)
        ds[i] < -1e-16 && (αmax = min(αmax, -s[i] / ds[i]))
    end
    # the WB adaptive fraction factor τ = max(τ_min, 1 - μ) with
    # barrier_tau_min = 0.99: the full Newton steps become admissible as
    # μ → 0, enabling the quadratic local convergence in the endgame
    τ = max(0.99, 1.0 - mu)
    α = τ * αmax
    return α < 0.0 ? 0.0 : min(α, 1.0)
end

# Ipopt's AdjustVariableBounds / Uno's relax_bounds_around: when the slack
# to a finite bound falls below eps·min(1, μ) (the adaptive τ = max(τ_min,
# 1 - μ) can round a step exactly onto the bound once (1 - τ) falls below
# the FP resolution), move the bound outward so the slack stays safe and
# the barrier Hessian μ/(x - xb)² never sees a zero denominator. The bound
# is moved (not the iterate), so the primal evaluations are unchanged.
function _relax_bounds_around!(m::IPMModel, x::AbstractVector, mu::Float64)
    min_slack = eps() * min(1.0, mu)
    @inbounds for i in 1:m.n
        m.fixed_bounds[i] && continue
        if isfinite(m.xl[i]) && x[i] - m.xl[i] < min_slack
            m.xl[i] = min(x[i] - min_slack, prevfloat(x[i]))
        end
        if isfinite(m.xu[i]) && m.xu[i] - x[i] < min_slack
            m.xu[i] = max(x[i] + min_slack, nextfloat(x[i]))
        end
    end
    return nothing
end

# The Wächter-Biegler filter state (WaechterFilterMethod): the (h, f)
# entries, the successive-filter-rejection counter and the reset count.
mutable struct WBFilter
    entries::Vector{Tuple{Float64,Float64}}
    last_rejection_due_to_filter::Bool
    n_filter_rejections::Int
    n_resets::Int
end
WBFilter() = WBFilter(Tuple{Float64,Float64}[], false, 0, 0)

# Filter::add, verbatim (filter_margin_uses_entry_infeasibility = false:
# the dominance key is the objective): the entries keep the h increasing
# and the f decreasing; the dominated entries (the taboo regions contained
# in the new pair's) are removed.
function _wb_filter_add!(F::WBFilter, h::Float64, f::Float64)
    E = F.entries
    pos = 1
    while pos <= length(E) && E[pos][1] < h
        pos += 1
    end
    if pos > 1 && E[pos - 1][2] <= f
        return F
    end
    if pos <= length(E) && E[pos][1] == h && E[pos][2] <= f
        return F
    end
    endpos = pos
    while endpos <= length(E) && E[endpos][2] >= f
        endpos += 1
    end
    deleteat!(E, pos:(endpos - 1))
    insert!(E, pos, (h, f))
    return F
end

# WaechterFilterMethod::is_iterate_acceptable, verbatim structure: the
# unconstrained merit (the barrier objective), the infeasibility upper
# bound (filter_ubd = 1e2), the switching condition pred > 0.999·h² gated
# on the small infeasibility h ≤ 1e-4·max(1, h_init), the f-type Armijo
# (actual ≥ 1e-4·max(0, pred - 1e-9)), the h-type tests
# (h_t < 0.999·h_i or f_t ≤ f_i - 1e-3·h_t) with the merit-increase guard
# (filter_merit_max_increase = 5 orders of magnitude) and the h > 0 gate.
# The filter is augmented with the current iterate on the h-type steps
# (!switching || !sufficient_decrease) and reset after 5 successive filter
# rejections (max 5 resets).
function _wb_filter_accept!(
    F::WBFilter,
    h_cur::Float64,
    f_cur::Float64,
    h_t::Float64,
    f_t::Float64,
    pred::Float64,
    h_init::Float64,
)
    # the infeasibility upper bound
    h_t < 0.999 * 1e2 || return :reject_ubd
    # the actual reduction of the unconstrained merit (the roundoff
    # protection is off by default in Uno)
    ared = f_cur - f_t
    small_h = h_cur <= 1e-4 * max(1.0, h_init)
    switching = 0.0 < pred && pred > 0.999 * h_cur^2
    suffdec = ared >= 1e-4 * max(0.0, pred - 1e-9)
    if switching && small_h
        # the f-type step: the Armijo on the unconstrained merit
        F.last_rejection_due_to_filter = false
        return suffdec ? :f_type : :reject_armijo
    end
    if h_cur == 0.0
        # no h-type iterate at a feasible iterate
        F.last_rejection_due_to_filter = false
        return :reject_h0
    end
    # the h-type step: the merit-increase guard (obj_max_inc)
    if f_cur < f_t
        magnitude = 10.0 < abs(f_cur) ? log10(abs(f_cur)) : 1.0
        if 5.0 + magnitude < log10(f_t - f_cur)
            F.last_rejection_due_to_filter = false
            return :reject_merit
        end
    end
    # acceptable wrt the current iterate
    (h_t < 0.999 * h_cur || f_t <= f_cur - 1e-3 * h_t) || begin
        F.last_rejection_due_to_filter = false
        return :reject_current
    end
    # acceptable wrt every filter entry
    for (hi, fi) in F.entries
        (h_t < 0.999 * hi || f_t <= fi - 1e-3 * h_t) || begin
            F.last_rejection_due_to_filter = true
            return :reject_filter
        end
    end
    # accepted: the filter reset heuristic (the streak of the filter
    # rejections) and the augmentation on the h-type steps
    if F.n_resets < 5
        if F.last_rejection_due_to_filter
            F.n_filter_rejections += 1
            if F.n_filter_rejections >= 5
                empty!(F.entries)
                F.n_resets += 1
                F.n_filter_rejections = 0
            end
        else
            F.n_filter_rejections = 0
        end
    end
    F.last_rejection_due_to_filter = false
    if !switching || !suffdec
        _wb_filter_add!(F, h_cur, f_cur)
    end
    return :h_type
end

# The feasibility restoration phase (the WB FeasibilityRestoration,
# simplified): minimize the raw constraint violation from the current
# point with the regularized Newton direction and the Armijo backtracking
# on the violation measure, until the violation drops below the filter's
# smallest infeasibility. Returns true when the point was moved.
function _slacked_restoration!(m::IPMModel, st::SlackedState, opts::IPMOptions, h_ref::Float64)
    xt = similar(st.x)
    g = similar(st.x)
    for _ in 1:opts.feasibility_max_iter
        m.counter[] += 1 + length(m.nlineqs) + length(m.nleqs)
        if m.jump !== nothing
            _jump_violation_gradient!(g, m, st.x)
        else
            _, gr = value_gradient(z -> _filter_theta(m, z), st.x)
            gr === nothing && return false
            copyto!(g, gr)
        end
        solved = false
        δ = 1e-10
        if m.jump !== nothing && m.n <= 512
            Hd = _jump_violation_hessian!(Matrix{Float64}(undef, m.n, m.n), m, st.x)
            for _ in 1:7
                okd = try
                    F = cholesky!(Symmetric(Hd) + δ * I)
                    ldiv!(xt, F, .-g)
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
            op = ViolationHessianOp(
                m.jump === nothing ? (z -> _filter_theta(m, z)) : m, st.x, δ, m.n
            )
            sol, stats = Krylov.minres(
                op, .-g; rtol=1e-8, atol=1e-12, itmax=max(4 * m.n, 200), verbose=0
            )
            if stats.solved
                copyto!(xt, sol)
                solved = true
            end
        end
        solved || return false
        θ0 = _filter_theta(m, st.x)
        dθ = dot(g, xt)
        αr = 1.0
        acceptedr = false
        while αr > 1e-14
            xr = st.x .+ αr .* xt
            if _filter_theta(m, xr) <= θ0 + 1e-4 * αr * dθ
                st.x .= xr
                acceptedr = true
                break
            end
            αr *= 0.5
        end
        acceptedr || return false
        _filter_theta(m, st.x) <= 0.999 * h_ref && return true
    end
    return false
end

# Second-order correction (Uno's BacktrackingLineSearch::
# compute_second_order_directions, EQPSolver::compute_second_order_correction):
# when the full fraction-to-boundary trial was rejected and its constraint
# residuals did not improve (the Maratos effect), solve the SAME
# factorization with only the constraint part of the right-hand side changed.
# r_soc = c(x_trial) + α0·c(x_current) (initialize_second_order_corrections),
# updated after each rejected SOC trial as r_soc = α_soc·r_soc + c(x_trial_soc)
# (update_second_order_corrections). The SOC trial is accepted through the
# WB filter with the ORIGINAL predicted reduction α0·pred0 (the Ipopt
# remark: the SOC corrects the existing direction rather than proposing a
# new one). At most SOC_max_iterations = 4 SOC steps; the loop stops when
# the trial's infeasibility exceeds 0.99 × the pre-SOC infeasibility
# (SOC_infeasibility_fraction). On success the SOC direction and its bound
# step length are copied into dx/ds/dlam and (true, α_soc) returned.
function _slacked_soc!(
    st::SlackedState,
    m::IPMModel,
    opts::IPMOptions,
    filter::WBFilter,
    h_cur::Float64,
    f_cur::Float64,
    pred::Float64,
    h_init::Float64,
    α0::Float64,
    dx::AbstractVector,
    ds::AbstractVector,
    dlam::AbstractVector,
    xt::AbstractVector,
    stt::AbstractVector,
    h_trial::Float64,
    cE_trial::AbstractVector,
    cI_trial::AbstractVector,
)
    n, mE, mI = st.n, st.mE, st.mI
    rE = cE_trial .+ α0 .* st.cE
    rI = (cI_trial .+ stt) .+ α0 .* (st.cI .+ st.s)
    h_old = h_trial
    cE_new = similar(cE_trial)
    cI_new = similar(cI_trial)
    for _ in 1:4
        # the SOC RHS: the primal part is reused from the main solve, only
        # the constraint part changes (the centering terms stay); the rows
        # are scaled by the same constraint weights as the assembly
        w = _row_weights(st.J)
        st.rhs[(n + 1):(n + mE)] .= .-rE ./ w[1:mE]
        @inbounds for i in 1:mI
            st.rhs[n + mE + i] =
                (-rI[i] + (st.s[i]^2 * st.lamI[i] / st.mu - 2 * st.s[i])) / w[mE + i]
        end
        # the WB "same factorization": solve the already-assembled st.K with
        # the SOC RHS directly. NOTE: the dense solve functions must NOT be
        # used here — they re-assemble the RHS from the state and would
        # discard the SOC right-hand side.
        ok = if m.jump !== nothing && n + mE + mI > 600
            solve_slacked_kkt_sparse!(st, m, opts) ||
                (_scaled_eigen_kkt_solve!(st, n) && (_unscale_slacked_duals!(st); true))
        else
            _scaled_eigen_kkt_solve!(st, n) && (_unscale_slacked_duals!(st); true)
        end
        ok || return false, 0.0
        dxs = view(st.sol, 1:n)
        dlams = view(st.sol, (n + 1):(n + mE + mI))
        dss = _slacked_ds(st)
        αsoc = _slacked_bound_step(st.x, st.s, dxs, dss, m, opts, st.mu)
        αsoc > 1e-14 || return false, 0.0
        xt .= st.x .+ αsoc .* dxs
        stt .= st.s .+ αsoc .* dss
        φ = slacked_merit(m, st, xt, stt, opts; ν=0.0)
        if isfinite(φ)
            eval_slacked_cons!(cE_new, cI_new, m, xt)
            h_new = max(
                isempty(cE_new) ? 0.0 : maximum(abs, cE_new),
                isempty(cI_new) ? 0.0 : maximum(abs, cI_new .+ stt; init=0.0),
            )
            dec = _wb_filter_accept!(filter, h_cur, f_cur, h_new, φ, pred, h_init)
            if dec === :f_type || dec === :h_type
                dx .= dxs
                ds .= dss
                dlam .= dlams
                return true, αsoc
            end
            h_new > 0.99 * h_old && return false, 0.0
            rE .= αsoc .* rE .+ cE_new
            rI .= αsoc .* rI .+ (cI_new .+ stt)
            h_old = h_new
        end
    end
    return false, 0.0
end

# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

# Least-squares multiplier initialization (the Uno/Ipopt form,
# EQPSolver::compute_least_squares_multipliers): the duals minimizing
# ‖∇f + J'λ‖², solved through the augmented system [I, J'; J, -δ] — the
# identity (1,1) block, no Hessian. The normal-equations form J J' is
# rank-deficient whenever the constraints outnumber the variables, so the
# (2,2) block carries the dual regularization δ = 1e-8
# (least_squares_dual_regularization) when n < m (the structurally singular
# case); a δ = 0 factorization that turns out singular is retried with δ.
# The multipliers are accepted only when ‖λ‖∞ ≤ 1e3
# (least_square_multiplier_max_norm) — on wide rank-deficient Jacobians
# (the OPF cases) the duals blow up and are rejected, keeping the barrier
# centering init λI = μ/s (the same net behavior as Uno). The slacked-ineq
# multipliers are then bracketed by the κ_Σ reset (Ipopt Eq. 16,
# barrier_k_sigma = 1e10), which enforces their positivity.
const _LSQ_MAX_NORM = 1e3
const _LSQ_DUAL_REG = 1e-8
const _K_SIGMA = 1e10

function _lsq_multipliers!(st::SlackedState, m::IPMModel, opts::IPMOptions)
    n, mE, mI = st.n, st.mE, st.mI
    mcon = mE + mI
    n + mcon > 2500 && return st # the dense init solve is not worth it (and m > n there: the reject is near-certain)
    mcon == 0 && return st
    assemble_slacked_jacobian!(st, m)
    # the WB RHS is the Lagrangian gradient at the zero constraint
    # multipliers and the current bound duals — the x-part of the barrier
    # gradient (the x-bound barrier terms), as in the barrier path's LSQ
    gf = zeros(n)
    slacked_barrier_gradient!(gf, m, st.x, st.s, st.mu, opts)
    J = st.J
    λ = try
        _lsq_augmented_solve(J, gf, n < mcon ? _LSQ_DUAL_REG : 0.0)
    catch err
        if err isa LinearAlgebra.SingularException
            _lsq_augmented_solve(J, gf, _LSQ_DUAL_REG)
        else
            rethrow()
        end
    end
    isfinite(maximum(abs, λ; init = 0.0)) || return st
    maximum(abs, λ; init = 0.0) <= _LSQ_MAX_NORM || return st
    # accepted: the constraint duals warm-start the stationarity; the λI
    # (the barrier centering partners) are kept positive by the κ_Σ bracket
    copyto!(st.lamE, view(λ, 1:mE))
    @inbounds for i in 1:mI
        coef = st.mu / st.s[i]
        st.lamI[i] = clamp(λ[mE + i], coef / _K_SIGMA, _K_SIGMA * coef)
    end
    return st
end

# solve [I, J'; J, -δ][y; λ] = [-∇f; 0]: the augmented form of the
# least-squares dual problem min ‖∇f + J'λ‖² (the f + λ'c convention)
function _lsq_augmented_solve(J::AbstractMatrix, gf::AbstractVector, δ::Float64)
    n, m = size(J, 2), size(J, 1)
    K = zeros(n + m, n + m)
    @inbounds for i in 1:n
        K[i, i] = 1.0
    end
    @inbounds for i in 1:m
        for j in 1:n
            K[n + i, j] = J[i, j]
            K[j, n + i] = J[i, j]
        end
        K[n + i, n + i] = -δ
    end
    rhs = vcat(-gf, zeros(m))
    sol = K \ rhs
    return view(sol, (n + 1):(n + m))
end

function _ipm_solve_slacked!(m::IPMModel, opts::IPMOptions, x0::Vector{Float64})
    n = m.n
    mE = NonconvexInteriorPoint.mE(m)
    mI = n_slacked_rows(m)
    mode = _solver_mode(m, opts)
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
    # no feasibility stage (the WB/Ipopt flow): the infeasible start is
    # handled by the filter's h-type steps, which are the feasibility
    # push — the pre-stage skipped that whole phase and sent the
    # trajectory into a different state than Ipopt's
    if !_strictly_feasible_zone(m, x)
        _relax_bounds_around!(m, x, opts.mu_init)
    end
    cE0 = zeros(mE)
    cI0 = zeros(mI)
    eval_slacked_cons!(cE0, cI0, m, x)
    # the slacks absorb the violations; the ≥ 1 floor is the condensed
    # form's evidence-based deviation from the WB init
    # (push_variable_to_interior, s = max(-cI, 1e-2)): the condensed slack
    # row carries the s²/μ damping in the (2,2) block, and the tiny WB
    # slacks remove that damping entirely — the first direction explodes
    # (observed on case5: the h ballooned from 7e-5 to 2.6)
    s = [max(-cI0[i] + 1.0, 1.0) for i in 1:mI]
    mu = opts.mu_init
    st = SlackedState(m, x, s, mu)
    @inbounds for i in 1:mI
        st.lamI[i] = mu / s[i]
        st.zS[i] = mu / s[i]
    end
    @inbounds for i in 1:n
        if !m.fixed_bounds[i]
            isfinite(m.xl[i]) && (st.zL[i] = mu / (st.x[i] - m.xl[i]))
            isfinite(m.xu[i]) && (st.zU[i] = mu / (m.xu[i] - st.x[i]))
        end
    end
    _lsq_multipliers!(st, m, opts)
    h_init = max(
        isempty(cE0) ? 0.0 : maximum(abs, cE0),
        isempty(cI0) ? 0.0 : maximum(abs, cI0 .+ s; init=0.0),
    )
    xt = similar(x)
    stt = similar(s)
    ds_buf = similar(s)
    dzS_buf = similar(s)
    dyI_buf = similar(st.lamI)
    dzL_buf = similar(st.zL)
    dzU_buf = similar(st.zU)
    cE_trial = zeros(mE)
    cI_trial = zeros(mI)
    filter = WBFilter()
    prev_tiny_small_dual = false

    for iter in 1:opts.max_iter
        # --- evaluate ---
        st.f = _aug_objective(m, st.x)
        m.counter[] += 1 + length(m.relaxed_eqs) + length(m.relaxed_ineqs)
        _objective_gradient(m, st.x, st.gf)
        for (k, (c, set, mode)) in enumerate(m.setcons)
            gs = similar(st.gf)
            sd_barrier_grad_x!(
                gs, c, set, st.x, Val(_eff_mode(mode, st.mu, opts)), opts.barrier.sd_type, opts
            )
            st.gf .+= st.mu .* gs
        end
        eval_slacked_cons!(st.cE, st.cI, m, st.x)
        mode === :direct && assemble_slacked_jacobian!(st, m)

        # --- the primal-dual residuals (the P0-3 evaluator) ---
        # rx = ∇f + JE'yE + JI'yI - zL + zU
        # rs = yI - zS,  rE = cE,  rI = cI + s
        # rcS = s·zS - μ,  rcL = (x-xL)·zL - μ,  rcU = (xU-x)·zU - μ
        rx = copy(st.gf)
        _jteq_λ!(rx, m, st.x, st.lamE)
        mul!(rx, view(st.J, (mE + 1):(mE + mI), :)', st.lamI, 1.0, 1.0)
        @inbounds for i in 1:n
            if !m.fixed_bounds[i]
                isfinite(m.xl[i]) && (rx[i] -= st.zL[i])
                isfinite(m.xu[i]) && (rx[i] += st.zU[i])
            end
        end
        dual_inf = maximum(abs, rx)
        rs_inf = maximum(abs, st.lamI .- st.zS)
        rI_inf = maximum(abs, st.cI .+ st.s)
        rc_inf = maximum(
            abs,
            st.zS .* st.s .- st.mu;
            init = 0.0,
        )
        @inbounds for i in 1:n
            m.fixed_bounds[i] && continue
            if isfinite(m.xl[i])
                a = abs((st.x[i] - m.xl[i]) * st.zL[i] - st.mu)
                a > rc_inf && (rc_inf = a)
            end
            if isfinite(m.xu[i])
                a = abs((m.xu[i] - st.x[i]) * st.zU[i] - st.mu)
                a > rc_inf && (rc_inf = a)
            end
        end
        # the true primal feasibility uses all the ineq rows (the
        # barriered + the slacked)
        cI_all = zeros(NonconvexInteriorPoint.mI(m))
        cE_all = zeros(mE)
        eval_nonlinear_cons!(cE_all, cI_all, m, st.x)
        eval_linear_cons!(cE_all, cI_all, m, st.x)
        primal_inf = max(
            isempty(cE_all) ? 0.0 : maximum(abs, cE_all),
            isempty(cI_all) ? 0.0 : maximum(v -> max(v, 0.0), cI_all),
            _set_violation(m, st.x),
        )
        # --- termination: the unscaled E_0 test ---
        if max(dual_inf, rs_inf, rI_inf, primal_inf, rc_inf) <= opts.tol
            return _slacked_final_result(m, st, :converged, iter, opts)
        end
        # the degenerately active sets (the cost-piece definitions) pin the
        # raw stationarity residual; the projected (NNLS) dual is the
        # diagnostic/polish acceptance (the plan's P3)
        if st.mu <= 1e-5 && primal_inf <= opts.tol
            gf_true = zeros(m.n)
            _objective_gradient(m, st.x, gf_true)
            scale = max(1.0, maximum(abs, st.gf; init=0.0))
            if _projected_dual(m, st.x, gf_true) <= max(opts.tol * scale, 1e-4)
                return _slacked_final_result(m, st, :converged, iter, opts)
            end
        end

        # --- KKT solve (the condensed (n + mE) system; the sparse path
        # follows once the dense kernel is validated) ---
        assemble_slacked_kkt!(st, m, opts, 0.0, 1e-8)
        ok = solve_slacked_kkt_dense!(st, m, opts)
        ok || return _slacked_final_result(m, st, :diverged, iter, opts)
        dx = view(st.sol, 1:n)
        dlam = view(st.sol, (n + 1):(n + mE))
        _slacked_recover!(st, m, dx, ds_buf, dzS_buf, dyI_buf, dzL_buf, dzU_buf)
        ds = ds_buf
        # the unconstrained merit (the barrier objective) and the
        # infeasibility of the reformulated problem at the current iterate
        f_cur = slacked_merit(m, st, st.x, st.s, opts; ν=0.0)
        h_cur = max(
            isempty(st.cE) ? 0.0 : maximum(abs, st.cE),
            isempty(st.cI) ? 0.0 : maximum(abs, st.cI .+ st.s; init=0.0),
        )
        # the first-order predicted reduction of the unconstrained merit
        # (the barrier objective: -μ log s - μ log(x-xL) - μ log(xU-x))
        pred0 = dot(st.gf, dx) - st.mu * sum(ds ./ st.s)
        @inbounds for i in 1:n
            if !m.fixed_bounds[i]
                isfinite(m.xl[i]) && (pred0 -= st.mu * dx[i] / (st.x[i] - m.xl[i]))
                isfinite(m.xu[i]) && (pred0 += st.mu * dx[i] / (m.xu[i] - st.x[i]))
            end
        end

        # --- the tiny-step detection (Ipopt's DetectTinyStep): the full
        # step is accepted unchecked; two consecutive tiny steps with the
        # small dual directions force the barrier-parameter decrease ---
        tiny = h_cur <= 1e-4
        if tiny
            @inbounds for i in 1:n
                if abs(dx[i]) / (1.0 + abs(st.x[i])) >= 10 * eps()
                    tiny = false
                    break
                end
            end
        end

        # --- the WB backtracking with the filter ---
        α = _slacked_bound_step(st.x, st.s, dx, ds, m, opts, st.mu)
        α0 = α
        accepted = false
        force_μ = false
        if tiny
            accepted = true
            force_μ = prev_tiny_small_dual
            prev_tiny_small_dual = maximum(abs, dlam; init=0.0) < 1e-2
        else
            prev_tiny_small_dual = false
            while α > 1e-14
                xt .= st.x .+ α .* dx
                stt .= st.s .+ α .* ds
                φt = slacked_merit(m, st, xt, stt, opts; ν=0.0)
                if isfinite(φt)
                    eval_slacked_cons!(cE_trial, cI_trial, m, xt)
                    h_t = max(
                        isempty(cE_trial) ? 0.0 : maximum(abs, cE_trial),
                        isempty(cI_trial) ? 0.0 : maximum(abs, cI_trial .+ stt; init=0.0),
                    )
                    dec = _wb_filter_accept!(
                        filter, h_cur, f_cur, h_t, φt, -α * pred0, h_init,
                    )
                    if dec === :f_type || dec === :h_type
                        accepted = true
                        break
                    end
                end
                α *= 0.5
            end
        end
        if !accepted
            # the soft restoration step (the WB take_soft_restoration_step
            # with is_acceptable_without_predicted_reduction, simplified to
            # a single attempt): the full fraction-to-boundary step
            # accepted against the relaxed h-type tests — the WB never
            # fails an iteration on a total rejection
            xt .= st.x .+ α0 .* dx
            stt .= st.s .+ α0 .* ds
            φr = slacked_merit(m, st, xt, stt, opts; ν=0.0)
            if isfinite(φr) && h_cur > 0.0
                eval_slacked_cons!(cE_trial, cI_trial, m, xt)
                h_r = max(
                    isempty(cE_trial) ? 0.0 : maximum(abs, cE_trial),
                    isempty(cI_trial) ? 0.0 : maximum(abs, cI_trial .+ stt; init=0.0),
                )
                okr = h_r < 0.999 * 1e2
                if okr && f_cur < φr
                    magnitude = 10.0 < abs(f_cur) ? log10(abs(f_cur)) : 1.0
                    okr = !(5.0 + magnitude < log10(φr - f_cur))
                end
                okr = okr && (h_r < 0.999 * h_cur || φr <= f_cur - 1e-3 * h_r)
                if okr
                    for (hi, fi) in filter.entries
                        (h_r < 0.999 * hi || φr <= fi - 1e-3 * h_r) || (okr = false; break)
                    end
                end
                if okr
                    accepted = true
                    α = α0
                end
            end
        end
        if !accepted
            # the feasibility restoration phase (the WB FeasibilityRestoration):
            # minimize the constraint violation from the current point until
            # it drops below the smallest filter infeasibility
            h_ref = isempty(filter.entries) ? h_cur : minimum(h for (h, _) in filter.entries)
            if _slacked_restoration!(m, st, opts, h_ref)
                # the restored point: re-initialize the slacks and the duals
                # on the central path
                eval_slacked_cons!(st.cE, st.cI, m, st.x)
                @inbounds for i in 1:mI
                    st.s[i] = max(-st.cI[i], 1e-2)
                    st.lamI[i] = st.mu / st.s[i]
                    st.zS[i] = st.mu / st.s[i]
                end
                @inbounds for i in 1:n
                    st.zL[i] = 0.0
                    st.zU[i] = 0.0
                    if !m.fixed_bounds[i]
                        isfinite(m.xl[i]) && (st.zL[i] = st.mu / (st.x[i] - m.xl[i]))
                        isfinite(m.xu[i]) && (st.zU[i] = st.mu / (m.xu[i] - st.x[i]))
                    end
                end
                _relax_bounds_around!(m, st.x, st.mu)
                continue
            end
            return _slacked_final_result(m, st, :diverged, iter, opts)
        end
        st.x .= st.x .+ α .* dx
        st.s .= st.s .+ α .* ds
        st.lamE .+= α .* dlam
        # the row multipliers (the constraint duals) take the
        # line-search-scaled step (scale_duals_with_step_length = true)
        st.lamI .+= α .* dyI_buf
        # the bound duals take their own fraction-to-boundary step (the WB
        # bound_dual_step_length — not the line-search-scaled), with the
        # same adaptive tau
        τz = max(0.99, 1.0 - st.mu)
        αz = 1.0
        @inbounds for i in 1:mI
            dzS_buf[i] < -1e-16 && (αz = min(αz, -τz * st.zS[i] / dzS_buf[i]))
        end
        st.zS .+= αz .* dzS_buf
        αz = 1.0
        @inbounds for i in 1:n
            dzL_buf[i] < -1e-16 && (αz = min(αz, -τz * st.zL[i] / dzL_buf[i]))
        end
        st.zL .+= αz .* dzL_buf
        αz = 1.0
        @inbounds for i in 1:n
            dzU_buf[i] < -1e-16 && (αz = min(αz, -τz * st.zU[i] / dzU_buf[i]))
        end
        st.zU .+= αz .* dzU_buf
        # the κ_Σ reset (Ipopt Eq. 16): the bound duals stay in the
        # centering range [μ/(κ_Σ d), κ_Σ μ/d] with κ_Σ = 1e10
        @inbounds for i in 1:mI
            coef = st.mu / st.s[i]
            st.zS[i] = clamp(st.zS[i], coef / 1e10, 1e10 * coef)
        end
        @inbounds for i in 1:n
            m.fixed_bounds[i] && continue
            if isfinite(m.xl[i])
                coef = st.mu / (st.x[i] - m.xl[i])
                st.zL[i] = clamp(st.zL[i], coef / 1e10, 1e10 * coef)
            end
            if isfinite(m.xu[i])
                coef = st.mu / (m.xu[i] - st.x[i])
                st.zU[i] = clamp(st.zU[i], coef / 1e10, 1e10 * coef)
            end
        end
        # the adaptive τ (→ 1 as μ → 0) can round a step exactly onto a
        # bound once the (1-τ) slack falls below the FP resolution; move
        # the bound outward instead of letting the barrier Hessian see a
        # zero slack (Ipopt's AdjustVariableBounds / Uno's
        # relax_bounds_around)
        _relax_bounds_around!(m, st.x, st.mu)
        # the slack side of the same adjustment: the zS/s curvature needs
        # the slacks strictly positive at the deep μ
        min_slack = eps() * min(1.0, st.mu)
        @inbounds for i in 1:mI
            st.s[i] = max(st.s[i], min_slack)
        end

        # --- μ update (Ipopt Eq. 7, the Uno/Ipopt scalings) ---
        # the primal-dual error from the explicit multipliers, scaled by
        # the multiplier 1-norm over the system size
        # (residual_scaling_threshold = 100). The centrality is the
        # complementarity rc (the shifted products over the slacks and the
        # bounds).
        nlb = count(i -> !m.fixed_bounds[i] && isfinite(m.xl[i]), 1:m.n)
        nub = count(i -> !m.fixed_bounds[i] && isfinite(m.xu[i]), 1:m.n)
        sc_stat = max(
            1.0,
            (sum(abs, st.lamI) + sum(abs, st.lamE) + sum(abs, st.zS) +
             sum(abs, st.zL) + sum(abs, st.zU)) / (100 * (mE + mI + nlb + nub)),
        )
        sc_comp = max(
            1.0,
            (sum(abs, st.zS) + sum(abs, st.zL) + sum(abs, st.zU)) / (100 * max(mI + nlb + nub, 1)),
        )
        centrality = rc_inf
        E_mu = max(dual_inf / sc_stat, primal_inf, centrality / sc_comp)
        # the WB while-form: while E_μ ≤ k_ε·μ (k_ε = 10), μ ←
        # max(μ_min/10, min(k_μ μ, μ^θ_μ)), recomputing only the centrality
        # after each decrease (the stationarity and the primal measures are
        # μ-independent within the iteration)
        decrease_mu() = begin
            st.mu = max(
                opts.mu_min / 10,
                min(opts.mu_linear_decrease_factor * st.mu, st.mu^opts.mu_superlinear_decrease_power),
            )
        end
        while E_mu <= 10.0 * st.mu
            old_mu = st.mu
            decrease_mu()
            st.mu >= old_mu && break # the terminal barrier reached
            centrality = maximum(abs, st.zS .* st.s .- st.mu)
            E_mu = max(dual_inf / sc_stat, primal_inf, centrality / sc_comp)
        end
        # the forced decrease after two consecutive tiny steps with the
        # small dual directions (Uno's force_barrier_parameter_decrease)
        if force_μ
            decrease_mu()
        end
        # the condensed-form escape (strongly evidenced): at the
        # degenerately active sets (the cost-piece definitions) the
        # stationarity residual pins at ~6e3 while the primal is feasible —
        # the WB tiny-step detector cannot fire (the direction is not below
        # the machine-epsilon threshold) and μ deadlocks. The primal
        # feasibility alone then unblocks the barrier parameter.
        if !force_μ && primal_inf <= 100 * opts.tol && E_mu > 10.0 * st.mu
            decrease_mu()
        end

        opts.verbose && println(
            "iter $iter: mu = $(st.mu), primal_inf = $primal_inf, dual = $dual_inf, f = $(st.f)",
        )
        if time() - t0 > opts.max_time
            return _slacked_final_result(m, st, :max_iter, iter, opts)
        end
    end
    return _slacked_final_result(m, st, :max_iter, opts.max_iter, opts)
end

function _slacked_final_result(
    m::IPMModel, st::SlackedState, status::Symbol, iterations::Int, opts::IPMOptions
)
    fmin = m.obj === nothing ? 0.0 : Float64(m.obj(st.x))
    return IPMResult(copy(st.x), fmin, status, m.counter[], iterations)
end

# Offset of the k-th slacked nonlinear inequality constraint within the λI
# vector.
function _lamI_offset(m::IPMModel, k::Int)
    offset = 1
    for j in 1:(k - 1)
        m.nlineq_barrier[j] && continue
        offset += getdim(m.nlineqs[j])
    end
    return offset
end

# ---------------------------------------------------------------------------
# Krylov operator for the slacked mode
# ---------------------------------------------------------------------------

mutable struct SlackedKKTOp
    m::IPMModel
    st::SlackedState
    opts::IPMOptions
    δw::Float64
    δc::Float64
    σx::Vector{Float64}
    precond::Vector{Float64}
end

function SlackedKKTOp(
    m::IPMModel, st::SlackedState, opts::IPMOptions, δw::Float64, δc::Float64
)
    σx = _slacked_sigma_x(st, m, opts)
    n, mE, mI = st.n, st.mE, st.mI
    d = fill(max(δc, 1.0), n + mE + mI)
    @inbounds for i in 1:n
        d[i] = max(abs(σx[i]) + δw, 1.0)
    end
    @inbounds for i in 1:mI
        d[n + mE + i] += st.s[i]^2 / st.mu
    end
    return SlackedKKTOp(m, st, opts, δw, δc, σx, d)
end

Base.size(op::SlackedKKTOp) = (op.st.n + op.st.mE + op.st.mI, op.st.n + op.st.mE + op.st.mI)
Base.size(op::SlackedKKTOp, d::Int) = size(op)[d]
Base.eltype(::SlackedKKTOp) = Float64

function LinearAlgebra.mul!(y, op::SlackedKKTOp, u)
    m = op.m
    st = op.st
    n, mE, mI = st.n, st.mE, st.mI
    dx = view(u, 1:n)
    dλ = view(u, (n + 1):(n + mE + mI))
    yx = view(y, 1:n)
    yλ = view(y, (n + 1):(n + mE + mI))
    # (1,1)
    if m.jump !== nothing
        _jump_slacked_lagrangian_hessprod!(yx, m, st.x, dx, st.lamE, st.lamI)
    else
        hvp!(yx, _slacked_lagrangian(m, st.lamE, st.lamI), st.x, dx)
    end
    for (k, (c, set, mode)) in enumerate(m.setcons)
        effm = _eff_mode(mode, st.mu, op.opts)
        bar = similar(yx)
        sd_barrier_hess_x_prod!(
            bar, c, set, st.x, dx, Val(effm), op.opts.barrier.sd_type, op.opts
        )
        yx .+= st.mu .* bar
    end
    @inbounds for i in 1:n
        yx[i] += (op.σx[i] + op.δw) * dx[i]
    end
    # (1,2): J' dλ (eq rows + slacked ineq rows)
    offset = 1
    if m.jump !== nothing
        Jsl = _jump_slacked_jacobian(m, st.x)
        mul!(yx, Jsl', dλ, 1.0, 1.0)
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
        for (k, c) in enumerate(m.nlineqs)
            m.nlineq_barrier[k] && continue
            d = getdim(c)
            jtprod!(yx, c, st.x, view(dλ, offset:(offset + d - 1)))
            offset += d
        end
    end
    if m.linAineq !== nothing && any(.!m.lin_ineq_barrier)
        mask = m.lin_ineq_barrier
        As = m.linAineq[.!mask, :]
        mul!(yx, As', view(dλ, offset:(offset + size(As, 1) - 1)), 1.0, 1.0)
        offset += size(As, 1)
    end
    # (2,1): J dx
    offset = 1
    if m.jump !== nothing
        Jsl = _jump_slacked_jacobian(m, st.x)
        mul!(yλ, Jsl, dx)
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
        for (k, c) in enumerate(m.nlineqs)
            m.nlineq_barrier[k] && continue
            d = getdim(c)
            v = jacprod(c, st.x, dx)
            yλ[offset:(offset + d - 1)] .= v
            offset += d
        end
    end
    if m.linAineq !== nothing && any(.!m.lin_ineq_barrier)
        mask = m.lin_ineq_barrier
        As = m.linAineq[.!mask, :]
        mul!(view(yλ, offset:(offset + size(As, 1) - 1)), As, dx)
        offset += size(As, 1)
    end
    # (2,2)
    @inbounds for i in 1:(mE + mI)
        yλ[i] -= op.δc * dλ[i]
    end
    @inbounds for i in 1:mI
        yλ[mE + i] -= (st.s[i]^2 / st.mu) * dλ[mE + i]
    end
    return y
end
