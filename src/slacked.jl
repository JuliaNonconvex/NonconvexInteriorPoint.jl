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
    lamE::Vector{Float64}
    lamI::Vector{Float64}
    gf::Vector{Float64} # barrier gradient in x (bounds + sets + barriered ineqs)
    cE::Vector{Float64}
    cI::Vector{Float64} # slacked ineq rows only
    J::Matrix{Float64} # (mE + mI) × n
    f::Float64
    mu::Float64
    last_E::Float64 # previous barrier KKT error (stagnation detection)
    K::Matrix{Float64}
    rhs::Vector{Float64}
    sol::Vector{Float64}
    vals::Vector{Float64}
    V::Matrix{Float64}
end

function SlackedState(m::IPMModel, x::Vector{Float64}, s::Vector{Float64}, mu::Float64)
    n = m.n
    mE = NonconvexInteriorPoint.mE(m)
    mI = length(s)
    N = n + mE + mI
    st = SlackedState(
        n,
        mE,
        mI,
        copy(x),
        copy(s),
        zeros(mE),
        zeros(mI),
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
        # rowsbar spans all constraints (JuMP + native + linear); g only
        # holds the evaluator rows, so index only its inequality block here
        jump_rows = [i for i in 1:min(jm.nineq, length(rowsbar)) if rowsbar[i]]
        vcat(
            g[jump_rows],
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
            m.fixed_bounds[i] && continue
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
    if m.linAineq !== nothing && any(m.lin_ineq_barrier)
        v = m.linAineq * x .- m.linbineq
        mask = m.lin_ineq_barrier
        w = -_scalar_barrier_deriv.(-v[mask], mu, sel.ineq_type)
        mul!(g, m.linAineq[mask, :]', w, 1.0, 1.0)
    end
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
            φ += m.obj_scale * (m.rho / 2) * sum(abs2, v)
        end
        for c in m.relaxed_ineqs
            v = c(x)
            φ += m.obj_scale * (m.rho / 2) * sum(abs2, max.(v, 0.0))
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
        if !isempty(m.con_scale)
            sc = m.con_scale
            nE = length(cE)
            nE > 0 && (cE .*= sc[1:nE])
            length(cI) > 0 && (cI .*= sc[(nE + 1):(nE + length(cI))])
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
        if !isempty(m.con_scale)
            sc = m.con_scale
            for r in 1:size(st.J, 1)
                sc[r] == 1.0 || (view(st.J, r, :) .*= sc[r])
            end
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
function assemble_slacked_kkt!(
    st::SlackedState, m::IPMModel, opts::IPMOptions, δw::Float64, δc::Float64
)
    n, mE, mI = st.n, st.mE, st.mI
    N = n + mE + mI
    fill!(st.K, 0.0)
    # (1,1): Lagrangian Hessian (slacked constraints) + set barrier Hessians +
    # bound barrier diagonal + δw I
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
    σx = _slacked_sigma_x(st, m, opts)
    K11 = view(st.K, 1:n, 1:n)
    copyto!(K11, H)
    @inbounds for i in 1:n
        K11[i, i] += σx[i] + δw
    end
    # (1,2)/(2,1) and (2,2)
    copyto!(view(st.K, 1:n, (n + 1):N), st.J')
    copyto!(view(st.K, (n + 1):N, 1:n), st.J)
    K22 = view(st.K, (n + 1):N, (n + 1):N)
    for i in 1:(mE + mI)
        K22[i, i] = -δc
    end
    @inbounds for i in 1:mI
        K22[mE + i, mE + i] -= st.s[i]^2 / st.mu
    end
    # right-hand side
    gx = st.gf .+ view(st.J, :, :)' * [st.lamE; st.lamI]
    st.rhs[1:n] .= .-gx
    st.rhs[(n + 1):(n + mE)] .= .-st.cE
    @inbounds for i in 1:mI
        st.rhs[n + mE + i] = -st.cI[i] + (st.s[i]^2 * st.lamI[i] / st.mu - 2 * st.s[i])
    end
    return nothing
end

# Cached sparse slacked-KKT structure: the pattern is static (the
# slacked-lagrangian Hessian structure, the slacked Jacobian structure,
# the σx and Σ diagonals); the symbolic LDL factorization is built once.
# Structural slacked Jacobian pattern in the dense layout [evaluator
# equality rows; linear-equality pins; evaluator slacked inequality rows].
function _jump_slacked_jacobian_structure(m::IPMModel)
    jm = m.jump
    n = m.n
    jr, jc = NonconvexCore.jump_jacobian_structure(jm)
    rowsbar = ineq_barrier_rows(m)
    nlin = m.linAeq === nothing ? 0 : size(m.linAeq, 1)
    eq_count = jm.neq + nlin
    pos_map = Dict{Int,Int}()
    c = 0
    for i in 1:jm.nineq
        rowsbar[i] && continue
        c += 1
        pos_map[i] = eq_count + c
    end
    I = Int[]
    J = Int[]
    seen = Set{Tuple{Int,Int}}()
    for k in eachindex(jr)
        row, col = jr[k], jc[k]
        if row <= jm.nineq
            rowsbar[row] && continue
            r = pos_map[row]
        else
            r = row - jm.nineq
        end
        if !((n + r, col) in seen)
            push!(seen, (n + r, col)); push!(I, n + r); push!(J, col)
        end
        if !((col, n + r) in seen)
            push!(seen, (col, n + r)); push!(I, col); push!(J, n + r)
        end
    end
    if m.linAeq !== nothing
        Ar = rowvals(m.linAeq)
        for col in 1:size(m.linAeq, 2)
            for k in nzrange(m.linAeq, col)
                rr = n + jm.neq + Ar[k]
                if !((rr, col) in seen)
                    push!(seen, (rr, col)); push!(I, rr); push!(J, col)
                end
                if !((col, rr) in seen)
                    push!(seen, (col, rr)); push!(I, col); push!(J, rr)
                end
            end
        end
    end
    return I, J
end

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
    # structural Jacobian pattern (do not rely on numerical zeros at one
    # point: an entry that happens to vanish initially must still be in the
    # sparse cache when it becomes nonzero later)
    JI, JJ = _jump_slacked_jacobian_structure(m)
    for k in eachindex(JI)
        entries[(JI[k], JJ[k])] = nothing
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
    # LDLFactorizations requires only the upper triangle (row <= col)
    iu = findall(k -> I[k] <= J[k], eachindex(I))
    F = LDLFactorizations.ldl(
        Symmetric(sparse(I[iu], J[iu], ones(length(iu)), N, N))
    )
    return SparseKKTCache(I, J, pos, F, zeros(length(I)), N)
end

# The sparse slacked Jacobian in the dense layout [evaluator equality rows;
# linear-equality pins; evaluator slacked inequality rows], matching st.cE/
# st.cI and the λE/λI block split. (Callers restrict this path to pure
# evaluator models via _can_use_sparse_kkt.)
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
    isempty(parts) && return spzeros(0, m.n)
    Jsl = reduce(vcat, parts)
    if !isempty(m.con_scale)
        Jsl = Diagonal(m.con_scale) * Jsl
    end
    return Jsl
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
            D = F.d # the diagonal vector (F.D is a Diagonal matrix)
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

function solve_slacked_kkt_dense!(
    st::SlackedState, m::IPMModel, opts::IPMOptions;
    δc0::Float64=1e-8, keep_rhs::Bool=false,
)
    n = st.n
    δc = δc0
    δw = 1e-10
    rhs0 = keep_rhs ? copy(st.rhs) : nothing
    for trial in 1:14
        assemble_slacked_kkt!(st, m, opts, δw, δc)
        rhs0 === nothing || copyto!(st.rhs, rhs0)
        if _scaled_eigen_kkt_solve!(st, n)
            return true
        end
        δc *= 10.0
        δw = max(δw * 100.0, 1e-4)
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

function _slacked_ds(st::SlackedState)
    ds = similar(st.s)
    @inbounds for i in 1:st.mI
        ds[i] =
            -(st.s[i]^2 / st.mu) * st.sol[st.n + st.mE + i] -
            (st.s[i]^2 * st.lamI[i] / st.mu - st.s[i])
    end
    return ds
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
    # NOTE: the WB adaptive factor τ = max(τ_min, 1 - μ) goes here once the
    # filter line search (WB gap 5) provides the feasibility pressure — with
    # the current exact-penalty Armijo, the near-full endgame steps wander
    # out of the feasible region after the μ-stagnation escape. The bound
    # relaxation below already handles the on-bound rounding it introduces.
    α = opts.tau * αmax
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

# Second-order correction (Uno's BacktrackingLineSearch::
# compute_second_order_directions, EQPSolver::compute_second_order_correction):
# when the full fraction-to-boundary trial was rejected and its constraint
# residuals did not improve (the Maratos effect), solve the SAME
# factorization with only the constraint part of the right-hand side changed.
# r_soc = c(x_trial) + α0·c(x_current) (initialize_second_order_corrections),
# updated after each rejected SOC trial as r_soc = α_soc·r_soc + c(x_trial_soc)
# (update_second_order_corrections). The SOC trial is accepted against the
# ORIGINAL predicted reduction α0·dφ (the Ipopt remark: the SOC corrects the
# existing direction rather than proposing a new one). At most
# SOC_max_iterations = 4 SOC steps; the loop stops when the trial's
# infeasibility exceeds 0.99 × the pre-SOC infeasibility
# (SOC_infeasibility_fraction). On success the SOC direction and its bound
# step length are copied into dx/ds/dlam and (true, α_soc) returned.
function _slacked_soc!(
    st::SlackedState,
    m::IPMModel,
    opts::IPMOptions,
    ν::Float64,
    φ0::Float64,
    dφ::Float64,
    α0::Float64,
    dx::AbstractVector,
    ds::AbstractVector,
    dlam::AbstractVector,
    xt::AbstractVector,
    stt::AbstractVector,
    h_trial::Float64,
    cE_trial::AbstractVector,
    cI_trial::AbstractVector;
    filter_ctx::Union{Nothing,NamedTuple}=nothing,
)
    n, mE, mI = st.n, st.mE, st.mI
    rE = cE_trial .+ α0 .* st.cE
    rI = (cI_trial .+ stt) .+ α0 .* (st.cI .+ st.s)
    h_old = h_trial
    cE_new = similar(cE_trial)
    cI_new = similar(cI_trial)
    for _ in 1:4
        # the SOC RHS: the primal part is reused from the main solve, only
        # the constraint part changes (the centering terms stay)
        st.rhs[(n + 1):(n + mE)] .= .-rE
        @inbounds for i in 1:mI
            st.rhs[n + mE + i] =
                -rI[i] + (st.s[i]^2 * st.lamI[i] / st.mu - 2 * st.s[i])
        end
        # the WB "same factorization": solve the already-assembled st.K with
        # the SOC RHS directly. NOTE: the dense solve functions must NOT be
        # used here — they re-assemble the RHS from the state and would
        # discard the SOC right-hand side.
        ok = if _can_use_sparse_kkt(m, opts; slacked=true) && n + mE + mI > 600
            solve_slacked_kkt_sparse!(st, m, opts) ||
                solve_slacked_kkt_dense!(st, m, opts; keep_rhs=true)
        else
            _scaled_eigen_kkt_solve!(st, n)
        end
        ok || return false, 0.0, false
        dxs = view(st.sol, 1:n)
        dlams = view(st.sol, (n + 1):(n + mE + mI))
        dss = _slacked_ds(st)
        αsoc = _slacked_bound_step(st.x, st.s, dxs, dss, m, opts, st.mu)
        αsoc > 1e-14 || return false, 0.0, false
        xt .= st.x .+ αsoc .* dxs
        stt .= st.s .+ αsoc .* dss
        if filter_ctx === nothing
            φ = slacked_merit(m, st, xt, stt, opts; ν=ν)
            if isfinite(φ) && φ <= φ0 + 1e-4 * α0 * dφ
                dx .= dxs
                ds .= dss
                dlam .= dlams
                return true, αsoc, false
            end
        else
            φbt = slacked_barrier_value(m, xt, stt, st.mu, opts)
            htype_soc = false
            soc_ok = false
            if isfinite(φbt)
                θt = _slacked_filter_theta!(cE_new, cI_new, m, xt, stt)
                β = opts.filter_beta
                γ = opts.slacked_filter_gamma
                pred = -αsoc * filter_ctx.dφbar
                switching = pred > 0.0 &&
                    αsoc * ((-filter_ctx.dφbar)^opts.switching_merit_exponent) >
                    opts.switching_delta *
                    max(filter_ctx.θ_cur, 0.0)^opts.switching_infeasibility_exponent
                if θt < β * filter_ctx.theta_upper
                    if switching && filter_ctx.θ_cur <= filter_ctx.theta_min
                        actual = filter_ctx.φbar_cur - φbt
                        if actual >= opts.filter_armijo_fraction * max(0.0, pred)
                            soc_ok = true
                        end
                    elseif filter_ctx.θ_cur > 0.0 &&
                        (θt < β * filter_ctx.θ_cur ||
                         φbt < filter_ctx.φbar_cur - γ * filter_ctx.θ_cur) &&
                        _slacked_filter_acceptable(
                            filter_ctx.filter, θt, φbt, β, γ
                        )
                        soc_ok = true
                        htype_soc = true
                    end
                end
            end
            if soc_ok
                dx .= dxs
                ds .= dss
                dlam .= dlams
                return true, αsoc, htype_soc
            end
        end
        # update: r_soc = α_soc·r_soc + c(x_trial_soc)
        eval_slacked_cons!(cE_new, cI_new, m, xt)
        h_new = max(
            isempty(cE_new) ? 0.0 : maximum(abs, cE_new),
            isempty(cI_new) ? 0.0 : maximum(abs, cI_new .+ stt; init=0.0),
        )
        h_new > 0.99 * h_old && return false, 0.0, false
        rE .= αsoc .* rE .+ cE_new
        rI .= αsoc .* rI .+ (cI_new .+ stt)
        h_old = h_new
    end
    return false, 0.0, false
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

# Stationarity residual r_x = g + J_E' yE + J_I' yI (each block once).
function _slacked_stationarity!(rstat::AbstractVector, m::IPMModel, st::SlackedState)
    copyto!(rstat, st.gf)
    if m.jump !== nothing
        # _jump_slacked_jacobian returns [slacked inequalities; equalities]
        Jsl = _jump_slacked_jacobian(m, st.x)
        mul!(rstat, Jsl', [st.lamI; st.lamE], 1.0, 1.0)
    else
        _jteq_λ!(rstat, m, st.x, st.lamE)
        for (k, c) in enumerate(m.nlineqs)
            m.nlineq_barrier[k] && continue
            d = getdim(c)
            jtprod!(
                rstat,
                c,
                st.x,
                view(st.lamI, _lamI_offset(m, k):(_lamI_offset(m, k) + d - 1)),
            )
        end
        if m.linAineq !== nothing && any(.!m.lin_ineq_barrier)
            mask = m.lin_ineq_barrier
            n_nl_sl = sum(
                getdim(c) for (c, b) in zip(m.nlineqs, m.nlineq_barrier) if !b; init=0
            )
            As = m.linAineq[.!mask, :]
            mul!(
                rstat,
                As',
                view(st.lamI, (n_nl_sl + 1):(n_nl_sl + size(As, 1))),
                1.0,
                1.0,
            )
        end
    end
    return rstat
end

# Fill the slacked KKT right-hand side from the current state without
# requiring the dense Jacobian st.J (sparse/Krylov paths).
function _fill_slacked_rhs!(st::SlackedState, m::IPMModel)
    n, mE, mI = st.n, st.mE, st.mI
    rstat = zeros(n)
    _slacked_stationarity!(rstat, m, st)
    st.rhs[1:n] .= .-rstat
    st.rhs[(n + 1):(n + mE)] .= .-st.cE
    @inbounds for i in 1:mI
        st.rhs[n + mE + i] =
            -st.cI[i] + (st.s[i]^2 * st.lamI[i] / st.mu - 2 * st.s[i])
    end
    return st.rhs
end

# Evaluate objective/barrier gradient/constraint residuals at st.x and
# return the primal feasibility, stationarity, and gradient-scale measures.
function _slacked_eval_residuals!(m::IPMModel, st::SlackedState, opts::IPMOptions)
    st.f = _aug_objective(m, st.x)
    m.counter[] += 1 + length(m.relaxed_eqs) + length(m.relaxed_ineqs)
    slacked_barrier_gradient!(st.gf, m, st.x, st.s, st.mu, opts)
    eval_slacked_cons!(st.cE, st.cI, m, st.x)
    cI_all = zeros(NonconvexInteriorPoint.mI(m))
    cE_all = zeros(st.mE)
    eval_nonlinear_cons!(cE_all, cI_all, m, st.x)
    eval_linear_cons!(cE_all, cI_all, m, st.x)
    primal_inf = max(
        isempty(cE_all) ? 0.0 : maximum(abs, cE_all),
        isempty(cI_all) ? 0.0 : maximum(v -> max(v, 0.0), cI_all),
        _set_violation(m, st.x),
    )
    rstat = zeros(length(st.gf))
    _slacked_stationarity!(rstat, m, st)
    dual_inf = isempty(rstat) ? 0.0 : maximum(abs, rstat)
    scale = max(1.0, isempty(st.gf) ? 0.0 : maximum(abs, st.gf))
    return primal_inf, dual_inf, scale
end

function _reset_function_scaling!(m::IPMModel)
    m.obj_scale = 1.0
    empty!(m.con_scale)
    return m
end

# IPOPT/Uno-style gradient-based function scaling for the pure evaluator
# slacked path: objective scaled to gradient norm <= 100; each constraint
# row scaled to Jacobian row norm <= 100 (lower bound 1e-8).
function _setup_slacked_scaling!(m::IPMModel, x::AbstractVector)
    _reset_function_scaling!(m)
    m.jump === nothing && return m
    m.jump_obj || return m
    m.n_jump_ineq == m.jump.nineq || return m
    m.n_jump_eq == m.jump.neq || return m
    length(m.nleqs) == (m.n_jump_eq > 0 ? 1 : 0) || return m
    length(m.nlineqs) == (m.n_jump_ineq > 0 ? 1 : 0) || return m
    isempty(m.setcons) || return m
    isempty(m.relaxed_eqs) || return m
    isempty(m.relaxed_ineqs) || return m
    m.linAineq === nothing || return m
    g = zeros(m.n)
    _objective_gradient(m, x, g)
    gn = maximum(abs, g; init = 0.0)
    if isfinite(gn) && gn > 0.0
        m.obj_scale = clamp(100.0 / gn, 1e-8, 1.0)
    end
    J = _jump_slacked_jacobian_sparse(m, x)
    mE_ = NonconvexInteriorPoint.mE(m)
    mI_ = n_slacked_rows(m)
    size(J, 1) == mE_ + mI_ || (m.obj_scale = 1.0; return m)
    rn = zeros(mE_ + mI_)
    for col in 1:size(J, 2)
        for k in nzrange(J, col)
            r = J.rowval[k]
            rn[r] = max(rn[r], abs(J.nzval[k]))
        end
    end
    m.con_scale = [
        (isfinite(rn[i]) && rn[i] > 0.0) ? clamp(100.0 / rn[i], 1e-8, 1.0) : 1.0 for
        i in 1:(mE_ + mI_)
    ]
    return m
end

# WB / IPOPT filter: progress infeasibility (L1 of the slacked constraint
# residuals cE and cI + s) and filtered barrier-objective measure.
function _slacked_filter_theta!(
    cE::AbstractVector, cI::AbstractVector, m::IPMModel, x::AbstractVector, s::AbstractVector
)
    eval_slacked_cons!(cE, cI, m, x)
    tE = isempty(cE) ? 0.0 : sum(abs, cE)
    tI = isempty(cI) ? 0.0 : sum(abs, cI .+ s)
    return tE + tI
end

function _slacked_filter_acceptable(
    filter::Vector{Tuple{Float64,Float64}},
    θ::Float64,
    φ::Float64,
    β::Float64,
    γ::Float64,
)
    @inbounds for (θj, φj) in filter
        (θ < β * θj || φ < φj - γ * θj) || return false
    end
    return true
end

function _slacked_filter_add!(
    filter::Vector{Tuple{Float64,Float64}},
    θ::Float64,
    φ::Float64,
    β::Float64,
    γ::Float64,
)
    # an existing entry dominates the new pair if the new pair is not
    # acceptable with respect to it
    for (θj, φj) in filter
        (θ < β * θj || φ < φj - γ * θj) || return filter
    end
    # drop entries whose forbidden region is contained in the new one
    filter2 = Tuple{Float64,Float64}[]
    for (θj, φj) in filter
        if θ <= θj && (φ - γ * θ) <= (φj - γ * θj)
            continue
        end
        push!(filter2, (θj, φj))
    end
    push!(filter2, (θ, φ))
    resize!(filter, length(filter2))
    copyto!(filter, filter2)
    return filter
end

function _ipm_solve_slacked!(m::IPMModel, opts::IPMOptions, x0::Vector{Float64})
    n = m.n
    mE = NonconvexInteriorPoint.mE(m)
    mI = n_slacked_rows(m)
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
    x = _init_x!(copy(x0), m, opts)
    for (k, (c, set, em)) in enumerate(m.setcons)
        barrier_strictly_feasible(c, set, x) || throw(
            ArgumentError(
                "initial point is not strictly feasible for set constraint $k " *
                "($(typeof(set))); IPMAlg requires a strictly feasible start for PSD constraints",
            ),
        )
    end
    # feasibility stage for infeasible starts (the slacks absorb the
    # inequality violations by construction, but the bounds and equalities
    # still benefit from a pre-barrier feasibility push)
    if !_strictly_feasible_zone(m, x)
        opts.verbose && println("feasibility stage: restoring feasibility")
        _feasibility_stage!(m, x, opts; slacked=true)
    end
    if opts.line_search === :filter && opts.function_scaling
        _setup_slacked_scaling!(m, x)
    else
        _reset_function_scaling!(m)
    end
    cE0 = zeros(mE)
    cI0 = zeros(mI)
    eval_slacked_cons!(cE0, cI0, m, x)
    # Uno/IPOPT slack initialization for the filter path: s = -cI pushed
    # into the positive interior by the default absolute push (k1 = 1e-2).
    # The legacy exact-penalty merit path keeps the original +1 slack push.
    s = if opts.line_search === :filter
        [max(-cI0[i], 1e-2) for i in 1:mI]
    else
        [max(-cI0[i] + 1.0, 1.0) for i in 1:mI]
    end
    mu = opts.mu_init
    st = SlackedState(m, x, s, mu)
    @inbounds for i in 1:mI
        st.lamI[i] = mu / s[i]
    end
    _lsq_multipliers!(st, m, opts)
    xt = similar(x)
    stt = similar(s)
    cE_trial = zeros(mE)
    cI_trial = zeros(mI)
    nstall = 0
    fhist = fill(Inf, 3)
    prev_dual = Inf
    slacked_filter = Tuple{Float64,Float64}[]
    _theta0_work = zeros(mE)
    _thetaI_work = zeros(mI)
    initial_theta = _slacked_filter_theta!(_theta0_work, _thetaI_work, m, st.x, st.s)
    theta_upper = max(opts.filter_upper_bound, opts.filter_upper_bound_factor * initial_theta)
    theta_min = opts.filter_small_infeasibility_factor * max(1.0, initial_theta)
    filter_mu = st.mu
    restorations = 0

    for iter in 1:opts.max_iter
        # --- evaluate ---
        primal_inf, dual_inf, scale = _slacked_eval_residuals!(m, st, opts)
        mode === :direct && assemble_slacked_jacobian!(st, m)
        if opts.line_search === :filter && st.mu != filter_mu
            # a new barrier subproblem invalidates the old (theta, phi) filter
            empty!(slacked_filter)
            filter_mu = st.mu
            θr = sum(abs, st.cE) + sum(abs, st.cI .+ st.s)
            initial_theta = θr
            theta_upper = max(
                opts.filter_upper_bound, opts.filter_upper_bound_factor * θr
            )
            theta_min = opts.filter_small_infeasibility_factor * max(1.0, θr)
        end

        # --- convergence ---
        if st.mu <= opts.mu_min && primal_inf <= opts.tol && dual_inf <= opts.tol * scale
            return _slacked_final_result(m, st, :converged, iter, opts)
        end
        # practical convergence only at the terminal barrier: the projected
        # (NNLS) stationarity covers degenerate active sets (cost-piece
        # definitions) where the raw residual cannot shrink further
        if st.mu <= opts.mu_min && primal_inf <= opts.tol
            gf_true = zeros(m.n)
            _objective_gradient(m, st.x, gf_true)
            m.obj_scale != 1.0 && (gf_true ./= m.obj_scale)
            dual_proj = _projected_dual(m, st.x, gf_true)
            proj_scale = max(1.0, maximum(abs, gf_true; init = 0.0))
            if dual_proj <= max(100 * opts.tol * proj_scale, 1e-4)
                return _slacked_final_result(m, st, :converged, iter, opts)
            end
        end

        # --- KKT solve ---
        _fill_slacked_rhs!(st, m)
        ok = if mode === :direct
            if _can_use_sparse_kkt(m, opts; slacked=true) && n + mE + mI > 600
                solve_slacked_kkt_sparse!(st, m, opts) ||
                    solve_slacked_kkt_dense!(st, m, opts)
            else
                solve_slacked_kkt_dense!(st, m, opts)
            end
        else
            true
        end
        if mode === :krylov
            op = SlackedKKTOp(m, st, opts, 1e-10, 1e-8)
            prec = if n + mE + mI <= 1500
                H = if m.jump !== nothing
                    _jump_slacked_lagrangian_hessian!(zeros(n, n), m, st.x, st.lamE, st.lamI)
                else
                    try
                        value_hessian(_slacked_lagrangian(m, st.lamE, st.lamI), st.x)
                    catch
                        zeros(n, n)
                    end
                end
                for (k, (c, set, mode2)) in enumerate(m.setcons)
                    Hh = similar(H)
                    sd_barrier_hess_x!(
                        Hh, c, set, st.x, Val(_eff_mode(mode2, st.mu, opts)),
                        opts.barrier.sd_type, opts,
                    )
                    H .+= st.mu .* Hh
                end
                σx = _slacked_sigma_x(st, m, opts)
                @inbounds for i in 1:n
                    H[i, i] += σx[i] + 1e-10
                end
                bp = KKTBlockPrecond(H, view(op.precond, (n + 1):(n + mE + mI)), n)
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
            ok = stats.solved
            ok && (st.sol .= sol)
        end
        ok || (ok = solve_slacked_kkt_dense!(st, m, opts))
        ok || return _slacked_final_result(m, st, :diverged, iter, opts)
        dx = view(st.sol, 1:n)
        dlam = view(st.sol, (n + 1):(n + mE + mI))
        dlamI = view(dlam, (mE + 1):(mE + mI))
        ds = _slacked_ds(st)
        # the direction must be a descent for the merit; if the Krylov solve
        # produced a poor direction, fall back to the dense factorization
        # the exact-penalty weight must dominate the *next* multipliers
        # λ + dλ, not just the current ones — otherwise the Newton direction
        # is not a merit-descent direction (observed: dφ > 0, α → 1e-6 crawl)
        ν = max(
            1.0,
            maximum(abs, st.lamE; init=0.0) + maximum(abs, view(dlam, 1:mE)),
            maximum(abs, st.lamI; init=0.0) + maximum(abs, dlamI) + 10.0,
        )
        # directional derivative of the slacked exact-penalty merit, as the
        # theoretical upper bound g'd - ν‖c‖₁: the linearized ‖c + Jd‖
        # variant overestimates the penalty change for nonlinear rows (the
        # quadratic curvature term dominates for large steps) and rejects
        # legitimate Newton corrections
        dφbar = dot(st.gf, dx) - st.mu * (isempty(st.s) ? 0.0 : sum(ds ./ st.s))
        dφ =
            dφbar -
            ν * (sum(abs, st.cE) + sum(abs, st.cI .+ st.s))
        if dφ >= 0.0 && mode === :krylov
            ok = solve_slacked_kkt_dense!(st, m, opts)
            ok || return _slacked_final_result(m, st, :diverged, iter, opts)
            dx = view(st.sol, 1:n)
            dlam = view(st.sol, (n + 1):(n + mE + mI))
            dlamI = view(dlam, (mE + 1):(mE + mI))
            ds = _slacked_ds(st)
            dφbar = dot(st.gf, dx) - st.mu * (isempty(st.s) ? 0.0 : sum(ds ./ st.s))
            dφ =
                dφbar -
                ν * (sum(abs, st.cE) + sum(abs, st.cI .+ st.s))
        end

        # --- backtracking: WB filter (IPOPT preset) or exact-penalty merit ---
        α = _slacked_bound_step(st.x, st.s, dx, ds, m, opts, st.mu)
        α0 = α
        φ0 = slacked_merit(m, st, st.x, st.s, opts; ν=ν)
        h0 = max(
            isempty(st.cE) ? 0.0 : maximum(abs, st.cE),
            isempty(st.cI) ? 0.0 : maximum(abs, st.cI .+ st.s; init=0.0),
        )
        θ_cur = sum(abs, st.cE) + sum(abs, st.cI .+ st.s)
        φbar_cur = opts.line_search === :filter ?
            slacked_barrier_value(m, st.x, st.s, st.mu, opts) : Inf
        accepted = false
        htype = false
        while α > 1e-14
            xt .= st.x .+ α .* dx
            stt .= st.s .+ α .* ds
            if opts.line_search === :filter
                φbt = slacked_barrier_value(m, xt, stt, st.mu, opts)
                if isfinite(φbt)
                    θt = _slacked_filter_theta!(cE_trial, cI_trial, m, xt, stt)
                    pred = -α * dφbar
                    β = opts.filter_beta
                    γ = opts.slacked_filter_gamma
                    switching = pred > 0.0 &&
                        α * ((-dφbar)^opts.switching_merit_exponent) >
                        opts.switching_delta * max(θ_cur, 0.0)^opts.switching_infeasibility_exponent
                    if θt < β * theta_upper
                        if switching && θ_cur <= theta_min
                            actual = φbar_cur - φbt
                            if actual >= opts.filter_armijo_fraction * max(0.0, pred)
                                accepted = true
                                break
                            end
                        else
                            if θ_cur > 0.0 &&
                                (θt < β * θ_cur ||
                                 φbt < φbar_cur - γ * θ_cur) &&
                                _slacked_filter_acceptable(
                                    slacked_filter, θt, φbt, β, γ
                                )
                                htype = true
                                accepted = true
                                break
                            end
                        end
                    end
                end
            else
                φ = slacked_merit(m, st, xt, stt, opts; ν=ν)
                if isfinite(φ) && φ <= φ0 + 1e-4 * α * dφ
                    accepted = true
                    break
                end
            end
            if α == α0 && mode === :direct
                if opts.line_search === :filter
                    # cE_trial/cI_trial were just evaluated for the trial
                    h_trial = max(
                        isempty(cE_trial) ? 0.0 : maximum(abs, cE_trial),
                        isempty(cI_trial) ? 0.0 :
                        maximum(abs, cI_trial .+ stt; init=0.0),
                    )
                else
                    eval_slacked_cons!(cE_trial, cI_trial, m, xt)
                    h_trial = max(
                        isempty(cE_trial) ? 0.0 : maximum(abs, cE_trial),
                        isempty(cI_trial) ? 0.0 :
                        maximum(abs, cI_trial .+ stt; init=0.0),
                    )
                end
                if h_trial >= h0
                    sol0 = copy(st.sol)
                    rhs0 = copy(st.rhs)
                    ctx = opts.line_search === :filter ?
                        (
                            filter = slacked_filter,
                            θ_cur = θ_cur,
                            φbar_cur = φbar_cur,
                            dφbar = dφbar,
                            theta_upper = theta_upper,
                            theta_min = theta_min,
                        ) : nothing
                    ok, αsoc, htype_soc = _slacked_soc!(
                        st, m, opts, ν, φ0, dφ, α0,
                        dx, ds, dlam, xt, stt, h_trial, cE_trial, cI_trial;
                        filter_ctx = ctx,
                    )
                    copyto!(st.rhs, rhs0)
                    if ok
                        α = αsoc
                        accepted = true
                        htype = htype_soc
                        break
                    end
                    st.sol .= sol0
                end
            end
            α *= 0.5
        end
        if htype
            _slacked_filter_add!(
                slacked_filter, θ_cur, φbar_cur, opts.filter_beta, opts.slacked_filter_gamma
            )
        end
        if !accepted
            if primal_inf <= 100 * opts.tol && dual_inf <= max(100 * opts.tol, 1e-4)
                return _slacked_final_result(m, st, :converged, iter, opts)
            end
            # restoration fallback: if the line search deadlocks away from
            # feasibility, project back to feasibility and restart the
            # barrier/dual state from there
            if primal_inf > max(10 * opts.tol, 1e-6) && restorations < 3
                restorations += 1
                x_old = copy(st.x)
                _feasibility_stage!(m, st.x, opts; slacked=true)
                cE_r = zeros(mE)
                cI_r = zeros(mI)
                eval_slacked_cons!(cE_r, cI_r, m, st.x)
                viol_new = max(
                    isempty(cE_r) ? 0.0 : maximum(abs, cE_r),
                    isempty(cI_r) ? 0.0 : maximum(v -> max(v, 0.0), cI_r),
                )
                if viol_new < primal_inf
                    st.s .= if opts.line_search === :filter
                        [max(-cI_r[i], 1e-2) for i in 1:mI]
                    else
                        [max(-cI_r[i] + 1.0, 1.0) for i in 1:mI]
                    end
                    fill!(st.lamE, 0.0)
                    for i in 1:mI
                        st.lamI[i] = st.mu / st.s[i]
                    end
                    st.mu = opts.mu_init
                    _lsq_multipliers!(st, m, opts)
                    if opts.line_search === :filter
                        empty!(slacked_filter)
                        θr = _slacked_filter_theta!(
                            _theta0_work, _thetaI_work, m, st.x, st.s
                        )
                        filter_mu = st.mu
                        initial_theta = θr
                        theta_upper = max(
                            opts.filter_upper_bound,
                            opts.filter_upper_bound_factor * θr,
                        )
                        theta_min = opts.filter_small_infeasibility_factor * max(1.0, θr)
                    end
                    st.last_E = Inf
                    nstall = 0
                    prev_dual = Inf
                    continue
                else
                    st.x .= x_old
                end
            end
            return _slacked_final_result(m, st, :diverged, iter, opts)
        end
        st.x .= st.x .+ α .* dx
        st.s .= st.s .+ α .* ds
        αd = opts.scale_duals_with_step_length ? α : 1.0
        # keep lamI nonnegative with a dual fraction-to-boundary cap
        @inbounds for i in 1:mI
            if dlamI[i] < 0.0
                αmax_i = -st.lamI[i] / dlamI[i]
                αmax_i >= 0.0 && (αd = min(αd, 0.995 * αmax_i))
            end
        end
        αd = max(αd, 0.0)
        st.lamE .+= αd .* view(dlam, 1:mE)
        # the λI are the row duals of the slacked constraints; their
        # positivity is safeguarded by the separate dual step length above
        st.lamI .+= αd .* dlamI
        st.lamI .= max.(st.lamI, 0.0)
        # μ-aware slack floor: the fixed s_min clamp freezes the slacks far
        # above the central path once μ falls below it (s* ≈ μ/λ*), pinning
        # the implied multipliers λI = μ/s near zero and turning the Σ block
        # μ/s² into a damping wall for the multiplier updates.
        st.s .= max.(st.s, min(opts.s_min, 1e-3 * st.mu))
        # the adaptive τ (→ 1 as μ → 0) can round a step exactly onto a
        # bound once the (1-τ) slack falls below the FP resolution; move
        # the bound outward instead of letting the barrier Hessian see a
        # zero slack (Ipopt's AdjustVariableBounds / Uno's
        # relax_bounds_around)
        _relax_bounds_around!(m, st.x, st.mu)
        # recompute residuals at the accepted point before the μ update
        # (never mix pre-step primal/stationarity values with post-step duals)
        primal_inf, dual_inf, scale = _slacked_eval_residuals!(m, st, opts)

        # --- μ update (Ipopt Eq. 7, the Uno/Ipopt scalings) with a
        # stagnation escape ---
        # the primal-dual error from the explicit multipliers, scaled by
        # the multiplier 1-norm over the system size
        # (residual_scaling_threshold = 100): the degenerately active sets
        # (cost-piece definitions) carry large phantom duals and no longer
        # pin the stationarity measure. The centrality is the shifted
        # complementarity λI·s - μ in the product form (Uno's
        # compute_centrality_error).
        nlb = count(i -> !m.fixed_bounds[i] && isfinite(m.xl[i]), 1:m.n)
        nub = count(i -> !m.fixed_bounds[i] && isfinite(m.xu[i]), 1:m.n)
        sc_stat = max(
            1.0,
            (sum(abs, st.lamI) + sum(abs, st.lamE)) / (100 * (mE + mI + nlb + nub)),
        )
        sc_comp = max(1.0, sum(abs, st.lamI) / (100 * max(mI, 1)))
        centrality = isempty(st.lamI) ? 0.0 : maximum(abs, st.lamI .* st.s .- st.mu)
        E_mu = max(dual_inf / sc_stat, primal_inf, centrality / sc_comp)
        stagnant = st.last_E <= 1.1 * E_mu
        st.last_E = E_mu
        # the WB Eq. 7 decrease: μ ← max(μ_min, min(k_μ μ, μ^θ_μ)) — the
        # same formula for the quality rule and the forced (stagnation)
        # decreases (Uno's force_barrier_parameter_decrease)
        if E_mu <= opts.theta_mu * st.mu
            # NOTE: the WB while-form (μ can drop several times per
            # iteration once E_μ is tiny, recomputing the centrality) goes
            # here with the filter line search (WB gap 5); the exact-penalty
            # Armijo cannot follow the multi-drop steps and loosens the
            # endgame. Single decrease for now.
            st.mu = max(
                opts.mu_min,
                min(
                    opts.mu_linear_decrease_factor * st.mu,
                    st.mu^opts.mu_superlinear_decrease_power,
                ),
            )
        elseif E_mu <= 1e-3 ||
            primal_inf <= 100 * opts.tol ||
            (stagnant && primal_inf <= 1e-3)
            st.mu = max(opts.mu_min, opts.mu_linear_decrease_factor * st.mu)
        end

        opts.verbose && println(
            "iter $iter: mu = $(st.mu), primal_inf = $primal_inf, dual = $dual_inf, f = $(st.f)",
        )
        if time() - t0 > opts.max_time
            return _slacked_final_result(m, st, :max_iter, iter, opts)
        end
        # global stall: at the terminal barrier, the state has stopped
        # moving (frozen objective and residuals) — further iterations
        # cannot improve anything; let _slacked_final_result apply the
        # practical-convergence upgrade instead of burning max_iter
        fhist[iter % 3 + 1] = st.f
        fwindow = abs(st.f - fhist[(iter + 1) % 3 + 1]) <= 1e-8 * max(abs(st.f), 1.0)
        if st.mu <= opts.mu_min
            if fwindow && abs(dual_inf - prev_dual) <= 1e-8 * max(dual_inf, 1.0)
                nstall += 1
            else
                nstall = 0
            end
            prev_dual = dual_inf
            nstall >= 2 && return _slacked_final_result(m, st, :max_iter, iter, opts)
        end
    end
    return _slacked_final_result(m, st, :max_iter, opts.max_iter, opts)
end

function _slacked_final_result(
    m::IPMModel, st::SlackedState, status::Symbol, iterations::Int, opts::IPMOptions
)
    if status in (:diverged, :max_iter)
        cI_all = zeros(NonconvexInteriorPoint.mI(m))
        cE_all = zeros(st.mE)
        eval_nonlinear_cons!(cE_all, cI_all, m, st.x)
        eval_linear_cons!(cE_all, cI_all, m, st.x)
        primal_inf = max(
            isempty(cE_all) ? 0.0 : maximum(abs, cE_all),
            isempty(cI_all) ? 0.0 : maximum(v -> max(v, 0.0), cI_all),
            _set_violation(m, st.x),
        )
        rstat = zeros(length(st.gf))
        _slacked_stationarity!(rstat, m, st)
        dual_inf = isempty(rstat) ? 0.0 : maximum(abs, rstat)
        # the projected test uses the true objective gradient: the explicit
        # multipliers in rstat and the barrier terms must not be
        # double-counted by the NNLS
        gf_true = zeros(m.n)
        _objective_gradient(m, st.x, gf_true)
        m.obj_scale != 1.0 && (gf_true ./= m.obj_scale)
        dual_proj = _projected_dual(m, st.x, gf_true)
        proj_scale = max(1.0, maximum(abs, gf_true; init = 0.0))
        if primal_inf <= max(100 * opts.tol, 1e-6) &&
            dual_proj <= max(100 * opts.tol * proj_scale, 1e-4)
            status = :converged
        end
    end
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
    Jsl::Any # cached slacked Jacobian [slacked I; equality E] (JuMP models)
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
    Jsl = m.jump === nothing ? nothing : _jump_slacked_jacobian(m, st.x)
    return SlackedKKTOp(m, st, opts, δw, δc, σx, d, Jsl)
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
    # (1,2): J' dλ (dλ layout is [equality rows; slacked ineq rows])
    if m.jump !== nothing
        Jsl = op.Jsl::Matrix{Float64} # rows [slacked I; equality E]
        mul!(yx, view(Jsl, (mI + 1):(mI + mE), :)', view(dλ, 1:mE), 1.0, 1.0)
        mul!(yx, view(Jsl, 1:mI, :)', view(dλ, (mE + 1):(mE + mI)), 1.0, 1.0)
    else
        offset = 1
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
        if m.linAineq !== nothing && any(.!m.lin_ineq_barrier)
            mask = m.lin_ineq_barrier
            As = m.linAineq[.!mask, :]
            mul!(yx, As', view(dλ, offset:(offset + size(As, 1) - 1)), 1.0, 1.0)
        end
    end
    # (2,1): J dx
    if m.jump !== nothing
        Jsl = op.Jsl::Matrix{Float64}
        mul!(view(yλ, 1:mE), view(Jsl, (mI + 1):(mI + mE), :), dx)
        mul!(view(yλ, (mE + 1):(mE + mI)), view(Jsl, 1:mI, :), dx)
    else
        offset = 1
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
        if m.linAineq !== nothing && any(.!m.lin_ineq_barrier)
            mask = m.lin_ineq_barrier
            As = m.linAineq[.!mask, :]
            mul!(view(yλ, offset:(offset + size(As, 1) - 1)), As, dx)
        end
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
