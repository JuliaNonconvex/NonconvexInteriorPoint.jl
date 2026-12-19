# JuMP-converted models: first- and second-order derivatives read from the
# shared MathOptInterface evaluator (the evaluator mutates internal buffers
# and cannot be traced by AD backends, so every derivative of a
# JuMP-converted model goes through these paths). The evaluator provides
# σ·∇²f + Σ μᵢ·∇²cᵢ for the whole model in one sparse pass; the rank-one
# ∇cᵢ∇cᵢ' terms of the barrier Hessian are added from its Jacobian.

# Second derivative of the scalar barriers (d²φ/dt² of `_scalar_barrier`).
function _scalar_barrier_second_deriv(t::Real, mu::Real, type::Symbol)
    if type === :log
        return mu / t^2
    elseif type === :inv
        return 2mu / t^3
    elseif type === :quad
        return 3mu / t^4
    end
    return throw(ArgumentError("unknown scalar barrier type :$(type)"))
end

# Evaluator weights for the barrier Hessian of a JuMP-converted model:
# `mu_w` are the ∇²cᵢ coefficients (−φ'(sᵢ)), `r1_w` the ∇cᵢ∇cᵢ' coefficients
# (φ''(sᵢ)), with the constraint values written into `gvals`. Equality rows
# (whose Hessians do not enter the primal barrier) and non-barriered
# inequality rows get zero weights.
function _jump_barrier_weights!(
    mu_w::AbstractVector,
    r1_w::AbstractVector,
    gvals::AbstractVector,
    m::IPMModel,
    x::AbstractVector,
    mu::Float64,
    opts::IPMOptions;
    skip_values::Bool=false,
    rowsbar::Union{Nothing,AbstractVector{Bool}}=nothing,
)
    jm = m.jump
    sel = opts.barrier
    rowsbar = rowsbar === nothing ? ineq_barrier_rows(m) : rowsbar
    skip_values || NonconvexCore.jump_constraint_values!(jm, gvals, x)
    ε = 1e-6
    feasible = all(i -> !(rowsbar[i] && gvals[i] > -ε), 1:jm.nineq)
    strict = m.strict[] || feasible
    fill!(mu_w, 0.0)
    fill!(r1_w, 0.0)
    for i in 1:jm.nineq
        rowsbar[i] || continue
        s = -gvals[i]
        if strict || s > ε
            mu_w[i] = -_scalar_barrier_deriv(s, mu, sel.ineq_type)
            r1_w[i] = _scalar_barrier_second_deriv(s, mu, sel.ineq_type)
        else
            # violated or near-boundary row: the merit keeps the C¹ linear
            # extension (bounded), but the Newton system carries the C²
            # quadratic curvature μ/ε² so the feasibility-restoring
            # direction stays well-conditioned
            mu_w[i] = mu / ε
            r1_w[i] = mu / ε^2
        end
    end
    return mu_w, r1_w
end

# Bound-barrier curvature for the JuMP Hessians: the strict second
# derivative, or zero on the linear extension (d ≤ ε in the extended
# regime).
function _jump_bound_curvature(
    m::IPMModel, x::AbstractVector, i::Int, mu::Float64, opts::IPMOptions, strict::Bool
)
    sel = opts.barrier
    cur = 0.0
    m.fixed_bounds[i] && return cur # pinned by an equality row, no curvature
    if isfinite(m.xl[i])
        d = x[i] - m.xl[i]
        cur += if strict || d > 1e-6
            _scalar_barrier_second_deriv(d, mu, sel.box_type)
        else
            mu / 1e-12
        end
    end
    if isfinite(m.xu[i])
        d = m.xu[i] - x[i]
        cur += if strict || d > 1e-6
            _scalar_barrier_second_deriv(d, mu, sel.box_type)
        else
            mu / 1e-12
        end
    end
    return cur
end

# Cached fast barrier gradient for pure evaluator-backed JuMP models:
# reuses the fixed Jacobian/Jacobian-transpose buffers and evaluator scratch
# vectors, avoiding a fresh sparse Jacobian construction on every Newton step.
function _jump_barrier_gradient_cached!(
    g::AbstractVector,
    m::IPMModel,
    x::AbstractVector,
    mu::Float64,
    opts::IPMOptions,
    cache::SparseKKTCache,
)
    jm = m.jump
    sel = opts.barrier
    nineq, neq = jm.nineq, jm.neq
    fill!(g, 0.0)
    NonconvexCore.jump_objective_gradient!(jm, g, x)
    m.obj_scale != 1.0 && (g .*= m.obj_scale)
    ε = 1e-6
    rowsbar = cache.barrier_rows
    gvals = cache.gvals
    if nineq + neq > 0 && !(cache.jac_valid && cache.jac_x == x)
        fill!(gvals, 0.0)
        NonconvexCore.jump_constraint_values!(jm, gvals, x)
        _update_sparse_kkt_jacobian!(cache, m, x)
    end
    feasible = true
    @inbounds for i in 1:min(nineq, length(rowsbar))
        rowsbar[i] && gvals[i] > -ε && (feasible = false)
    end
    if sel.box
        @inbounds for i in 1:m.n
            m.fixed_bounds[i] && continue
            isfinite(m.xl[i]) && (x[i] - m.xl[i] <= ε && (feasible = false))
            isfinite(m.xu[i]) && (m.xu[i] - x[i] <= ε && (feasible = false))
        end
    end
    strict = m.strict[] || feasible
    w = cache.grad_w
    fill!(w, 0.0)
    if nineq > 0
        # The extended barrier's linear regime is per-row: constraints
        # farther than ε inside keep their logarithmic derivative, matching
        # _jump_barrier_weights! and the Hessian.
        @inbounds for i in 1:min(nineq, length(rowsbar))
            rowsbar[i] || continue
            s = -gvals[i]
            if strict
                s > 0.0 && (w[i] = -_scalar_barrier_deriv(s, mu, sel.ineq_type))
            elseif s > ε
                w[i] = -_scalar_barrier_deriv(s, mu, sel.ineq_type)
            else
                w[i] = mu / ε
            end
        end
        Jt = cache.Jtmat::SparseMatrixCSC{Float64,Int}
        mul!(g, Jt, w, 1.0, 1.0)
    end
    if sel.box
        @inbounds for i in 1:m.n
            m.fixed_bounds[i] && continue
            if isfinite(m.xl[i])
                d = x[i] - m.xl[i]
                g[i] +=
                    (strict || d > ε) ? _scalar_barrier_deriv(d, mu, sel.box_type) : -mu / ε
            end
            if isfinite(m.xu[i])
                d = m.xu[i] - x[i]
                g[i] -=
                    (strict || d > ε) ? _scalar_barrier_deriv(d, mu, sel.box_type) : -mu / ε
            end
        end
    end
    return g
end

# Gradient of the barrier objective for a JuMP-converted model: the signed
# objective gradient from the evaluator, the barriered-inequality terms
# J'·w (w = −φ'(s) in the feasible regime, μ/ε in the extended regime) and
# the bound barriers. Mirrors the generic `barrier_gradient!` branches.
function _jump_barrier_gradient!(
    g::AbstractVector, m::IPMModel, x::AbstractVector, mu::Float64, opts::IPMOptions
)
    jm = m.jump
    sel = opts.barrier
    nineq, neq = jm.nineq, jm.neq
    nji = m.n_jump_ineq
    if m.jump_obj
        NonconvexCore.jump_objective_gradient!(jm, g, x)
        m.obj_scale != 1.0 && (g .*= m.obj_scale)
        # the evaluator objective excludes the relaxed-constraint penalties
        for c in m.relaxed_eqs
            v = c(x)
            jtprod!(g, c, x, m.obj_scale .* m.rho .* v)
        end
        for c in m.relaxed_ineqs
            v = c(x)
            jtprod!(g, c, x, m.obj_scale .* m.rho .* max.(v, 0.0))
        end
    else
        _, go = value_gradient(_aug_obj_closure(m), x)
        go === nothing ? fill!(g, 0.0) : copyto!(g, go)
    end
    # Pure-slacked fast path: with no barriered inequalities the gradient is
    # just the objective gradient plus the box barrier (no temporary
    # constraint arrays or inequality Jacobians).
    if !any(m.nlineq_barrier) && (m.linAineq === nothing || !any(m.lin_ineq_barrier))
        feasible = true
        if sel.box
            @inbounds for i in 1:m.n
                m.fixed_bounds[i] && continue
                isfinite(m.xl[i]) && (x[i] - m.xl[i] <= 1e-6 && (feasible = false))
                isfinite(m.xu[i]) && (m.xu[i] - x[i] <= 1e-6 && (feasible = false))
            end
            strict = m.strict[] || feasible
            @inbounds for i in 1:m.n
                m.fixed_bounds[i] && continue
                if isfinite(m.xl[i])
                    d = x[i] - m.xl[i]
                    g[i] += strict ? _scalar_barrier_deriv(d, mu, sel.box_type) : -mu / 1e-6
                end
                if isfinite(m.xu[i])
                    d = m.xu[i] - x[i]
                    g[i] -= strict ? _scalar_barrier_deriv(d, mu, sel.box_type) : -mu / 1e-6
                end
            end
        end
        return g
    end
    rowsbar = ineq_barrier_rows(m)
    jump_barrier_rows = [i for i in 1:min(nineq, length(rowsbar)) if rowsbar[i]]
    gvals = isempty(jump_barrier_rows) ? Float64[] : zeros(nineq + neq)
    if !isempty(jump_barrier_rows)
        NonconvexCore.jump_constraint_values!(jm, gvals, x)
    end
    # native barriered inequality values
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
    feasible = if isempty(jump_barrier_rows)
        true
    else
        all(i -> !(rowsbar[i] && gvals[i] > -ε), 1:nineq)
    end
    feasible &= all(v -> v <= -ε, native_vals)
    if sel.box
        @inbounds for i in 1:m.n
            m.fixed_bounds[i] && continue
            isfinite(m.xl[i]) && (x[i] - m.xl[i] <= ε && (feasible = false))
            isfinite(m.xu[i]) && (m.xu[i] - x[i] <= ε && (feasible = false))
        end
    end
    strict = m.strict[] || feasible
    if !isempty(jump_barrier_rows)
        w = zeros(nineq + neq)
        for i in jump_barrier_rows
            s = -gvals[i]
            if strict
                s > 0.0 && (w[i] = -_scalar_barrier_deriv(s, mu, sel.ineq_type))
            elseif s > ε
                w[i] = -_scalar_barrier_deriv(s, mu, sel.ineq_type)
            else
                w[i] = mu / ε
            end
        end
        if any(!iszero, w)
            J = NonconvexCore.jump_jacobian(jm, x)
            g .+= J' * w
        end
    end
    # native barriered rows: the adjoint (pullback) of each constraint
    for (k, c) in enumerate(m.nlineqs)
        (nji > 0 ? k > 1 : true) && m.nlineq_barrier[k] || continue
        v = _vec(c(x))
        wn = if strict
            -_scalar_barrier_deriv.(-v, mu, sel.ineq_type)
        else
            map(vi -> -vi > ε ? -_scalar_barrier_deriv(-vi, mu, sel.ineq_type) : mu / ε, v)
        end
        jtprod!(g, c, x, wn)
    end
    if m.linAineq !== nothing && any(m.lin_ineq_barrier)
        v = m.linAineq * x .- m.linbineq
        mask = m.lin_ineq_barrier
        wn = if strict
            -_scalar_barrier_deriv.(-v, mu, sel.ineq_type)
        else
            map(vi -> -vi > ε ? -_scalar_barrier_deriv(-vi, mu, sel.ineq_type) : mu / ε, v)
        end
        mul!(g, m.linAineq[mask, :]', wn[mask], 1.0, 1.0)
    end
    if sel.box
        @inbounds for i in 1:m.n
            m.fixed_bounds[i] && continue
            if isfinite(m.xl[i])
                d = x[i] - m.xl[i]
                g[i] +=
                    (strict || d > ε) ? _scalar_barrier_deriv(d, mu, sel.box_type) : -mu / ε
            end
            if isfinite(m.xu[i])
                d = m.xu[i] - x[i]
                g[i] -=
                    (strict || d > ε) ? _scalar_barrier_deriv(d, mu, sel.box_type) : -mu / ε
            end
        end
    end
    return g
end

# The dense barrier Hessian ∇²φ_μ of a JuMP-converted model: the evaluator's
# Lagrangian Hessian with obj_factor = 1 and the barrier weights, plus the
# rank-one ∇cᵢ∇cᵢ' terms and the bound-barrier diagonals.
# Native part of the barrier for mixed models: the objective and relaxed
# penalties when they are not JuMP-backed, and the native barriered
# inequalities (no bounds — the bound curvature is added separately).
# AD-differentiable; `jump_feasible` carries the JuMP rows' feasibility so
# the strict/extension switch is shared.
function _native_barrier_part(
    m::IPMModel, x::AbstractVector, mu::Float64, opts::IPMOptions, jump_feasible::Bool
)
    sel = opts.barrier
    nji = m.n_jump_ineq
    φ = 0.0
    if m.jump_obj
        for c in m.relaxed_eqs
            v = c(x)
            φ += m.obj_scale * (m.rho / 2) * sum(abs2, v)
        end
        for c in m.relaxed_ineqs
            v = c(x)
            φ += m.obj_scale * (m.rho / 2) * sum(abs2, max.(v, 0.0))
        end
    else
        f = _aug_objective(m, x)
        isfinite(f) || return Inf
        φ = f
    end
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
    strict = m.strict[] || (jump_feasible && all(v -> v <= -ε, native_vals))
    if strict
        for v in native_vals
            v < 0 || return Inf
            φ += _scalar_barrier(-v, mu, sel.ineq_type)
        end
    else
        for v in native_vals
            φ += mu * _log_barrier_ext(-v, ε)
        end
    end
    return φ
end

# Whether the native part carries anything (objective/relaxed when not
# JuMP-backed, or native barriered inequalities).
function _has_native_barrier_part(m::IPMModel)
    m.jump === nothing && return true
    m.jump_obj || return true
    !isempty(m.relaxed_eqs) && return true
    !isempty(m.relaxed_ineqs) && return true
    nji = m.n_jump_ineq
    for (k, c) in enumerate(m.nlineqs)
        (nji > 0 ? k > 1 : true) && m.nlineq_barrier[k] && return true
    end
    m.linAineq !== nothing && any(m.lin_ineq_barrier) && return true
    return false
end

# The native part's contribution to the dense barrier Hessian.
function _native_barrier_hess!(H::AbstractMatrix, m, x, mu, opts, jump_feasible::Bool)
    _has_native_barrier_part(m) || return H
    ncl = z -> _native_barrier_part(m, z, mu, opts, jump_feasible)
    Hn = try
        value_hessian(ncl, x)
    catch
        return H
    end
    H .+= Hn
    return H
end

function _jump_barrier_hessian!(
    H::AbstractMatrix, m::IPMModel, x::AbstractVector, mu::Float64, opts::IPMOptions
)
    jm = m.jump
    sel = opts.barrier
    n = m.n
    nineq, neq = jm.nineq, jm.neq
    mu_w = zeros(nineq + neq)
    r1_w = zeros(nineq + neq)
    gvals = zeros(nineq + neq)
    _jump_barrier_weights!(mu_w, r1_w, gvals, m, x, mu, opts)
    hvals = zeros(length(jm.hess_rows))
    NonconvexCore.jump_hessian_lagrangian!(
        jm, hvals, x, m.jump_obj ? m.obj_scale : 0.0, mu_w
    )
    fill!(H, 0.0)
    @inbounds for k in eachindex(jm.hess_rows)
        i, j = jm.hess_rows[k], jm.hess_cols[k]
        H[i, j] += hvals[k]
        i == j || (H[j, i] += hvals[k])
    end
    J = Matrix(NonconvexCore.jump_jacobian(jm, x))
    @inbounds for i in 1:nineq
        r1_w[i] == 0.0 && continue
        for a in 1:n, b in 1:n
            H[a, b] += r1_w[i] * J[i, a] * J[i, b]
        end
    end
    # native part (objective/relaxed when not JuMP-backed + native barriers)
    jump_feasible = all(i -> !(ineq_barrier_rows(m)[i] && gvals[i] > -1e-6), 1:nineq)
    _native_barrier_hess!(H, m, x, mu, opts, jump_feasible)
    if sel.box
        ε = 1e-6
        strict_b =
            m.strict[] || all(
                i ->
                    m.fixed_bounds[i] || (
                        (!isfinite(m.xl[i]) || x[i] - m.xl[i] > ε) &&
                        (!isfinite(m.xu[i]) || m.xu[i] - x[i] > ε)
                    ),
                1:n,
            )
        @inbounds for i in 1:n
            H[i, i] += _jump_bound_curvature(m, x, i, mu, opts, strict_b)
        end
    end
    return H
end

# Hessian-vector product ∇²φ_μ(x)·dx for a JuMP-converted model (the
# matrix-free KKT operator): the evaluator product plus the rank-one and
# bound-diagonal terms.
function _jump_barrier_hessprod!(
    y::AbstractVector,
    m::IPMModel,
    x::AbstractVector,
    dx::AbstractVector,
    mu::Float64,
    opts::IPMOptions;
    J=nothing,
)
    jm = m.jump
    sel = opts.barrier
    n = m.n
    nineq, neq = jm.nineq, jm.neq
    mu_w = zeros(nineq + neq)
    r1_w = zeros(nineq + neq)
    gvals = zeros(nineq + neq)
    _jump_barrier_weights!(mu_w, r1_w, gvals, m, x, mu, opts)
    hvals = zeros(length(jm.hess_rows))
    NonconvexCore.jump_hessian_lagrangian!(
        jm, hvals, x, m.jump_obj ? m.obj_scale : 0.0, mu_w
    )
    fill!(y, 0.0)
    @inbounds for k in eachindex(jm.hess_rows)
        i, j = jm.hess_rows[k], jm.hess_cols[k]
        y[i] += hvals[k] * dx[j]
        i == j || (y[j] += hvals[k] * dx[i])
    end
    J === nothing && (J = Matrix(NonconvexCore.jump_jacobian(jm, x)))
    cdx = J * dx
    @inbounds for i in 1:nineq
        r1_w[i] == 0.0 && continue
        for a in 1:n
            y[a] += r1_w[i] * J[i, a] * cdx[i]
        end
    end
    # native part (objective/relaxed when not JuMP-backed + native barriers)
    if _has_native_barrier_part(m)
        jump_feasible = all(i -> !(ineq_barrier_rows(m)[i] && gvals[i] > -1e-6), 1:nineq)
        ncl = z -> _native_barrier_part(m, z, mu, opts, jump_feasible)
        try
            Hn = value_hessian(ncl, x)
            mul!(y, Hn, dx, 1.0, 1.0)
        catch
        end
    end
    if sel.box
        ε = 1e-6
        strict_b =
            m.strict[] || all(
                i ->
                    m.fixed_bounds[i] || (
                        (!isfinite(m.xl[i]) || x[i] - m.xl[i] > ε) &&
                        (!isfinite(m.xu[i]) || m.xu[i] - x[i] > ε)
                    ),
                1:n,
            )
        @inbounds for i in 1:n
            y[i] += _jump_bound_curvature(m, x, i, mu, opts, strict_b) * dx[i]
        end
    end
    return y
end

# The slacked-Lagrangian weights of a JuMP-converted model: the slacked
# inequality multipliers λI on the slacked rows (zero on the barriered rows)
# and the equality multipliers λE.
function _jump_slacked_weights(m::IPMModel, lamE::AbstractVector, lamI::AbstractVector)
    jm = m.jump
    nji = m.n_jump_ineq
    w = zeros(jm.nineq + jm.neq)
    rowsbar = ineq_barrier_rows(m)
    mE_ = NonconvexInteriorPoint.mE(m)
    sc = m.con_scale
    # the slacked jump rows carry the first λI entries; the evaluator
    # constraint-Hessian weights carry the row constraint scale
    k = 1
    for i in 1:jm.nineq
        rowsbar[i] && continue
        sI = isempty(sc) ? 1.0 : sc[mE_ + k]
        w[i] = lamI[k] * sI
        k += 1
    end
    for i in 1:jm.neq
        sE = isempty(sc) ? 1.0 : sc[i]
        w[jm.nineq + i] = lamE[i] * sE
    end
    return w
end

# Combined evaluator weights for the slacked Hessian: the slacked/equality
# multiplier weights plus the barrier weights of any inequalities that remain
# in the barrier. Returns (mu_w, r1_w); r1_w carries the rank-one weights.
function _jump_slacked_barrier_weights!(
    mu_w::AbstractVector,
    r1_w::AbstractVector,
    m::IPMModel,
    x::AbstractVector,
    lamE::AbstractVector,
    lamI::AbstractVector,
    mu::Float64,
    opts::IPMOptions,
)
    fill!(mu_w, 0.0)
    fill!(r1_w, 0.0)
    wsl = _jump_slacked_weights(m, lamE, lamI)
    copyto!(mu_w, wsl)
    if any(m.nlineq_barrier)
        gvals = zeros(length(mu_w))
        tmp = zeros(length(mu_w))
        _jump_barrier_weights!(tmp, r1_w, gvals, m, x, mu, opts)
        @inbounds for i in eachindex(mu_w)
            mu_w[i] += tmp[i]
        end
    end
    return mu_w, r1_w
end

# Dense Hessian of the slacked Lagrangian for a JuMP-converted model.
function _jump_slacked_lagrangian_hessian!(
    H::AbstractMatrix,
    m::IPMModel,
    x::AbstractVector,
    lamE::AbstractVector,
    lamI::AbstractVector;
    mu::Float64=0.0,
    opts::Union{Nothing,IPMOptions}=nothing,
)
    jm = m.jump
    hvals = zeros(length(jm.hess_rows))
    w = zeros(jm.nineq + jm.neq)
    r1_w = zeros(jm.nineq + jm.neq)
    if mu > 0.0 && opts !== nothing
        _jump_slacked_barrier_weights!(w, r1_w, m, x, lamE, lamI, mu, opts)
    else
        copyto!(w, _jump_slacked_weights(m, lamE, lamI))
    end
    NonconvexCore.jump_hessian_lagrangian!(jm, hvals, x, m.jump_obj ? m.obj_scale : 0.0, w)
    fill!(H, 0.0)
    @inbounds for k in eachindex(jm.hess_rows)
        i, j = jm.hess_rows[k], jm.hess_cols[k]
        H[i, j] += hvals[k]
        i == j || (H[j, i] += hvals[k])
    end
    if any(>(0.0), r1_w)
        Jsp = NonconvexCore.jump_jacobian(jm, x)
        Jt = SparseMatrixCSC(Jsp')
        @inbounds for i in 1:jm.nineq
            r1_w[i] == 0.0 && continue
            rng = nzrange(Jt, i)
            for ia in rng
                a = Jt.rowval[ia]
                va = Jt.nzval[ia]
                for ib in rng
                    b = Jt.rowval[ib]
                    H[a, b] += r1_w[i] * va * Jt.nzval[ib]
                end
            end
        end
    end
    # the native part (objective/relaxed when not JuMP-backed, the native
    # equality and slacked-inequality multiplier terms) via AD
    if _has_native_slacked_lagrangian(m)
        ncl = z -> _native_slacked_lagrangian_value(m, z, lamE, lamI)
        try
            H .+= value_hessian(ncl, x)
        catch
        end
    end
    return H
end

# Hessian-vector product of the slacked Lagrangian for a JuMP-converted
# model.
function _jump_slacked_lagrangian_hessprod!(
    y::AbstractVector,
    m::IPMModel,
    x::AbstractVector,
    dx::AbstractVector,
    lamE::AbstractVector,
    lamI::AbstractVector;
    mu::Float64=0.0,
    opts::Union{Nothing,IPMOptions}=nothing,
)
    jm = m.jump
    hvals = zeros(length(jm.hess_rows))
    w = zeros(jm.nineq + jm.neq)
    r1_w = zeros(jm.nineq + jm.neq)
    if mu > 0.0 && opts !== nothing
        _jump_slacked_barrier_weights!(w, r1_w, m, x, lamE, lamI, mu, opts)
    else
        copyto!(w, _jump_slacked_weights(m, lamE, lamI))
    end
    NonconvexCore.jump_hessian_lagrangian!(jm, hvals, x, m.jump_obj ? m.obj_scale : 0.0, w)
    fill!(y, 0.0)
    @inbounds for k in eachindex(jm.hess_rows)
        i, j = jm.hess_rows[k], jm.hess_cols[k]
        y[i] += hvals[k] * dx[j]
        i == j || (y[j] += hvals[k] * dx[i])
    end
    if any(>(0.0), r1_w)
        Jsp = NonconvexCore.jump_jacobian(jm, x)
        cdx = Jsp * dx
        @inbounds for i in 1:jm.nineq
            r1_w[i] == 0.0 && continue
            mul!(y, Jsp[i, :]', r1_w[i] * cdx[i], 1.0, 1.0)
        end
    end
    if _has_native_slacked_lagrangian(m)
        ncl = z -> _native_slacked_lagrangian_value(m, z, lamE, lamI)
        try
            y .+= hvp(ncl, x, dx)
        catch
        end
    end
    return y
end

# The slacked KKT's constraint Jacobian for a JuMP-converted model: the
# slacked inequality rows followed by the equality rows.
function _jump_slacked_jacobian(m::IPMModel, x::AbstractVector)
    jm = m.jump
    nji, nje = m.n_jump_ineq, m.n_jump_eq
    parts = Matrix{Float64}[]
    if nji > 0
        J = Matrix(NonconvexCore.jump_jacobian(jm, x))
        rowsbar = ineq_barrier_rows(m)
        rows = [i for i in 1:jm.nineq if !rowsbar[i]]
        push!(parts, J[rows, :])
    end
    # native slacked inequality rows (masked)
    for (k, c) in enumerate(m.nlineqs)
        (nji > 0 ? k > 1 : true) && !m.nlineq_barrier[k] || continue
        _, J = value_jacobian(c, x)
        push!(parts, Matrix(J))
    end
    if m.linAineq !== nothing && any(.!m.lin_ineq_barrier)
        push!(parts, Matrix(m.linAineq[.!m.lin_ineq_barrier, :]))
    end
    # equality rows
    if nje > 0
        push!(
            parts,
            Matrix(
                NonconvexCore.jump_jacobian(jm, x)[(jm.nineq + 1):(jm.nineq + jm.neq), :]
            ),
        )
    end
    for c in m.nleqs[(nje > 0 ? 2 : 1):end]
        _, J = value_jacobian(c, x)
        push!(parts, Matrix(J))
    end
    if m.linAeq !== nothing # fixed-variable pins live in the linear block
        push!(parts, Matrix(m.linAeq))
    end
    isempty(parts) && return zeros(0, m.n)
    Jsl = reduce(vcat, parts)
    if !isempty(m.con_scale)
        mE_ = NonconvexInteriorPoint.mE(m)
        mI_ = n_slacked_rows(m)
        sc = m.con_scale
        rowscale = vcat(sc[(mE_ + 1):(mE_ + mI_)], sc[1:mE_])
        Jsl = Diagonal(rowscale) * Jsl
    end
    return Jsl
end

# Pure-evaluator JuMP model fast path for the exact-penalty merit: one
# evaluator constraint-value pass, reusable scratch buffer, no temporary
# vectors for the barrier rows or constraint copies.
function _can_fast_jump_merit(m::IPMModel, opts::IPMOptions)
    m.jump === nothing && return false
    m.jump_obj || return false
    jm = m.jump
    m.n_jump_ineq == jm.nineq || return false
    m.n_jump_eq == jm.neq || return false
    length(m.nlineqs) == (jm.nineq > 0 ? 1 : 0) || return false
    length(m.nleqs) == (jm.neq > 0 ? 1 : 0) || return false
    isempty(m.setcons) || return false
    isempty(m.relaxed_eqs) || return false
    isempty(m.relaxed_ineqs) || return false
    m.linAineq === nothing || return false
    (jm.nineq == 0 || all(m.nlineq_barrier)) || return false
    return true
end

function _jump_penalty_merit(
    m::IPMModel,
    st::IPMState,
    x::AbstractVector,
    opts::IPMOptions,
    ν::Float64,
    gvals::Vector{Float64};
    cached_gvals::Union{Nothing,AbstractVector}=nothing,
    cached_f::Union{Nothing,Float64}=nothing,
)
    jm = m.jump
    sel = opts.barrier
    f = if cached_f === nothing
        m.obj_scale * (
            if m.jump_obj
                jm.objective_sign * Float64(NonconvexCore.jump_objective_value(jm, x))
            else
                (m.obj === nothing ? 0.0 : Float64(m.obj(x)))
            end
        )
    else
        cached_f
    end
    isfinite(f) || return Inf
    φ = f
    nineq, neq = jm.nineq, jm.neq
    g = if cached_gvals === nothing
        length(gvals) == nineq + neq || resize!(gvals, nineq + neq)
        NonconvexCore.jump_constraint_values!(jm, gvals, x)
        gvals
    else
        cached_gvals
    end
    ε = 1e-6
    feasible = true
    @inbounds for i in 1:nineq
        g[i] > -ε && (feasible = false)
    end
    if sel.box
        @inbounds for i in 1:m.n
            m.fixed_bounds[i] && continue
            isfinite(m.xl[i]) && (x[i] - m.xl[i] <= ε && (feasible = false))
            isfinite(m.xu[i]) && (m.xu[i] - x[i] <= ε && (feasible = false))
        end
    end
    if m.strict[] || feasible
        @inbounds for i in 1:nineq
            v = g[i]
            v < 0 || return Inf
            φ += _scalar_barrier(-v, st.mu, sel.ineq_type)
        end
        if sel.box
            @inbounds for i in 1:m.n
                m.fixed_bounds[i] && continue
                if isfinite(m.xl[i])
                    d = x[i] - m.xl[i]
                    d <= 0 && return Inf
                    φ += _scalar_barrier(d, st.mu, sel.box_type)
                end
                if isfinite(m.xu[i])
                    d = m.xu[i] - x[i]
                    d <= 0 && return Inf
                    φ += _scalar_barrier(d, st.mu, sel.box_type)
                end
            end
        end
    else
        @inbounds for i in 1:nineq
            φ += st.mu * _log_barrier_ext(-g[i], ε)
        end
        if sel.box
            @inbounds for i in 1:m.n
                m.fixed_bounds[i] && continue
                isfinite(m.xl[i]) && (φ += st.mu * _log_barrier_ext(x[i] - m.xl[i], ε))
                isfinite(m.xu[i]) && (φ += st.mu * _log_barrier_ext(m.xu[i] - x[i], ε))
            end
        end
    end
    pen = 0.0
    @inbounds for i in 1:neq
        pen += abs(g[nineq + i])
    end
    if m.linAeq !== nothing
        r = m.linAeq * x .- m.linbeq
        pen += sum(abs, r)
    end
    return φ + ν * pen
end

# Single-pass filter values (barrier objective, L1 constraint violation)
# for the fast evaluator-backed model: one constraint-values pass is shared
# between the barrier objective and theta.
function _jump_filter_phi_theta(
    m::IPMModel, x::AbstractVector, mu::Float64, opts::IPMOptions, gvals::Vector{Float64}
)
    jm = m.jump
    nvals = jm.nineq + jm.neq
    length(gvals) == nvals || resize!(gvals, nvals)
    fill!(gvals, 0.0)
    NonconvexCore.jump_constraint_values!(jm, gvals, x)
    φ = _jump_scalar_barrier_value(m, x, mu, opts; gvals=gvals)
    nineq = jm.nineq
    θ = 0.0
    @inbounds for i in 1:nineq
        v = gvals[i]
        v > 0.0 && (θ += v)
    end
    @inbounds for i in (nineq + 1):(nineq + jm.neq)
        θ += abs(gvals[i])
    end
    if m.linAeq !== nothing
        r = m.linAeq * x .- m.linbeq
        θ += sum(abs, r)
    end
    return φ, θ
end

# Sparse equality-Jacobian products for JuMP-converted models (avoid
# materializing dense equality Jacobians on the sparse KKT path).
function _jump_eq_jac_mul!(
    out::AbstractVector, m::IPMModel, x::AbstractVector, dx::AbstractVector
)
    jm = m.jump
    nje = m.n_jump_eq
    fill!(out, 0.0)
    if nje > 0
        cache = m.kkt_cache
        if cache isa SparseKKTCache &&
            cache.scratch_jm === jm &&
            cache.jac_valid &&
            cache.jac_x == x
            Jt = cache.Jtmat::SparseMatrixCSC{Float64,Int}
            row0 = jm.nineq
            @inbounds for i in 1:nje
                col = row0 + i
                s = 0.0
                for p in nzrange(Jt, col)
                    s += Jt.nzval[p] * dx[Jt.rowval[p]]
                end
                out[i] = s
            end
        else
            J = NonconvexCore.jump_jacobian(jm, x)
            row0 = jm.nineq
            if J isa SparseMatrixCSC
                @inbounds for col in 1:size(J, 2)
                    xj = dx[col]
                    for p in nzrange(J, col)
                        row = J.rowval[p]
                        if row > row0 && row <= row0 + nje
                            out[row - row0] += J.nzval[p] * xj
                        end
                    end
                end
            else
                mul!(view(out, 1:nje), view(J, (row0 + 1):(row0 + nje), :), dx)
            end
        end
    end
    offset = nje + 1
    for c in m.nleqs[(nje > 0 ? 2 : 1):end]
        d = getdim(c)
        out[offset:(offset + d - 1)] .= jacprod(c, x, dx)
        offset += d
    end
    if m.linAeq !== nothing
        mul!(view(out, offset:(offset + size(m.linAeq, 1) - 1)), m.linAeq, dx)
    end
    return out
end

function _jump_eq_jac_tmul!(
    r::AbstractVector, m::IPMModel, x::AbstractVector, lamE::AbstractVector
)
    jm = m.jump
    isempty(lamE) && return r
    nje = m.n_jump_eq
    if nje > 0
        cache = m.kkt_cache
        cached =
            cache isa SparseKKTCache &&
            cache.scratch_jm === jm &&
            cache.jac_valid &&
            cache.jac_x == x
        if cached
            Jt = cache.Jtmat::SparseMatrixCSC{Float64,Int}
            row0 = jm.nineq
            @inbounds for i in 1:nje
                li = lamE[i]
                li == 0.0 && continue
                col = row0 + i
                for p in nzrange(Jt, col)
                    r[Jt.rowval[p]] += Jt.nzval[p] * li
                end
            end
        else
            J = NonconvexCore.jump_jacobian(jm, x)
            row0 = jm.nineq
            if J isa SparseMatrixCSC
                @inbounds for col in 1:size(J, 2)
                    s = 0.0
                    for p in nzrange(J, col)
                        row = J.rowval[p]
                        if row > row0 && row <= row0 + nje
                            s += J.nzval[p] * lamE[row - row0]
                        end
                    end
                    r[col] += s
                end
            else
                Jeq = view(J, (row0 + 1):(row0 + nje), :)
                mul!(r, transpose(Jeq), view(lamE, 1:nje), 1.0, 1.0)
            end
        end
    end
    offset = nje + 1
    for c in m.nleqs[(nje > 0 ? 2 : 1):end]
        d = getdim(c)
        jtprod!(r, c, x, view(lamE, offset:(offset + d - 1)))
        offset += d
    end
    if m.linAeq !== nothing
        mul!(r, m.linAeq', view(lamE, offset:length(lamE)), 1.0, 1.0)
    end
    return r
end

# The equality rows of the shared evaluator's Jacobian (JuMP-converted
# models): for the KKT operators' J_E blocks.
function _jump_eq_jacobian(m::IPMModel, x::AbstractVector)
    jm = m.jump
    nje = m.n_jump_eq
    parts = Matrix{Float64}[]
    if nje > 0
        push!(
            parts,
            Matrix(
                NonconvexCore.jump_jacobian(jm, x)[(jm.nineq + 1):(jm.nineq + jm.neq), :]
            ),
        )
    end
    for c in m.nleqs[(nje > 0 ? 2 : 1):end]
        _, J = value_jacobian(c, x)
        push!(parts, Matrix(J))
    end
    if m.linAeq !== nothing # fixed-variable pins live in the linear block
        push!(parts, Matrix(m.linAeq))
    end
    isempty(parts) && return zeros(0, m.n)
    return reduce(vcat, parts)
end

# Equality-multiplier term g += J_E' λE for a JuMP-converted model (the
# equality rows of the shared evaluator's Jacobian).
function _jump_jteq_λ!(
    r::AbstractVector, m::IPMModel, x::AbstractVector, lamE::AbstractVector
)
    return _jump_eq_jac_tmul!(r, m, x, lamE)
end

# The stage's objective-weighted violation: a weak pull toward the lower
# objectives biases the restoration into the better feasible basin (the
# pure violation minimization can land in a poor local optimum's basin,
# e.g. the 117k case118 point where Ipopt's interleaved restoration finds
# the 97k basin).
function _jump_stage_gradient!(
    g::AbstractVector,
    m::IPMModel,
    x::AbstractVector,
    w::Float64;
    ε::Float64=1e-2,
    x_ref::Union{Nothing,AbstractVector}=nothing,
    prox::Float64=0.0,
    slacked::Bool=false,
)
    _jump_violation_gradient!(g, m, x; ε=ε, slacked=slacked)
    if w != 0.0 && m.obj !== nothing
        gobj = zeros(length(g))
        _objective_gradient(m, x, gobj)
        g .+= w .* gobj
    end
    if x_ref !== nothing && prox != 0.0
        g .+= prox .* (x .- x_ref)
    end
    return g
end

# Gradient of the feasibility-stage violation objective for a
# JuMP-converted model: J'·a with a = max(cᵢ + ε, 0) on the inequality rows
# and cᵢ on the equality rows, plus the bound-violation terms.
function _jump_violation_gradient!(
    g::AbstractVector, m::IPMModel, x::AbstractVector; ε::Float64=1e-2, slacked::Bool=false
)
    jm = m.jump
    nineq, neq = jm.nineq, jm.neq
    gvals = zeros(nineq + neq)
    NonconvexCore.jump_constraint_values!(jm, gvals, x)
    rowsbar = slacked ? ineq_barrier_rows(m) : nothing
    a = zeros(nineq + neq)
    @inbounds for i in 1:nineq
        slacked && !rowsbar[i] && continue
        gvals[i] + ε > 0 && (a[i] = gvals[i] + ε)
    end
    @inbounds for i in (nineq + 1):(nineq + neq)
        a[i] = gvals[i]
    end
    J = NonconvexCore.jump_jacobian(jm, x)
    mul!(g, J', a)
    if m.linAeq !== nothing # fixed-variable pins
        mul!(g, m.linAeq', m.linAeq * x .- m.linbeq, 1.0, 1.0)
    end
    if m.linAineq !== nothing
        v = m.linAineq * x .- m.linbineq
        if slacked
            mask = m.lin_ineq_barrier
            wlin = zeros(length(v))
            @inbounds for i in eachindex(v)
                mask[i] && v[i] + ε > 0 && (wlin[i] = v[i] + ε)
            end
        else
            wlin = max.(v .+ ε, 0.0)
        end
        mul!(g, m.linAineq', wlin, 1.0, 1.0)
    end
    # native constraint rows (mixed models)
    nji, nje = m.n_jump_ineq, m.n_jump_eq
    for (k, c) in enumerate(m.nlineqs)
        (nji > 0 ? k > 1 : true) || continue
        slacked && !m.nlineq_barrier[k] && continue
        v = _vec(c(x))
        w = max.(v .+ ε, 0.0)
        jtprod!(g, c, x, w)
    end
    for c in m.nleqs[(nje > 0 ? 2 : 1):end]
        jtprod!(g, c, x, _vec(c(x)))
    end
    @inbounds for i in 1:m.n
        m.fixed_bounds[i] && continue
        if isfinite(m.xl[i]) && x[i] < m.xl[i] + ε
            g[i] -= m.xl[i] + ε - x[i]
        end
        if isfinite(m.xu[i]) && x[i] > m.xu[i] - ε
            g[i] += x[i] - (m.xu[i] - ε)
        end
    end
    return g
end

# Reusable buffers for the large-model feasibility-stage Newton step.
mutable struct _StageSparseWorkspace
    n::Int
    gvals::Vector{Float64}
    a::Vector{Float64}
    mu_w::Vector{Float64}
    active::Vector{Bool}
    hvals::Vector{Float64}
    gobj::Vector{Float64}
    diagadd::Vector{Float64}
    J::SparseMatrixCSC{Float64,Int}
    jac_vals::Vector{Float64}
    jac_pos::Vector{Int}
    # Fixed-pattern sparse violation Hessian and positional maps for the
    # base terms (evaluator Hessian + J' diag(active) J + linear blocks);
    # rebuilt lazily, filled positionally on every stage iteration.
    H::Any
    h_pos1::Vector{Int}
    h_pos2::Vector{Int}
    row_off::Vector{Int}
    row_jidx::Vector{Int}
    rank_off::Vector{Int}
    rank_pos::Vector{Int}
    diag_pos::Vector{Int}
    linAeq_Ct::Any
    linAeq_rank_pos::Vector{Int}
    linAineq_Ct::Any
    linAineq_rank_off::Vector{Int}
    linAineq_rank_pos::Vector{Int}
end

function _StageSparseWorkspace(m::IPMModel)
    jm = m.jump
    n = m.n
    nr = jm.nineq + jm.neq
    jr, jc = NonconvexCore.jump_jacobian_structure(jm)
    Jpat = _sparse_pattern_from_coords(jr, jc, nr, n)
    jac_pos = zeros(Int, length(jr))
    @inbounds for k in eachindex(jr)
        jac_pos[k] = _csc_lookup(Jpat.colptr, Jpat.rowval, jr[k], jc[k])
    end
    base = (
        n,
        zeros(nr),
        zeros(nr),
        zeros(nr),
        falses(nr),
        zeros(length(jm.hess_rows)),
        zeros(n),
        zeros(n),
        Jpat,
        zeros(length(jr)),
        jac_pos,
    )
    # Fast fixed-pattern Hessian for the common evaluator-backed model.
    # The outer-product patterns (jump rows + linear blocks) are static; if
    # the pair count is huge, leave the cache disabled and let the caller
    # use the allocating sparse-assembly path.
    Jtpat = SparseMatrixCSC(Jpat')
    AtA = m.linAeq === nothing ? nothing : SparseMatrixCSC(m.linAeq')
    AtI = m.linAineq === nothing ? nothing : SparseMatrixCSC(m.linAineq')
    total_pairs = 0
    @inbounds for r in 1:nr
        d = length(nzrange(Jtpat, r))
        total_pairs += d * d
    end
    if AtA !== nothing
        @inbounds for r in 1:size(AtA, 2)
            d = length(nzrange(AtA, r))
            total_pairs += d * d
        end
    end
    if AtI !== nothing
        @inbounds for r in 1:size(AtI, 2)
            d = length(nzrange(AtI, r))
            total_pairs += d * d
        end
    end
    if total_pairs > 2_000_000
        return _StageSparseWorkspace(
            base...,
            nothing,
            Int[],
            Int[],
            Int[],
            Int[],
            Int[],
            Int[],
            Int[],
            nothing,
            Int[],
            nothing,
            Int[],
            Int[],
        )
    end
    HI = Int[]
    HJ = Int[]
    sizehint!(HI, total_pairs + length(jm.hess_rows) * 2 + n)
    sizehint!(HJ, total_pairs + length(jm.hess_rows) * 2 + n)
    @inbounds for k in eachindex(jm.hess_rows)
        a, b = jm.hess_rows[k], jm.hess_cols[k]
        push!(HI, a)
        push!(HJ, b)
        a == b || (push!(HI, b); push!(HJ, a))
    end
    @inbounds for r in 1:nr
        rng = nzrange(Jtpat, r)
        for ia in rng
            a = Jtpat.rowval[ia]
            for ib in rng
                push!(HI, a)
                push!(HJ, Jtpat.rowval[ib])
            end
        end
    end
    if AtA !== nothing
        @inbounds for r in 1:size(AtA, 2)
            rng = nzrange(AtA, r)
            for ia in rng
                a = AtA.rowval[ia]
                for ib in rng
                    push!(HI, a)
                    push!(HJ, AtA.rowval[ib])
                end
            end
        end
    end
    if AtI !== nothing
        @inbounds for r in 1:size(AtI, 2)
            rng = nzrange(AtI, r)
            for ia in rng
                a = AtI.rowval[ia]
                for ib in rng
                    push!(HI, a)
                    push!(HJ, AtI.rowval[ib])
                end
            end
        end
    end
    @inbounds for i in 1:n
        push!(HI, i)
        push!(HJ, i)
    end
    H = _sparse_pattern_from_coords(HI, HJ, n, n)
    cp, rv = H.colptr, H.rowval
    h_pos1 = zeros(Int, length(jm.hess_rows))
    h_pos2 = zeros(Int, length(jm.hess_rows))
    @inbounds for k in eachindex(jm.hess_rows)
        a, b = jm.hess_rows[k], jm.hess_cols[k]
        h_pos1[k] = _csc_lookup(cp, rv, a, b)
        h_pos2[k] = a == b ? 0 : _csc_lookup(cp, rv, b, a)
    end
    # Row support of the jump Jacobian: positions into J.nzval and the
    # ordered-pair positions in the cached Hessian pattern.
    counts = zeros(Int, nr)
    @inbounds for r in 1:nr
        counts[r] = length(nzrange(Jtpat, r))
    end
    row_off = zeros(Int, nr + 1)
    @inbounds for r in 1:nr
        row_off[r + 1] = row_off[r] + counts[r]
    end
    row_jidx = zeros(Int, row_off[end])
    fillpos = copy(view(row_off, 1:nr))
    @inbounds for col in 1:n
        for p in nzrange(Jpat, col)
            r = Jpat.rowval[p]
            fillpos[r] += 1
            row_jidx[fillpos[r]] = p
        end
    end
    rank_off = zeros(Int, nr + 1)
    @inbounds for r in 1:nr
        rank_off[r + 1] = rank_off[r] + counts[r] * counts[r]
    end
    rank_pos = zeros(Int, rank_off[end])
    idx = 0
    @inbounds for r in 1:nr
        rng = nzrange(Jtpat, r)
        for ia in rng
            a = Jtpat.rowval[ia]
            for ib in rng
                b = Jtpat.rowval[ib]
                idx += 1
                rank_pos[idx] = _csc_lookup(cp, rv, a, b)
            end
        end
    end
    diag_pos = zeros(Int, n)
    @inbounds for i in 1:n
        diag_pos[i] = _csc_lookup(cp, rv, i, i)
    end
    linAeq_rank_pos = Int[]
    if AtA !== nothing
        linAeq_rank_pos = Int[]
        sizehint!(linAeq_rank_pos, total_pairs)
        @inbounds for r in 1:size(AtA, 2)
            rng = nzrange(AtA, r)
            for ia in rng
                a = AtA.rowval[ia]
                for ib in rng
                    b = AtA.rowval[ib]
                    push!(linAeq_rank_pos, _csc_lookup(cp, rv, a, b))
                end
            end
        end
    end
    linAineq_rank_off = zeros(Int, AtI === nothing ? 1 : size(AtI, 2) + 1)
    linAineq_rank_pos = Int[]
    if AtI !== nothing
        @inbounds for r in 1:size(AtI, 2)
            d = length(nzrange(AtI, r))
            linAineq_rank_off[r + 1] = linAineq_rank_off[r] + d * d
        end
        resize!(linAineq_rank_pos, linAineq_rank_off[end])
        idx = 0
        @inbounds for r in 1:size(AtI, 2)
            rng = nzrange(AtI, r)
            for ia in rng
                a = AtI.rowval[ia]
                for ib in rng
                    b = AtI.rowval[ib]
                    idx += 1
                    linAineq_rank_pos[idx] = _csc_lookup(cp, rv, a, b)
                end
            end
        end
    end
    return _StageSparseWorkspace(
        base...,
        H,
        h_pos1,
        h_pos2,
        row_off,
        row_jidx,
        rank_off,
        rank_pos,
        diag_pos,
        AtA,
        linAeq_rank_pos,
        AtI,
        linAineq_rank_off,
        linAineq_rank_pos,
    )
end

function _update_stage_workspace_jacobian!(ws::_StageSparseWorkspace, jm, x::AbstractVector)
    NonconvexCore.jump_jacobian!(jm, ws.jac_vals, x)
    fill!(ws.J.nzval, 0.0)
    @inbounds for k in eachindex(ws.jac_pos)
        ws.J.nzval[ws.jac_pos[k]] += ws.jac_vals[k]
    end
    return ws.J
end

# Combined feasibility-stage gradient and sparse Hessian: shares the single
# evaluator constraint-value pass and Jacobian evaluation between the
# gradient and the Gauss-Newton/violation Hessian.
function _jump_stage_gradient_hessian_sparse!(
    g::AbstractVector,
    m::IPMModel,
    x::AbstractVector,
    w::Float64;
    ε::Float64=1e-2,
    x_ref::Union{Nothing,AbstractVector}=nothing,
    prox::Float64=0.0,
    work=nothing,
)
    jm = m.jump
    n = m.n
    nineq, neq = jm.nineq, jm.neq
    ws = if work isa _StageSparseWorkspace && work.n == n
        work
    else
        _StageSparseWorkspace(m)
    end
    gvals = ws.gvals
    a = ws.a
    mu_w = ws.mu_w
    active = ws.active
    fill!(gvals, 0.0)
    NonconvexCore.jump_constraint_values!(jm, gvals, x)
    fill!(a, 0.0)
    fill!(mu_w, 0.0)
    fill!(active, false)
    @inbounds for i in 1:nineq
        if gvals[i] + ε > 0
            a[i] = gvals[i] + ε
            mu_w[i] = a[i]
            active[i] = true
        end
    end
    @inbounds for i in (nineq + 1):(nineq + neq)
        a[i] = gvals[i]
        mu_w[i] = gvals[i]
        active[i] = true
    end
    J = _update_stage_workspace_jacobian!(ws, jm, x)
    mul!(g, J', a)
    hvals = ws.hvals
    NonconvexCore.jump_hessian_lagrangian!(
        jm, hvals, x, m.jump_obj ? w * m.obj_scale : 0.0, mu_w
    )
    H = if ws.H === nothing
        H0 = if isempty(jm.hess_rows)
            spzeros(n, n)
        else
            Hraw = sparse(jm.hess_rows, jm.hess_cols, hvals, n, n)
            Hraw + sparse(transpose(Hraw)) - spdiagm(0 => diag(Hraw))
        end
        if any(active)
            rows_act = findall(active)
            Jact = J[rows_act, :]
            H0 = H0 + Jact' * Jact
        end
        if m.linAeq !== nothing
            r = m.linAeq * x .- m.linbeq
            mul!(g, m.linAeq', r, 1.0, 1.0)
            H0 = H0 + m.linAeq' * m.linAeq
        end
        if m.linAineq !== nothing
            v = m.linAineq * x .- m.linbineq
            wlin = max.(v .+ ε, 0.0)
            mul!(g, m.linAineq', wlin, 1.0, 1.0)
            rows_act = [i for i in eachindex(v) if v[i] + ε > 0]
            if !isempty(rows_act)
                Aact = m.linAineq[rows_act, :]
                H0 = H0 + Aact' * Aact
            end
        end
        H0
    else
        Hbuf = ws.H::SparseMatrixCSC{Float64,Int}
        Hnz = Hbuf.nzval
        fill!(Hnz, 0.0)
        hp1 = ws.h_pos1
        hp2 = ws.h_pos2
        @inbounds for k in eachindex(hvals)
            p1 = hp1[k]
            p1 == 0 || (Hnz[p1] += hvals[k])
            p2 = hp2[k]
            p2 == 0 || (Hnz[p2] += hvals[k])
        end
        rpos = ws.rank_pos
        roff = ws.rank_off
        roffj = ws.row_off
        rjidx = ws.row_jidx
        Jnz = J.nzval
        @inbounds for r in 1:length(active)
            active[r] || continue
            a0 = roffj[r] + 1
            a1 = roffj[r + 1]
            p = roff[r]
            for ia in a0:a1
                va = Jnz[rjidx[ia]]
                for ib in a0:a1
                    p += 1
                    Hnz[rpos[p]] += va * Jnz[rjidx[ib]]
                end
            end
        end
        if m.linAeq !== nothing
            r = m.linAeq * x .- m.linbeq
            mul!(g, m.linAeq', r, 1.0, 1.0)
            AtA = ws.linAeq_Ct::SparseMatrixCSC{Float64,Int}
            p = 0
            @inbounds for rr in 1:size(AtA, 2)
                rng = nzrange(AtA, rr)
                for ia in rng
                    va = AtA.nzval[ia]
                    for ib in rng
                        p += 1
                        Hnz[ws.linAeq_rank_pos[p]] += va * AtA.nzval[ib]
                    end
                end
            end
        end
        if m.linAineq !== nothing
            v = m.linAineq * x .- m.linbineq
            wlin = max.(v .+ ε, 0.0)
            mul!(g, m.linAineq', wlin, 1.0, 1.0)
            AtI = ws.linAineq_Ct::SparseMatrixCSC{Float64,Int}
            roff_i = ws.linAineq_rank_off
            rpos_i = ws.linAineq_rank_pos
            @inbounds for rr in 1:size(AtI, 2)
                v[rr] + ε > 0 || continue
                rng = nzrange(AtI, rr)
                p = roff_i[rr]
                for ia in rng
                    va = AtI.nzval[ia]
                    for ib in rng
                        p += 1
                        Hnz[rpos_i[p]] += va * AtI.nzval[ib]
                    end
                end
            end
        end
        Hbuf
    end
    nji, nje = m.n_jump_ineq, m.n_jump_eq
    for (k, c) in enumerate(m.nlineqs)
        (nji > 0 ? k > 1 : true) || continue
        v = _vec(c(x))
        jtprod!(g, c, x, max.(v .+ ε, 0.0))
    end
    for c in m.nleqs[(nje > 0 ? 2 : 1):end]
        jtprod!(g, c, x, _vec(c(x)))
    end
    if w != 0.0 && m.obj !== nothing
        gobj = ws.gobj
        _objective_gradient(m, x, gobj)
        g .+= w .* gobj
    end
    if _has_native_violation_part(m)
        ncl = z -> _native_violation_part(m, z; ε=ε)
        try
            H = H + sparse(value_hessian(ncl, x))
        catch
        end
    end
    if m.obj !== nothing &&
        !(m.jump_obj && isempty(m.relaxed_eqs) && isempty(m.relaxed_ineqs))
        H = H + _stage_objective_extra_hessian_sparse(m, x, w)
    end
    diagadd = ws.diagadd
    fill!(diagadd, 0.0)
    @inbounds for i in 1:n
        m.fixed_bounds[i] && continue
        if isfinite(m.xl[i]) && x[i] < m.xl[i] + ε
            g[i] -= m.xl[i] + ε - x[i]
            diagadd[i] += 1.0
        end
        if isfinite(m.xu[i]) && x[i] > m.xu[i] - ε
            g[i] += x[i] - (m.xu[i] - ε)
            diagadd[i] += 1.0
        end
        if x_ref !== nothing && prox != 0.0
            g[i] += prox * (x[i] - x_ref[i])
            diagadd[i] += prox
        end
    end
    if any(!iszero, diagadd)
        if ws.H !== nothing &&
            !_has_native_violation_part(m) &&
            !(
                m.obj !== nothing &&
                !(m.jump_obj && isempty(m.relaxed_eqs) && isempty(m.relaxed_ineqs))
            )
            Hnz = H.nzval
            dpos = ws.diag_pos
            @inbounds for i in 1:n
                di = diagadd[i]
                di == 0.0 || (Hnz[dpos[i]] += di)
            end
            return H
        end
        H = H + spdiagm(0 => diagadd)
    end
    return H
end

# Hessian contribution of the objective part not represented by the JuMP
# evaluator: the native objective (when the objective is not JuMP-backed) or
# the relaxed-constraint penalties (when it is).
function _stage_objective_extra_hessian!(
    H::AbstractMatrix, m::IPMModel, x::AbstractVector, w::Float64
)
    w == 0.0 && return H
    if m.jump_obj
        (isempty(m.relaxed_eqs) && isempty(m.relaxed_ineqs)) && return H
        ncl = z -> begin
            φ = 0.0
            for c in m.relaxed_eqs
                v = c(z)
                φ += m.obj_scale * (m.rho / 2) * sum(abs2, v)
            end
            for c in m.relaxed_ineqs
                v = c(z)
                φ += m.obj_scale * (m.rho / 2) * sum(abs2, max.(v, 0.0))
            end
            φ
        end
    else
        m.obj === nothing && return H
        ncl = z -> _aug_objective(m, z)
    end
    try
        H .+= w .* value_hessian(ncl, x)
    catch
    end
    return H
end

function _stage_objective_extra_hessian_sparse(m::IPMModel, x::AbstractVector, w::Float64)
    n = m.n
    (w == 0.0 || m.obj === nothing) && return spzeros(n, n)
    if m.jump_obj
        (isempty(m.relaxed_eqs) && isempty(m.relaxed_ineqs)) && return spzeros(n, n)
        ncl = z -> begin
            φ = 0.0
            for c in m.relaxed_eqs
                v = c(z)
                φ += m.obj_scale * (m.rho / 2) * sum(abs2, v)
            end
            for c in m.relaxed_ineqs
                v = c(z)
                φ += m.obj_scale * (m.rho / 2) * sum(abs2, max.(v, 0.0))
            end
            φ
        end
    else
        ncl = z -> _aug_objective(m, z)
    end
    try
        return sparse(value_hessian(ncl, x))
    catch
        return spzeros(n, n)
    end
end

# Sparse Hessian of the feasibility-stage violation objective for a
# JuMP-converted model: the evaluator's sparse weighted Hessian plus the
# sparse rank-one terms of the active rows and the bound diagonals.
function _jump_violation_hessian_sparse!(
    m::IPMModel,
    x::AbstractVector,
    w::Float64=0.0;
    ε::Float64=1e-2,
    prox::Float64=0.0,
    slacked::Bool=false,
)
    jm = m.jump
    n = m.n
    nineq, neq = jm.nineq, jm.neq
    gvals = zeros(nineq + neq)
    NonconvexCore.jump_constraint_values!(jm, gvals, x)
    rowsbar = slacked ? ineq_barrier_rows(m) : nothing
    mu_w = zeros(nineq + neq)
    active = zeros(Bool, nineq + neq)
    @inbounds for i in 1:nineq
        slacked && !rowsbar[i] && continue
        if gvals[i] + ε > 0
            mu_w[i] = gvals[i] + ε
            active[i] = true
        end
    end
    @inbounds for i in (nineq + 1):(nineq + neq)
        mu_w[i] = gvals[i]
        active[i] = true
    end
    hvals = zeros(length(jm.hess_rows))
    NonconvexCore.jump_hessian_lagrangian!(
        jm, hvals, x, m.jump_obj ? w * m.obj_scale : 0.0, mu_w
    )
    H = sparse(jm.hess_rows, jm.hess_cols, hvals, n, n)
    if !isempty(jm.hess_rows)
        H = H + sparse(transpose(H)) - spdiagm(0 => diag(H))
    end
    J = NonconvexCore.jump_jacobian(jm, x)
    if any(active)
        rows_act = findall(active)
        Jact = J[rows_act, :]
        H = H + Jact' * Jact
    end
    if m.linAeq !== nothing
        A = m.linAeq
        H = H + A' * A
    end
    if m.linAineq !== nothing
        v = m.linAineq * x .- m.linbineq
        if slacked
            mask = m.lin_ineq_barrier
            rows_act = [i for i in eachindex(v) if mask[i] && v[i] + ε > 0]
        else
            rows_act = [i for i in eachindex(v) if v[i] + ε > 0]
        end
        if !isempty(rows_act)
            Aact = m.linAineq[rows_act, :]
            H = H + Aact' * Aact
        end
    end
    if _has_native_violation_part(m; slacked=slacked)
        ncl = z -> _native_violation_part(m, z; ε=ε, slacked=slacked)
        try
            H = H + sparse(value_hessian(ncl, x))
        catch
        end
    end
    if m.obj !== nothing &&
        !(m.jump_obj && isempty(m.relaxed_eqs) && isempty(m.relaxed_ineqs))
        H = H + _stage_objective_extra_hessian_sparse(m, x, w)
    end
    diagadd = zeros(n)
    @inbounds for i in 1:n
        bounds_active = false
        if !m.fixed_bounds[i]
            if (isfinite(m.xl[i]) && x[i] < m.xl[i] + ε) ||
                (isfinite(m.xu[i]) && x[i] > m.xu[i] - ε)
                bounds_active = true
            end
        end
        diagadd[i] = (bounds_active ? 1.0 : 0.0) + prox
    end
    if any(!iszero, diagadd)
        H = H + spdiagm(0 => diagadd)
    end
    return H
end

# Dense Hessian of the feasibility-stage violation objective for a
# JuMP-converted model: one evaluator Lagrangian-Hessian pass (the weighted
# constraint Hessians) plus the rank-one terms of the active rows and the
# bound-violation diagonals. Assembling it column-by-column through the
# Hessian product would cost one evaluator Hessian per column.
function _jump_violation_hessian!(
    H::AbstractMatrix,
    m::IPMModel,
    x::AbstractVector,
    w::Float64=0.0;
    ε::Float64=1e-2,
    prox::Float64=0.0,
    slacked::Bool=false,
)
    jm = m.jump
    n = m.n
    nineq, neq = jm.nineq, jm.neq
    gvals = zeros(nineq + neq)
    NonconvexCore.jump_constraint_values!(jm, gvals, x)
    rowsbar = slacked ? ineq_barrier_rows(m) : nothing
    mu_w = zeros(nineq + neq)
    active = zeros(Bool, nineq + neq)
    @inbounds for i in 1:nineq
        slacked && !rowsbar[i] && continue
        if gvals[i] + ε > 0
            mu_w[i] = gvals[i] + ε
            active[i] = true
        end
    end
    @inbounds for i in (nineq + 1):(nineq + neq)
        mu_w[i] = gvals[i]
        active[i] = true
    end
    hvals = zeros(length(jm.hess_rows))
    obj_factor = m.jump_obj ? w : 0.0
    NonconvexCore.jump_hessian_lagrangian!(jm, hvals, x, obj_factor, mu_w)
    fill!(H, 0.0)
    @inbounds for k in eachindex(jm.hess_rows)
        i, j = jm.hess_rows[k], jm.hess_cols[k]
        H[i, j] += hvals[k]
        i == j || (H[j, i] += hvals[k])
    end
    J = Matrix(NonconvexCore.jump_jacobian(jm, x))
    @inbounds for i in 1:(nineq + neq)
        active[i] || continue
        for a in 1:n, b in 1:n
            H[a, b] += J[i, a] * J[i, b]
        end
    end
    if m.linAeq !== nothing # fixed-variable pins
        A = Matrix(m.linAeq)
        mul!(H, A', A, 1.0, 1.0)
    end
    if m.linAineq !== nothing
        v = m.linAineq * x .- m.linbineq
        A = m.linAineq
        for i in eachindex(v)
            slacked && !m.lin_ineq_barrier[i] && continue
            v[i] + ε > 0 || continue
            row = A[i, :]
            H .+= row' * row
        end
    end
    if _has_native_violation_part(m; slacked=slacked)
        ncl = z -> _native_violation_part(m, z; ε=ε, slacked=slacked)
        try
            H .+= value_hessian(ncl, x)
        catch
        end
    end
    _stage_objective_extra_hessian!(H, m, x, w)
    @inbounds for i in 1:n
        if !m.fixed_bounds[i]
            isfinite(m.xl[i]) && x[i] < m.xl[i] + ε && (H[i, i] += 1.0)
            isfinite(m.xu[i]) && x[i] > m.xu[i] - ε && (H[i, i] += 1.0)
        end
        prox != 0.0 && (H[i, i] += prox)
    end
    return H
end

# Hessian-vector product of the feasibility-stage violation objective for a
# JuMP-converted model: the evaluator's weighted Hessian (obj_factor = 0,
# μᵢ = the active violation weights) plus the rank-one terms of the active
# rows and the bound-violation diagonals.
function _jump_violation_hessprod!(
    y::AbstractVector,
    m::IPMModel,
    x::AbstractVector,
    dx::AbstractVector;
    w::Float64=0.0,
    ε::Float64=1e-2,
    prox::Float64=0.0,
    slacked::Bool=false,
)
    jm = m.jump
    n = m.n
    nineq, neq = jm.nineq, jm.neq
    gvals = zeros(nineq + neq)
    NonconvexCore.jump_constraint_values!(jm, gvals, x)
    rowsbar = slacked ? ineq_barrier_rows(m) : nothing
    mu_w = zeros(nineq + neq)
    active = zeros(Bool, nineq + neq)
    @inbounds for i in 1:nineq
        slacked && !rowsbar[i] && continue
        if gvals[i] + ε > 0
            mu_w[i] = gvals[i] + ε
            active[i] = true
        end
    end
    @inbounds for i in (nineq + 1):(nineq + neq)
        mu_w[i] = gvals[i]
        active[i] = true
    end
    hvals = zeros(length(jm.hess_rows))
    NonconvexCore.jump_hessian_lagrangian!(
        jm, hvals, x, m.jump_obj ? w * m.obj_scale : 0.0, mu_w
    )
    fill!(y, 0.0)
    @inbounds for k in eachindex(jm.hess_rows)
        i, j = jm.hess_rows[k], jm.hess_cols[k]
        y[i] += hvals[k] * dx[j]
        i == j || (y[j] += hvals[k] * dx[i])
    end
    J = Matrix(NonconvexCore.jump_jacobian(jm, x))
    cdx = J * dx
    @inbounds for i in 1:(nineq + neq)
        active[i] || continue
        for a in 1:n
            y[a] += J[i, a] * cdx[i]
        end
    end
    if m.linAeq !== nothing # fixed-variable pins
        mul!(y, m.linAeq', m.linAeq * dx, 1.0, 1.0)
    end
    if m.linAineq !== nothing
        v = m.linAineq * x .- m.linbineq
        if slacked
            active_lin = Float64.((v .+ ε .> 0) .& m.lin_ineq_barrier)
        else
            active_lin = Float64.(v .+ ε .> 0)
        end
        y .+= m.linAineq' * (active_lin .* (m.linAineq * dx))
    end
    # native constraint rows (mixed models): AD through a closure covering
    # the native part of the violation objective
    nji, nje = m.n_jump_ineq, m.n_jump_eq
    if _has_native_violation_part(m; slacked=slacked)
        ncl = z -> _native_violation_part(m, z; ε=ε, slacked=slacked)
        try
            Hn = value_hessian(ncl, x)
            mul!(y, Hn, dx, 1.0, 1.0)
        catch
        end
    end
    if w != 0.0
        Hw = zeros(length(y), length(y))
        _stage_objective_extra_hessian!(Hw, m, x, w)
        y .+= Hw * dx
    end
    @inbounds for i in 1:n
        if !m.fixed_bounds[i]
            if isfinite(m.xl[i]) && x[i] < m.xl[i] + ε
                y[i] += dx[i]
            end
            if isfinite(m.xu[i]) && x[i] > m.xu[i] - ε
                y[i] += dx[i]
            end
        end
        prox != 0.0 && (y[i] += prox * dx[i])
    end
    return y
end

# Whether the native part of the violation objective carries anything.
function _has_native_violation_part(m::IPMModel; slacked::Bool=false)
    nji, nje = m.n_jump_ineq, m.n_jump_eq
    for c in m.nleqs[(nje > 0 ? 2 : 1):end]
        return true
    end
    for (k, c) in enumerate(m.nlineqs)
        (nji > 0 ? k > 1 : true) || continue
        slacked && !m.nlineq_barrier[k] && continue
        return true
    end
    return false
end

# The native part of the feasibility-stage violation objective (mixed
# models): the native inequality margin terms and the native equality
# squares (no bounds — those are handled directly).
function _native_violation_part(
    m::IPMModel, x::AbstractVector; ε::Float64=1e-2, slacked::Bool=false
)
    v = 0.0
    nji, nje = m.n_jump_ineq, m.n_jump_eq
    for (k, c) in enumerate(m.nlineqs)
        (nji > 0 ? k > 1 : true) || continue
        slacked && !m.nlineq_barrier[k] && continue
        for ci in _vec(c(x))
            ci + ε > 0 && (v += (ci + ε)^2 / 2)
        end
    end
    for c in m.nleqs[(nje > 0 ? 2 : 1):end]
        v += sum(abs2, _vec(c(x))) / 2
    end
    return v
end
