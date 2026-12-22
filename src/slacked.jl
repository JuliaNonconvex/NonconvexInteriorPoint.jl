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
    zL::Vector{Float64} # explicit lower-bound duals
    zU::Vector{Float64} # explicit upper-bound duals
    gf::Vector{Float64} # barrier gradient in x (bounds + sets + barriered ineqs)
    cE::Vector{Float64}
    cI::Vector{Float64} # slacked ineq rows only
    J::Matrix{Float64} # (mE + mI) × n
    f::Float64
    mu::Float64
    last_E::Float64 # previous barrier KKT error (stagnation detection)
    K::Matrix{Float64} # dense KKT buffer (allocated lazily in dense mode)
    rhs::Vector{Float64}
    sol::Vector{Float64}
    rstat::Vector{Float64}
    rexpl::Vector{Float64} # explicit-dual stationarity residual
    Jsl_cache::Any
    jac_x::Vector{Float64}
    jac_valid::Bool
    lu_cache::Any
    lu_pattern::Any
    lu_valid::Bool
    sparse_cache::Any
    dense_work::Any
    jump_g::Vector{Float64} # reusable evaluator constraint buffer
    cons_x::Vector{Float64} # x at which cE/cI were last evaluated
    cons_valid::Bool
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
        zeros(n),
        zeros(n),
        zeros(mE),
        zeros(mI),
        zeros(0, n),
        0.0,
        mu,
        Inf,
        zeros(0, 0),
        zeros(N),
        zeros(N),
        zeros(n),
        zeros(n),
        nothing,
        zeros(n),
        false,
        nothing,
        nothing,
        false,
        nothing,
        nothing,
        m.jump === nothing ? Float64[] : zeros(m.jump.nineq + m.jump.neq),
        zeros(n),
        false,
    )
    _init_slacked_box_duals!(st, m)
    return st
end

function _init_slacked_box_duals!(st::SlackedState, m::IPMModel)
    fill!(st.zL, 0.0)
    fill!(st.zU, 0.0)
    # IPOPT/Uno initialize bound multipliers with a default multiplier of 1
    # rather than mu/d. The initial Newton Hessian z/d is then O(1/d),
    # preventing enormous steps for linear-cost variables whose barrier
    # curvature mu/d^2 is tiny.
    @inbounds for i in 1:st.n
        m.fixed_bounds[i] && continue
        if isfinite(m.xl[i])
            d = st.x[i] - m.xl[i]
            d > 0.0 && (st.zL[i] = 1.0)
        end
        if isfinite(m.xu[i])
            d = m.xu[i] - st.x[i]
            d > 0.0 && (st.zU[i] = 1.0)
        end
    end
    return st
end

function _update_slacked_box_duals!(
    st::SlackedState, m::IPMModel, alpha::Float64, dx::AbstractVector
)
    @inbounds for i in 1:st.n
        m.fixed_bounds[i] && continue
        if isfinite(m.xl[i])
            d = st.x[i] - m.xl[i]
            dnew = d + alpha * dx[i]
            if d > 0.0 && st.zL[i] > 0.0
                dz = st.mu / d - st.zL[i] - (st.zL[i] / d) * dx[i]
                zn = st.zL[i] + alpha * dz
            else
                zn = 0.0
                dnew > 0.0 && (zn = st.mu / dnew)
            end
            if !(zn > 0.0)
                zn = dnew > 0.0 ? st.mu / dnew : 0.0
            end
            st.zL[i] = zn
        end
        if isfinite(m.xu[i])
            d = m.xu[i] - st.x[i]
            dnew = d - alpha * dx[i]
            if d > 0.0 && st.zU[i] > 0.0
                dz = st.mu / d - st.zU[i] + (st.zU[i] / d) * dx[i]
                zn = st.zU[i] + alpha * dz
            else
                zn = 0.0
                dnew > 0.0 && (zn = st.mu / dnew)
            end
            if !(zn > 0.0)
                zn = dnew > 0.0 ? st.mu / dnew : 0.0
            end
            st.zU[i] = zn
        end
    end
    return st
end

# Lazy dense buffers: the sparse/Krylov paths never need the dense N×N KKT
# or the dense (mE+mI)×n Jacobian (huge on the large OPF cases).
function _ensure_slacked_jacobian!(st::SlackedState)
    if size(st.J) != (st.mE + st.mI, st.n)
        st.J = zeros(st.mE + st.mI, st.n)
    end
    return st.J
end
function _ensure_slacked_kkt!(st::SlackedState)
    N = st.n + st.mE + st.mI
    if size(st.K) != (N, N)
        st.K = zeros(N, N)
    end
    return st.K
end

function _invalidate_slacked_jacobian!(st::SlackedState)
    st.jac_valid = false
    st.lu_valid = false
    if st.sparse_cache isa _SlackedJumpCache
        st.sparse_cache.mumps_valid = false
    end
    return st
end

# Static sparse-layout cache for the evaluator-only slacked path (pure JuMP
# models, all inequalities slacked). The Jacobian, symmetric Hessian and full
# KKT structures are built once; each iteration scatters fresh evaluator
# values into the existing CSC arrays without allocating or re-sorting.
mutable struct _SlackedJumpCache
    n::Int
    mE::Int
    mI::Int
    N::Int
    scale_snapshot::Vector{Float64}
    obj_scale_snapshot::Float64
    J::SparseMatrixCSC{Float64,Int}
    jac_vals::Vector{Float64}
    jac_pos::Vector{Int}
    jac_scale::Vector{Float64}
    j_const_pos::Vector{Int}
    j_const_val::Vector{Float64}
    H::SparseMatrixCSC{Float64,Int}
    hvals::Vector{Float64}
    w::Vector{Float64}
    sigma::Vector{Float64}
    h_pos1::Vector{Int}
    h_pos2::Vector{Int}
    sigma_h_pos::Vector{Int}
    K::SparseMatrixCSC{Float64,Int}
    H_to_K::Vector{Int}
    j_to_K1::Vector{Int}
    j_to_K2::Vector{Int}
    sigma_K_pos::Vector{Int}
    eq_K_pos::Vector{Int}
    sl_K_pos::Vector{Int}
    sol_buf::Vector{Float64}
    res_buf::Vector{Float64}
    corr_buf::Vector{Float64}
    mumps_irn::Vector{Int32}
    mumps_jcn::Vector{Int32}
    mumps_K_pos::Vector{Int}
    mumps_ws::Any
    mumps_valid::Bool
end

function _slacked_fast_cache_supported(m::IPMModel)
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
    any(m.nlineq_barrier) && return false
    return true
end

function _sparse_pattern_from_coords(I::Vector{Int}, J::Vector{Int}, m::Int, n::Int)
    if isempty(I)
        return SparseMatrixCSC(m, n, ones(Int, n + 1), Int[], Float64[])
    end
    sp = sparse(I, J, ones(Float64, length(I)), m, n)
    return SparseMatrixCSC(
        m, n, copy(sp.colptr), copy(sp.rowval), zeros(Float64, length(sp.nzval))
    )
end

function _csc_lookup(colptr::Vector{Int}, rowval::Vector{Int}, r::Int, c::Int)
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

function _build_slacked_jump_cache(m::IPMModel, st::SlackedState)
    _slacked_fast_cache_supported(m) || return nothing
    jm = m.jump
    n, mE, mI = st.n, st.mE, st.mI
    N = n + mE + mI
    nlin = m.linAeq === nothing ? 0 : size(m.linAeq, 1)
    eq_count = jm.neq + nlin
    eq_count == mE || return nothing
    jm.nineq == mI || return nothing
    rowsbar = ineq_barrier_rows(m)
    row_map = zeros(Int, jm.nineq + jm.neq)
    @inbounds for i in 1:jm.neq
        row_map[jm.nineq + i] = i
    end
    k = 0
    @inbounds for i in 1:jm.nineq
        rowsbar[i] && continue
        k += 1
        row_map[i] = eq_count + k
    end
    jr_jac, jc_jac = NonconvexCore.jump_jacobian_structure(jm)
    JI = Int[]
    JJ = Int[]
    eval_jac_row = Vector{Int}(undef, length(jr_jac))
    @inbounds for k in eachindex(jr_jac)
        r_sl = row_map[jr_jac[k]]
        eval_jac_row[k] = r_sl
        r_sl == 0 && continue
        push!(JI, r_sl)
        push!(JJ, jc_jac[k])
    end
    if m.linAeq !== nothing
        Ar = rowvals(m.linAeq)
        @inbounds for col in 1:size(m.linAeq, 2)
            for p in nzrange(m.linAeq, col)
                push!(JI, jm.neq + Ar[p])
                push!(JJ, col)
            end
        end
    end
    Jmat = _sparse_pattern_from_coords(JI, JJ, mE + mI, n)
    sc = m.con_scale
    scale_at = r -> (isempty(sc) ? 1.0 : sc[r])
    jac_pos = zeros(Int, length(jr_jac))
    jac_scale = ones(Float64, length(jr_jac))
    @inbounds for k in eachindex(jr_jac)
        r_sl = eval_jac_row[k]
        r_sl == 0 && continue
        jac_pos[k] = _csc_lookup(Jmat.colptr, Jmat.rowval, r_sl, jc_jac[k])
        jac_scale[k] = scale_at(r_sl)
    end
    j_const_pos = Int[]
    j_const_val = Float64[]
    if m.linAeq !== nothing
        Ar = rowvals(m.linAeq)
        Av = nonzeros(m.linAeq)
        @inbounds for col in 1:size(m.linAeq, 2)
            for p in nzrange(m.linAeq, col)
                r_sl = jm.neq + Ar[p]
                pos = _csc_lookup(Jmat.colptr, Jmat.rowval, r_sl, col)
                push!(j_const_pos, pos)
                push!(j_const_val, scale_at(r_sl) * Av[p])
            end
        end
    end

    HI = Int[]
    HJ = Int[]
    @inbounds for k in eachindex(jm.hess_rows)
        a, b = jm.hess_rows[k], jm.hess_cols[k]
        push!(HI, a)
        push!(HJ, b)
        if a != b
            push!(HI, b)
            push!(HJ, a)
        end
    end
    @inbounds for i in 1:n
        push!(HI, i)
        push!(HJ, i)
    end
    Hmat = _sparse_pattern_from_coords(HI, HJ, n, n)
    h_pos1 = zeros(Int, length(jm.hess_rows))
    h_pos2 = zeros(Int, length(jm.hess_rows))
    @inbounds for k in eachindex(jm.hess_rows)
        a, b = jm.hess_rows[k], jm.hess_cols[k]
        h_pos1[k] = _csc_lookup(Hmat.colptr, Hmat.rowval, a, b)
        h_pos2[k] = a == b ? 0 : _csc_lookup(Hmat.colptr, Hmat.rowval, b, a)
    end
    sigma_h_pos = Int[]
    @inbounds for i in 1:n
        push!(sigma_h_pos, _csc_lookup(Hmat.colptr, Hmat.rowval, i, i))
    end

    KI = Int[]
    KJ = Int[]
    @inbounds for col in 1:n
        for p in nzrange(Hmat, col)
            push!(KI, Hmat.rowval[p])
            push!(KJ, col)
        end
    end
    @inbounds for col in 1:n
        for p in nzrange(Jmat, col)
            r = Jmat.rowval[p]
            push!(KI, n + r)
            push!(KJ, col)
            push!(KI, col)
            push!(KJ, n + r)
        end
    end
    @inbounds for i in 1:(mE + mI)
        push!(KI, n + i)
        push!(KJ, n + i)
    end
    Kmat = _sparse_pattern_from_coords(KI, KJ, N, N)
    H_to_K = zeros(Int, length(Hmat.nzval))
    @inbounds for col in 1:n
        for p in nzrange(Hmat, col)
            H_to_K[p] = _csc_lookup(Kmat.colptr, Kmat.rowval, Hmat.rowval[p], col)
        end
    end
    j_to_K1 = zeros(Int, length(Jmat.nzval))
    j_to_K2 = zeros(Int, length(Jmat.nzval))
    @inbounds for col in 1:n
        for p in nzrange(Jmat, col)
            r = Jmat.rowval[p]
            j_to_K1[p] = _csc_lookup(Kmat.colptr, Kmat.rowval, n + r, col)
            j_to_K2[p] = _csc_lookup(Kmat.colptr, Kmat.rowval, col, n + r)
        end
    end
    sigma_K_pos = Int[]
    @inbounds for i in 1:n
        push!(sigma_K_pos, _csc_lookup(Kmat.colptr, Kmat.rowval, i, i))
    end
    eq_K_pos = Int[]
    @inbounds for r in 1:mE
        push!(eq_K_pos, _csc_lookup(Kmat.colptr, Kmat.rowval, n + r, n + r))
    end
    sl_K_pos = Int[]
    @inbounds for i in 1:mI
        push!(sl_K_pos, _csc_lookup(Kmat.colptr, Kmat.rowval, n + mE + i, n + mE + i))
    end
    mumps_irn = Int32[]
    mumps_jcn = Int32[]
    mumps_K_pos = Int[]
    @inbounds for col in 1:N
        for p in nzrange(Kmat, col)
            row = Kmat.rowval[p]
            row >= col || continue
            push!(mumps_irn, Int32(row))
            push!(mumps_jcn, Int32(col))
            push!(mumps_K_pos, p)
        end
    end
    return _SlackedJumpCache(
        n,
        mE,
        mI,
        N,
        copy(m.con_scale),
        m.obj_scale,
        Jmat,
        zeros(Float64, length(jr_jac)),
        jac_pos,
        jac_scale,
        j_const_pos,
        j_const_val,
        Hmat,
        zeros(Float64, length(jm.hess_rows)),
        zeros(Float64, jm.nineq + jm.neq),
        zeros(Float64, n),
        h_pos1,
        h_pos2,
        sigma_h_pos,
        Kmat,
        H_to_K,
        j_to_K1,
        j_to_K2,
        sigma_K_pos,
        eq_K_pos,
        sl_K_pos,
        zeros(Float64, N),
        zeros(Float64, N),
        zeros(Float64, N),
        mumps_irn,
        mumps_jcn,
        mumps_K_pos,
        nothing,
        false,
    )
end

function _get_slacked_jump_cache!(st::SlackedState, m::IPMModel)
    cache = st.sparse_cache
    if cache isa _SlackedJumpCache
        if cache.scale_snapshot == m.con_scale &&
            cache.obj_scale_snapshot == m.obj_scale &&
            cache.n == st.n &&
            cache.mE == st.mE &&
            cache.mI == st.mI
            return cache
        end
    end
    old = st.sparse_cache
    if old isa _SlackedJumpCache && old.mumps_ws !== nothing
        try
            _mumps_finalize!(old.mumps_ws)
        catch
        end
    end
    cache = _build_slacked_jump_cache(m, st)
    if cache === nothing
        st.sparse_cache = nothing
        return nothing
    end
    st.sparse_cache = cache
    st.lu_cache = nothing
    st.lu_pattern = nothing
    st.lu_valid = false
    st.jac_valid = false
    return cache
end

function _update_slacked_jump_jacobian!(
    cache::_SlackedJumpCache, m::IPMModel, st::SlackedState
)
    jm = m.jump
    NonconvexCore.jump_jacobian!(jm, cache.jac_vals, st.x)
    fill!(cache.J.nzval, 0.0)
    @inbounds for k in eachindex(cache.jac_pos)
        p = cache.jac_pos[k]
        p == 0 && continue
        cache.J.nzval[p] += cache.jac_scale[k] * cache.jac_vals[k]
    end
    @inbounds for k in eachindex(cache.j_const_pos)
        cache.J.nzval[cache.j_const_pos[k]] += cache.j_const_val[k]
    end
    return cache.J
end

function _fill_slacked_jump_weights!(
    cache::_SlackedJumpCache, m::IPMModel, st::SlackedState
)
    fill!(cache.w, 0.0)
    jm = m.jump
    sc = m.con_scale
    @inbounds for i in 1:jm.nineq
        sI = isempty(sc) ? 1.0 : sc[cache.mE + i]
        cache.w[i] = st.lamI[i] * sI
    end
    @inbounds for i in 1:jm.neq
        sE = isempty(sc) ? 1.0 : sc[i]
        cache.w[jm.nineq + i] = st.lamE[i] * sE
    end
    return cache.w
end

function _update_slacked_jump_hessian!(
    cache::_SlackedJumpCache, m::IPMModel, st::SlackedState, opts::IPMOptions
)
    jm = m.jump
    _fill_slacked_jump_weights!(cache, m, st)
    NonconvexCore.jump_hessian_lagrangian!(
        jm, cache.hvals, st.x, m.jump_obj ? m.obj_scale : 0.0, cache.w
    )
    fill!(cache.H.nzval, 0.0)
    @inbounds for k in eachindex(cache.h_pos1)
        val = cache.hvals[k]
        val == 0.0 && continue
        cache.H.nzval[cache.h_pos1[k]] += val
        p2 = cache.h_pos2[k]
        p2 != 0 && (cache.H.nzval[p2] += val)
    end
    _slacked_sigma_x!(cache.sigma, st, m, opts)
    @inbounds for i in 1:cache.n
        cache.H.nzval[cache.sigma_h_pos[i]] += cache.sigma[i]
    end
    return cache.H
end

function _update_slacked_jump_kkt!(
    cache::_SlackedJumpCache,
    m::IPMModel,
    st::SlackedState,
    opts::IPMOptions,
    δw::Float64,
    δc_eq::Float64,
    δc_sl::Float64,
)
    H = _update_slacked_jump_hessian!(cache, m, st, opts)
    if !st.jac_valid || st.jac_x != st.x || st.Jsl_cache !== cache.J
        _update_slacked_jump_jacobian!(cache, m, st)
        st.Jsl_cache = cache.J
        copyto!(st.jac_x, st.x)
        st.jac_valid = true
    end
    J = cache.J
    K = cache.K
    fill!(K.nzval, 0.0)
    @inbounds for k in eachindex(H.nzval)
        K.nzval[cache.H_to_K[k]] = H.nzval[k]
    end
    @inbounds for k in eachindex(J.nzval)
        val = J.nzval[k]
        K.nzval[cache.j_to_K1[k]] = val
        K.nzval[cache.j_to_K2[k]] = val
    end
    @inbounds for i in 1:cache.n
        K.nzval[cache.sigma_K_pos[i]] += δw
    end
    @inbounds for r in 1:cache.mE
        K.nzval[cache.eq_K_pos[r]] -= δc_eq
    end
    @inbounds for i in 1:cache.mI
        K.nzval[cache.sl_K_pos[i]] -= δc_sl + st.s[i]^2 / st.mu
    end
    return K
end

# Cached sparse extended Jacobian for the current primal iterate: the
# residual/stationarity evaluation, the KKT right-hand side and the sparse
# Newton solve all use the same Jacobian at a given x.
function _slacked_jacobian_cached!(st::SlackedState, m::IPMModel)
    if !st.jac_valid || st.jac_x != st.x
        cache = _get_slacked_jump_cache!(st, m)
        if cache !== nothing
            _update_slacked_jump_jacobian!(cache, m, st)
            st.Jsl_cache = cache.J
        else
            st.Jsl_cache = _slacked_jacobian_sparse_any(m, st.x)
        end
        copyto!(st.jac_x, st.x)
        st.jac_valid = true
    end
    return st.Jsl_cache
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
    # barriered inequality values (skipped entirely when all inequalities
    # are slacked — the common OPF case)
    has_barrier_ineq =
        any(m.nlineq_barrier) || (m.linAineq !== nothing && any(m.lin_ineq_barrier))
    ineq_vals = if !has_barrier_ineq
        Float64[]
    elseif m.jump !== nothing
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
                floor = eps() * max(1.0, abs(x[i]))
                if isfinite(m.xl[i])
                    d = x[i] - m.xl[i]
                    d <= 0 && return Inf
                    d = max(d, floor)
                    φ += _scalar_barrier(d, mu, sel.box_type)
                end
                if isfinite(m.xu[i])
                    d = m.xu[i] - x[i]
                    d <= 0 && return Inf
                    d = max(d, floor)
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

function _slacked_lagrangian(
    m::IPMModel,
    lamE::AbstractVector,
    lamI::AbstractVector;
    mu::Float64=0.0,
    opts::Union{Nothing,IPMOptions}=nothing,
    include_linear_barriers::Bool=true,
)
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
        # barrier terms of any inequalities that stay in the barrier
        if mu > 0.0 && opts !== nothing && m.strict[]
            sel = opts.barrier
            for (k, c) in enumerate(m.nlineqs)
                m.nlineq_barrier[k] || continue
                for v in _vec(c(x))
                    L += _scalar_barrier(-v, mu, sel.ineq_type)
                end
            end
            if include_linear_barriers && m.linAineq !== nothing && any(m.lin_ineq_barrier)
                for v in (m.linAineq * x .- m.linbineq)[m.lin_ineq_barrier]
                    L += _scalar_barrier(-v, mu, sel.ineq_type)
                end
            end
        end
        return L
    end
end

# Evaluate the equality constraints (all rows) and the slacked inequality
# rows into preallocated vectors.
function eval_slacked_cons!(
    cE::AbstractVector,
    cI::AbstractVector,
    m::IPMModel,
    x::AbstractVector;
    buf::Union{Nothing,AbstractVector}=nothing,
)
    if m.jump !== nothing
        # the evaluator computes the JuMP rows in one pass (they come first
        # in the layout); the native rows follow through their closures
        jm = m.jump
        nji, nje = m.n_jump_ineq, m.n_jump_eq
        nvals = jm.nineq + jm.neq
        g = (buf !== nothing && length(buf) >= nvals) ? buf : zeros(nvals)
        NonconvexCore.jump_constraint_values!(jm, g, x)
        nje > 0 && copyto!(view(cE, 1:jm.neq), view(g, (jm.nineq + 1):(jm.nineq + jm.neq)))
        pure_slacked_ineq = !any(m.nlineq_barrier) && length(m.nlineqs) == (nji > 0 ? 1 : 0)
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
        cI_count = if pure_slacked_ineq
            nji > 0 && copyto!(view(cI, 1:nji), view(g, 1:nji))
            nji
        else
            rowsbar = ineq_barrier_rows(m)
            rows = [i for i in 1:jm.nineq if !rowsbar[i]]
            nji > 0 && copyto!(view(cI, 1:length(rows)), view(g, rows))
            offset = length(rows) + 1
            for (k, c) in enumerate(m.nlineqs)
                (nji > 0 ? k > 1 : true) && !m.nlineq_barrier[k] || continue
                v = _vec(c(x))
                d = length(v)
                copyto!(view(cI, offset:(offset + d - 1)), v)
                offset += d
            end
            offset - 1
        end
        offset = cI_count + 1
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
    _ensure_slacked_jacobian!(st)
    if m.jump !== nothing
        # scatter the cached sparse extended Jacobian into the dense buffer:
        # avoids rebuilding/copying the evaluator's dense Jacobian and keeps
        # the row scaling in one place
        Jsl = _slacked_jacobian_cached!(st, m)
        fill!(st.J, 0.0)
        @inbounds for col in 1:size(Jsl, 2)
            for p in nzrange(Jsl, col)
                st.J[Jsl.rowval[p], col] = Jsl.nzval[p]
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

# Strict feasibility for the still-barriered constraints of the slacked
# path (bounds and any non-slacked inequalities). Once true, the strict log
# barrier is used for the rest of the solve (as in the primal-barrier path).
function _slacked_strict_feasible(m::IPMModel, x::AbstractVector, opts::IPMOptions)
    if opts.barrier.box
        @inbounds for i in 1:m.n
            m.fixed_bounds[i] && continue
            isfinite(m.xl[i]) && x[i] <= m.xl[i] && return false
            isfinite(m.xu[i]) && x[i] >= m.xu[i] && return false
        end
    end
    for (k, c) in enumerate(m.nlineqs)
        m.nlineq_barrier[k] || continue
        for v in _vec(c(x))
            v >= 0.0 && return false
        end
    end
    if m.linAineq !== nothing && any(m.lin_ineq_barrier)
        v = m.linAineq * x .- m.linbineq
        for (i, b) in enumerate(m.lin_ineq_barrier)
            b && v[i] >= 0.0 && return false
        end
    end
    return true
end

# Bound-barrier Hessian diagonal Σx (type-aware). The curvature matches
# the strict barrier in the strict regime and the bounded C¹ extension
# (quadratic curvature mu/eps²) in the infeasible/extension regime.
function _slacked_sigma_x!(
    σ::AbstractVector, st::SlackedState, m::IPMModel, opts::IPMOptions
)
    t = opts.barrier.box_type
    ε = 1e-6
    strict = m.strict[] || _slacked_strict_feasible(m, st.x, opts)
    @inbounds for i in 1:st.n
        m.fixed_bounds[i] && (σ[i]=0.0; continue) # pinned by an equality row
        σi = 0.0
        if opts.barrier.box && isfinite(m.xl[i])
            d = st.x[i] - m.xl[i]
            σi += if t === :log && d > 0.0 && st.zL[i] > 0.0
                st.zL[i] / d
            elseif strict && d > 0.0
                _scalar_barrier_second(x0=st.x[i], d=m.xl[i], mu=st.mu, type=t)
            else
                st.mu / ε^2
            end
        end
        if opts.barrier.box && isfinite(m.xu[i])
            d = m.xu[i] - st.x[i]
            σi += if t === :log && d > 0.0 && st.zU[i] > 0.0
                st.zU[i] / d
            elseif strict && d > 0.0
                _scalar_barrier_second(x0=st.x[i], d=m.xu[i], mu=st.mu, type=t)
            else
                st.mu / ε^2
            end
        end
        σ[i] = σi
    end
    return σ
end

function _slacked_sigma_x(st::SlackedState, m::IPMModel, opts::IPMOptions)
    return _slacked_sigma_x!(similar(st.x), st, m, opts)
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

# Dense slacked Hessian in x (Lagrangian + set barriers + bound diagonal,
# without the regularization δw).
function _assemble_slacked_hessian_dense!(
    H::AbstractMatrix, m::IPMModel, st::SlackedState, opts::IPMOptions
)
    n = st.n
    fill!(H, 0.0)
    if m.jump !== nothing
        cache = _get_slacked_jump_cache!(st, m)
        if cache !== nothing
            Hsp = _update_slacked_jump_hessian!(cache, m, st, opts)
            @inbounds for col in 1:size(Hsp, 2)
                for p in nzrange(Hsp, col)
                    H[Hsp.rowval[p], col] = Hsp.nzval[p]
                end
            end
            return H
        end
        _jump_slacked_lagrangian_hessian!(H, m, st.x, st.lamE, st.lamI; mu=st.mu, opts=opts)
    else
        copyto!(
            H,
            value_hessian(
                _slacked_lagrangian(
                    m, st.lamE, st.lamI; mu=st.mu, opts=opts, include_linear_barriers=false
                ),
                st.x,
            ),
        )
        _add_linear_ineq_barrier_hessian!(H, m, st.x, st.mu, opts)
    end
    for (k, (c, set, mode)) in enumerate(m.setcons)
        Hh = similar(H)
        sd_barrier_hess_x!(
            Hh, c, set, st.x, Val(_eff_mode(mode, st.mu, opts)), opts.barrier.sd_type, opts
        )
        H .+= st.mu .* Hh
    end
    σx = _slacked_sigma_x(st, m, opts)
    @inbounds for i in 1:n
        H[i, i] += σx[i]
    end
    return H
end

# Assemble the dense reduced KKT matrix and right-hand side.
function assemble_slacked_kkt!(
    st::SlackedState, m::IPMModel, opts::IPMOptions, δw::Float64, δc::Float64
)
    n, mE, mI = st.n, st.mE, st.mI
    N = n + mE + mI
    assemble_slacked_jacobian!(st, m)
    _ensure_slacked_kkt!(st)
    fill!(st.K, 0.0)
    K11 = view(st.K, 1:n, 1:n)
    _assemble_slacked_hessian_dense!(K11, m, st, opts)
    @inbounds for i in 1:n
        K11[i, i] += δw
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
            push!(seen, (n + r, col))
            push!(I, n + r)
            push!(J, col)
        end
        if !((col, n + r) in seen)
            push!(seen, (col, n + r))
            push!(I, col)
            push!(J, n + r)
        end
    end
    if m.linAeq !== nothing
        Ar = rowvals(m.linAeq)
        for col in 1:size(m.linAeq, 2)
            for k in nzrange(m.linAeq, col)
                rr = n + jm.neq + Ar[k]
                if !((rr, col) in seen)
                    push!(seen, (rr, col))
                    push!(I, rr)
                    push!(J, col)
                end
                if !((col, rr) in seen)
                    push!(seen, (col, rr))
                    push!(I, col)
                    push!(J, rr)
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

# The sparse slacked Jacobian in the dense layout [evaluator equality rows;
# linear-equality pins; evaluator slacked inequality rows], matching st.cE/
# st.cI and the λE/λI block split. (Callers restrict this path to pure
# evaluator models via _can_use_sparse_kkt.)
function _jump_slacked_jacobian_sparse(m::IPMModel, x::AbstractVector)
    jm = m.jump
    nji, nje = m.n_jump_ineq, m.n_jump_eq
    rowsbar = ineq_barrier_rows(m)
    parts = SparseMatrixCSC{Float64,Int}[]
    jump_rows = if nji > 0
        [i for i in 1:jm.nineq if !rowsbar[i]]
    else
        Int[]
    end
    Jjump = if nje > 0 || !isempty(jump_rows)
        NonconvexCore.jump_jacobian(jm, x)
    else
        nothing
    end
    # equality block first: evaluator equations, native equalities, linear
    # equalities (including fixed-variable pins)
    if nje > 0
        push!(parts, Jjump[(jm.nineq + 1):(jm.nineq + jm.neq), :])
    end
    for c in m.nleqs[(nje > 0 ? 2 : 1):end]
        _, Jc = value_jacobian(c, x)
        push!(parts, sparse(Jc))
    end
    if m.linAeq !== nothing
        push!(parts, m.linAeq)
    end
    # slacked inequalities: evaluator slacked rows, native slacked rows,
    # linear slacked rows
    if !isempty(jump_rows)
        push!(parts, Jjump[jump_rows, :])
    end
    for (k, c) in enumerate(m.nlineqs)
        (nji > 0 ? k > 1 : true) && !m.nlineq_barrier[k] || continue
        _, Jc = value_jacobian(c, x)
        push!(parts, sparse(Jc))
    end
    if m.linAineq !== nothing && any(.!m.lin_ineq_barrier)
        push!(parts, m.linAineq[.!m.lin_ineq_barrier, :])
    end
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
    δc::Float64;
    Jsl=nothing,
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
    Jsl === nothing && (Jsl = _jump_slacked_jacobian_sparse(m, st.x))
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

# Sparse direct LU solver for the slacked KKT system (UMFPACK with
# partial pivoting): avoids both the normal-equation squaring of the Schur
# complement and the unpivoted LDL inertia trials for very ill-conditioned
# active-set endgames. Regularization is only escalated when the pivoted
# solve fails or its residual check rejects the step.
function _slacked_kkt_matrix_lu(
    Hsp::SparseMatrixCSC,
    Jsp::SparseMatrixCSC,
    st::SlackedState,
    δw::Float64,
    δc_eq::Float64,
    δc_sl::Float64,
)
    n, mE, mI = st.n, st.mE, st.mI
    N = n + mE + mI
    If, Jf, Vf = findnz(Hsp)
    I = collect(If)
    J = collect(Jf)
    V = collect(Vf)
    @inbounds for i in 1:n
        δw != 0.0 && (push!(I, i); push!(J, i); push!(V, δw))
    end
    @inbounds for col in 1:size(Jsp, 2)
        for p in nzrange(Jsp, col)
            r = Jsp.rowval[p]
            val = Jsp.nzval[p]
            push!(I, n + r)
            push!(J, col)
            push!(V, val)
            push!(I, col)
            push!(J, n + r)
            push!(V, val)
        end
    end
    @inbounds for r in 1:mE
        push!(I, n + r)
        push!(J, n + r)
        push!(V, -δc_eq)
    end
    @inbounds for i in 1:mI
        D = δc_sl + st.s[i]^2 / st.mu
        push!(I, n + mE + i)
        push!(J, n + mE + i)
        push!(V, -D)
    end
    return sparse(I, J, V, N, N)
end

function _umfpack_solve_buffered!(
    st::SlackedState, cache::_SlackedJumpCache, F, K; tol::Float64=1e-8
)
    sol = cache.sol_buf
    ok = try
        ldiv!(sol, F, st.rhs)
        true
    catch
        false
    end
    ok && all(isfinite, sol) || return false, Inf
    res = cache.res_buf
    mul!(res, K, sol)
    @inbounds for i in eachindex(res)
        res[i] = st.rhs[i] - res[i]
    end
    den = max(norm(st.rhs), 1.0)
    rel = norm(res) / den
    if rel > 1e-12 && rel < 1e-2
        corr = cache.corr_buf
        okr = try
            ldiv!(corr, F, res)
            true
        catch
            false
        end
        if okr
            @inbounds for i in eachindex(sol)
                sol[i] += corr[i]
            end
            mul!(res, K, sol)
            @inbounds for i in eachindex(res)
                res[i] = st.rhs[i] - res[i]
            end
            rel = norm(res) / den
        end
    end
    if isfinite(rel) && rel <= tol
        copyto!(st.sol, sol)
        return true, rel
    end
    return false, rel
end

function _get_mumps_ws!(cache::_SlackedJumpCache)
    ws = cache.mumps_ws
    if ws === nothing
        ws = _MumpsWorkspace(cache.N, cache.mumps_irn, cache.mumps_jcn)
        cache.mumps_ws = ws
    end
    if !ws.initialized
        _mumps_initialize!(ws)
    end
    return ws
end

function _update_mumps_values!(
    cache::_SlackedJumpCache, ws::_MumpsWorkspace, K::SparseMatrixCSC
)
    @inbounds for i in eachindex(cache.mumps_K_pos)
        ws.a[i] = K.nzval[cache.mumps_K_pos[i]]
    end
    return ws
end

function _mumps_solve_checked!(
    st::SlackedState, cache::_SlackedJumpCache, ws::_MumpsWorkspace, K::SparseMatrixCSC;
)
    sol = cache.sol_buf
    ok = _mumps_solve!(ws, st.rhs, sol)
    ok && all(isfinite, sol) || return false, Inf
    res = cache.res_buf
    corr = cache.corr_buf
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
            if isfinite(rel) && 0.999999999 * previous < rel
                break
            end
        else
            break
        end
    end
    copyto!(st.sol, sol)
    return (isfinite(rel) && rel <= tol), rel
end

function solve_slacked_kkt_mumps!(
    st::SlackedState, m::IPMModel, opts::IPMOptions; reuse_factorization::Bool=false
)
    _slacked_jacobian_cached!(st, m)
    cache = _get_slacked_jump_cache!(st, m)
    cache === nothing && return false
    n, mE, mI = st.n, st.mE, st.mI
    N = n + mE + mI
    if reuse_factorization && cache.mumps_valid && cache.mumps_ws !== nothing
        ws = cache.mumps_ws
        ok, rel = _mumps_solve_checked!(st, cache, ws, cache.K)
        if ok || (isfinite(rel) && rel <= 1e-5)
            opts.verbose && println("  mumps KKT reuse relres=", rel)
            return true
        end
        cache.mumps_valid = false
    end
    ws = try
        _get_mumps_ws!(cache)
    catch
        return false
    end
    K = _update_slacked_jump_kkt!(cache, m, st, opts, 0.0, 0.0, 0.0)
    cache.mumps_valid = false
    δw = 0.0
    δc_eq = 0.0
    δc_sl = 0.0
    previous_primal = ws.prev_primal_reg
    dual_active = false
    pivtol = 1e-6
    piv_tried = false
    _mumps_set_pivtol!(ws, pivtol)
    for attempt in 1:80
        _update_mumps_values!(cache, ws, K)
        status = _mumps_factorize!(ws)
        status === :error && return false
        if status === :singular
            pos, neg, zero = 0, 0, N
            singular = true
            missing_neg = true
            missing_pos = true
        else
            pos, neg, zero = _mumps_inertia(ws)
            singular = zero > 0
            missing_neg = neg < (mE + mI)
            missing_pos = pos < n
            if pos == n && neg == (mE + mI) && zero == 0
                ok_sol, rel = _mumps_solve_checked!(st, cache, ws, K)
                if ok_sol || (isfinite(rel) && rel <= 1e-5 && piv_tried)
                    δw > 0.0 && (ws.prev_primal_reg = δw)
                    cache.mumps_valid = true
                    opts.verbose && println(
                        "  mumps KKT solved attempt=",
                        attempt,
                        " relres=",
                        rel,
                        " pw=",
                        δw,
                        " dc=",
                        δc_eq,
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
                    opts.verbose && println(
                        "  mumps KKT solved attempt=",
                        attempt,
                        " relres=",
                        rel,
                        " pw=",
                        δw,
                        " dc=",
                        δc_eq,
                    )
                    return true
                end
                singular = true
                missing_neg = false
                missing_pos = true
            end
        end
        dual_added = false
        dual_value = 1e-8 * st.mu^0.25
        if (singular || missing_neg) && !dual_active && dual_value > 0.0
            δc_eq = dual_value
            δc_sl = dual_value
            dual_active = true
            dual_added = true
            @inbounds for r in 1:mE
                K.nzval[cache.eq_K_pos[r]] -= δc_eq
            end
            @inbounds for i in 1:mI
                K.nzval[cache.sl_K_pos[i]] -= δc_sl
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
            @inbounds for i in 1:n
                K.nzval[cache.sigma_K_pos[i]] += dδw
            end
            piv_tried = false
            pivtol = 1e-6
            _mumps_set_pivtol!(ws, pivtol)
        end
    end
    return false
end

function solve_slacked_kkt_lu_sparse!(
    st::SlackedState,
    m::IPMModel,
    opts::IPMOptions;
    δc_eq0::Float64=1e-12,
    δc_sl0::Float64=0.0,
    δw0::Float64=1e-10,
    reuse_factorization::Bool=false,
)
    n, mE, mI = st.n, st.mE, st.mI
    N = n + mE + mI
    Jsp = _slacked_jacobian_cached!(st, m)
    size(Jsp) == (mE + mI, n) || (Jsp = sparse(Matrix(Jsp)))
    fast_cache = _get_slacked_jump_cache!(st, m)
    if fast_cache !== nothing
        if reuse_factorization && st.lu_valid && st.lu_cache !== nothing
            ok_reuse, rel_reuse = _umfpack_solve_buffered!(
                st, fast_cache, st.lu_cache, fast_cache.K
            )
            if ok_reuse
                opts.verbose && println("  lu KKT reuse relres=", rel_reuse)
                return true
            end
            opts.verbose && println("  lu KKT reuse rejected relres=", rel_reuse)
        end
        δc_eq = δc_eq0
        δc_sl = δc_sl0
        δw = δw0
        K = _update_slacked_jump_kkt!(fast_cache, m, st, opts, δw, δc_eq, δc_sl)
        st.lu_valid = false
        for trial in 1:20
            pat = st.lu_pattern
            pattern_ok =
                pat !== nothing &&
                pat[1] == size(K, 1) &&
                pat[2] == K.colptr &&
                pat[3] == K.rowval
            F = try
                if pattern_ok && st.lu_cache !== nothing
                    lu!(st.lu_cache, K; check=false, reuse_symbolic=true)
                else
                    Fnew = lu(K; check=false)
                    st.lu_cache = Fnew
                    st.lu_pattern = (size(K, 1), K.colptr, K.rowval)
                    Fnew
                end
            catch
                nothing
            end
            if F !== nothing
                ok_sol, rel = _umfpack_solve_buffered!(st, fast_cache, F, K)
                opts.verbose && println(
                    "  lu KKT trial ",
                    trial,
                    " relres=",
                    rel,
                    " dw=",
                    δw,
                    " dc=",
                    δc_eq,
                    ",",
                    δc_sl,
                )
                if ok_sol
                    st.lu_valid = true
                    return true
                end
            else
                opts.verbose && println(
                    "  lu KKT trial ",
                    trial,
                    " failed",
                    " dw=",
                    δw,
                    " dc=",
                    δc_eq,
                    ",",
                    δc_sl,
                )
            end
            δw_new = δw * 10.0
            δc_eq_new = δc_eq * 10.0
            δc_sl_new = max(δc_sl * 10.0, 1e-12)
            dδw = δw_new - δw
            dδc_eq = δc_eq_new - δc_eq
            dδc_sl = δc_sl_new - δc_sl
            @inbounds for i in 1:n
                K.nzval[fast_cache.sigma_K_pos[i]] += dδw
            end
            @inbounds for r in 1:mE
                K.nzval[fast_cache.eq_K_pos[r]] -= dδc_eq
            end
            @inbounds for i in 1:mI
                K.nzval[fast_cache.sl_K_pos[i]] -= dδc_sl
            end
            δw = δw_new
            δc_eq = δc_eq_new
            δc_sl = δc_sl_new
        end
        return false
    end
    Hsp = _slacked_hessian_sparse_generic(m, st, opts)
    δc_eq = δc_eq0
    δc_sl = δc_sl0
    δw = δw0
    for trial in 1:20
        K = _slacked_kkt_matrix_lu(Hsp, Jsp, st, δw, δc_eq, δc_sl)
        lu_res = try
            pat = st.lu_pattern
            pattern_ok =
                pat !== nothing &&
                pat[1] == size(K, 1) &&
                pat[2] == K.colptr &&
                pat[3] == K.rowval
            F = if pattern_ok && st.lu_cache !== nothing
                lu!(st.lu_cache, K; check=false, reuse_symbolic=true)
            else
                Fnew = lu(K; check=false)
                st.lu_cache = Fnew
                st.lu_pattern = (size(K, 1), copy(K.colptr), copy(K.rowval))
                Fnew
            end
            (F, F \ st.rhs)
        catch
            nothing
        end
        if lu_res !== nothing
            F, sol = lu_res
            if all(isfinite, sol)
                res = st.rhs .- K * sol
                den = max(norm(st.rhs), 1.0)
                rel = norm(res) / den
                if rel > 1e-12 && rel < 1e-2
                    sol .+= F \ res
                    res .= st.rhs .- K * sol
                    rel = norm(res) / den
                end
                opts.verbose && println(
                    "  lu KKT trial ",
                    trial,
                    " relres=",
                    rel,
                    " dw=",
                    δw,
                    " dc=",
                    δc_eq,
                    ",",
                    δc_sl,
                )
                if isfinite(rel) && rel <= 1e-8
                    st.sol .= sol
                    return true
                end
            else
                opts.verbose && println(
                    "  lu KKT trial ",
                    trial,
                    " nonfinite",
                    " dw=",
                    δw,
                    " dc=",
                    δc_eq,
                    ",",
                    δc_sl,
                )
            end
        else
            opts.verbose && println(
                "  lu KKT trial ",
                trial,
                " failed",
                " dw=",
                δw,
                " dc=",
                δc_eq,
                ",",
                δc_sl,
            )
        end
        δw *= 10.0
        δc_eq *= 10.0
        δc_sl = max(δc_sl * 10.0, 1e-12)
    end
    return false
end

function solve_slacked_kkt_schur_sparse!(
    st::SlackedState,
    m::IPMModel,
    opts::IPMOptions;
    δc_eq0::Float64=1e-12,
    δc_sl0::Float64=0.0,
)
    n, mE, mI = st.n, st.mE, st.mI
    mcon = mE + mI
    N = n + mcon
    Jsp = _slacked_jacobian_cached!(st, m)
    size(Jsp) == (mcon, n) || (Jsp = sparse(Matrix(Jsp)))
    Hsp = _slacked_hessian_sparse_generic(m, st, opts)
    rhs_x = view(st.rhs, 1:n)
    rhs_lam = view(st.rhs, (n + 1):N)
    δc_eq = δc_eq0
    δc_sl = δc_sl0
    δw = 0.0
    for trial in 1:24
        D = Vector{Float64}(undef, mcon)
        @inbounds for r in 1:mE
            D[r] = max(δc_eq, 1e-30)
        end
        @inbounds for i in 1:mI
            D[mE + i] = max(δc_sl + st.s[i]^2 / st.mu, 1e-30)
        end
        invD = 1.0 ./ D
        W = sparse(Diagonal(sqrt.(invD)) * Jsp)
        Wt = sparse(W')
        S = Hsp + Wt * W
        if δw > 0.0
            S = S + sparse(1:n, 1:n, fill(δw, n), n, n)
        end
        diagS = diag(S)
        sd = sqrt.(max.(abs.(diagS), 1e-20))
        Sscaled = sparse(Diagonal(1.0 ./ sd) * S * Diagonal(1.0 ./ sd))
        F = try
            cholesky(Symmetric(Sscaled); check=false)
        catch
            nothing
        end
        if F !== nothing && issuccess(F)
            rhs_dx = rhs_x + Jsp' * (invD .* rhs_lam)
            y = F \ (rhs_dx ./ sd)
            dx = y ./ sd
            for _ in 1:2
                r = rhs_dx .- S * dx
                norm(r) <= 1e-13 * max(norm(rhs_dx), 1.0) && break
                yc = F \ (r ./ sd)
                dx .+= yc ./ sd
            end
            dlam = invD .* (Jsp * dx .- rhs_lam)
            # verify the full (regularized) KKT residual; escalate if the
            # factor is too ill-conditioned to give an accurate step
            resx = Hsp * dx .+ Jsp' * dlam .- rhs_x
            if δw > 0.0
                resx .+= δw .* dx
            end
            resl = Jsp * dx .- D .* dlam .- rhs_lam
            num = sqrt(norm(resx)^2 + norm(resl)^2)
            den = max(sqrt(norm(rhs_x)^2 + norm(rhs_lam)^2), 1.0)
            opts.verbose && println(
                "  schur KKT trial ",
                trial,
                " relres=",
                num / den,
                " rex=",
                norm(resx) / max(norm(rhs_x), 1.0),
                " rlam=",
                norm(resl) / max(norm(rhs_lam), 1.0),
                " dw=",
                δw,
                " dc_eq=",
                δc_eq,
                " dc_sl=",
                δc_sl,
            )
            if isfinite(num) && num <= 1e-6 * den
                st.sol[1:n] .= dx
                st.sol[(n + 1):N] .= dlam
                return true
            end
        else
            opts.verbose && println(
                "  schur KKT trial ",
                trial,
                " chol failed",
                " dw=",
                δw,
                " dc_eq=",
                δc_eq,
                " dc_sl=",
                δc_sl,
            )
        end
        # alternate modest primal regularization and dual regularization;
        # increase the primal shift modulo, and only grow dual shifts slowly
        if trial % 2 == 1
            δw = max(δw * 10.0, 1e-10)
        else
            δw = max(δw * 10.0, 1e-8)
            δc_eq *= 10.0
            δc_sl = max(δc_sl * 10.0, 1e-12)
        end
    end
    return false
end

function solve_slacked_kkt_sparse!(
    st::SlackedState, m::IPMModel, opts::IPMOptions; δc0::Float64=1e-8
)
    n, mE, mI = st.n, st.mE, st.mI
    δc = δc0
    δw = 1e-10
    cache = if m.slacked_kkt_cache === nothing
        c = _slacked_sparse_cache(m, st)
        m.slacked_kkt_cache = c
        c
    else
        m.slacked_kkt_cache::SparseKKTCache
    end
    Jsl = _jump_slacked_jacobian_sparse(m, st.x)
    for trial in 1:20
        K = _fill_slacked_kkt_sparse!(cache, m, st, opts, δw, δc; Jsl=Jsl)
        # diagonal-congruent scaling (inertia-invariant)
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
            opts.verbose &&
                trial > 1 &&
                println(
                    "  sparse KKT trial ",
                    trial,
                    ": dmin/dmax=",
                    minimum(abs, D) / dmax,
                    " npos=",
                    npos,
                    "/",
                    n,
                    " dmax=",
                    dmax,
                )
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
                        opts.verbose &&
                            trial > 1 &&
                            println(
                                "  sparse KKT solved at trial ", trial, " relres=", relres
                            )
                        return true
                    end
                end
            end
        end
        δc *= 10.0
        # keep the established second-trial regularization, then escalate in
        # finer increments to avoid overshooting into a heavily damped Hessian
        δw *= (trial == 1 ? 100.0 : 10.0)
    end
    return false
end

# Generic sparse slacked KKT path (mixed/native models, linear inequality
# rows, non-set constraints): assemble the dense Hessian/Jacobian blocks once
# and convert to scaled sparse KKT matrices per regularization trial.
# Sparse slacked Jacobian for the generic sparse path: uses the evaluator
# sparse Jacobian for JuMP rows and sparse AD for native rows.
function _slacked_jacobian_sparse_any(m::IPMModel, x::AbstractVector)
    if m.jump !== nothing
        return _jump_slacked_jacobian_sparse(m, x)
    end
    parts = SparseMatrixCSC{Float64,Int}[]
    for c in m.nleqs
        Jc = NonconvexCore.sparse_jacobian(c, x)
        push!(parts, Jc)
    end
    m.linAeq !== nothing && push!(parts, m.linAeq)
    for (k, c) in enumerate(m.nlineqs)
        m.nlineq_barrier[k] && continue
        Jc = NonconvexCore.sparse_jacobian(c, x)
        push!(parts, Jc)
    end
    if m.linAineq !== nothing && any(.!m.lin_ineq_barrier)
        push!(parts, m.linAineq[.!m.lin_ineq_barrier, :])
    end
    isempty(parts) && return spzeros(0, m.n)
    Jsl = reduce(vcat, parts)
    if !isempty(m.con_scale)
        Jsl = Diagonal(m.con_scale) * Jsl
    end
    return Jsl
end

function _slacked_hessian_sparse_generic(m::IPMModel, st::SlackedState, opts::IPMOptions)
    if m.jump !== nothing
        cache = _get_slacked_jump_cache!(st, m)
        if cache !== nothing
            return _update_slacked_jump_hessian!(cache, m, st, opts)
        end
    end
    n = st.n
    Hsp = nothing
    if m.jump !== nothing
        jm = m.jump
        w = zeros(jm.nineq + jm.neq)
        r1_w = zeros(jm.nineq + jm.neq)
        _jump_slacked_barrier_weights!(w, r1_w, m, st.x, st.lamE, st.lamI, st.mu, opts)
        hvals = zeros(length(jm.hess_rows))
        NonconvexCore.jump_hessian_lagrangian!(
            jm, hvals, st.x, m.jump_obj ? m.obj_scale : 0.0, w
        )
        Hsp = if isempty(jm.hess_rows)
            spzeros(n, n)
        else
            Hraw = sparse(jm.hess_rows, jm.hess_cols, hvals, n, n)
            Hraw + sparse(transpose(Hraw)) - spdiagm(0 => diag(Hraw))
        end
        if any(>(0.0), r1_w)
            rows_act = findall(>(0.0), r1_w)
            Jsp = NonconvexCore.jump_jacobian(jm, st.x)
            Jact = Jsp[rows_act, :]
            sqrtw = sqrt.(r1_w[rows_act])
            W = sparse(Diagonal(sqrtw) * Jact)
            Hsp = Hsp + sparse(transpose(W)) * W
        end
        if _has_native_slacked_lagrangian(m)
            ncl = z -> _native_slacked_lagrangian_value(m, z, st.lamE, st.lamI)
            Hsp = Hsp + sparse(NonconvexCore.sparse_hessian(ncl, st.x))
        end
    else
        Hsp = sparse(
            NonconvexCore.sparse_hessian(
                _slacked_lagrangian(
                    m, st.lamE, st.lamI; mu=st.mu, opts=opts, include_linear_barriers=false
                ),
                st.x,
            ),
        )
        if m.linAineq !== nothing && any(m.lin_ineq_barrier)
            Hlin = zeros(n, n)
            _add_linear_ineq_barrier_hessian!(Hlin, m, st.x, st.mu, opts)
            Hsp = Hsp + sparse(Hlin)
        end
        for (k, (c, set, mode)) in enumerate(m.setcons)
            Hd = zeros(n, n)
            sd_barrier_hess_x!(
                Hd,
                c,
                set,
                st.x,
                Val(_eff_mode(mode, st.mu, opts)),
                opts.barrier.sd_type,
                opts,
            )
            Hsp = Hsp + sparse(st.mu .* Hd)
        end
    end
    σx = _slacked_sigma_x(st, m, opts)
    any(!iszero, σx) && (Hsp = Hsp + spdiagm(0 => σx))
    return Hsp
end

function solve_slacked_kkt_sparse_generic!(
    st::SlackedState, m::IPMModel, opts::IPMOptions; δc0::Float64=1e-8
)
    n, mE, mI = st.n, st.mE, st.mI
    N = n + mE + mI
    Jsp = _slacked_jacobian_cached!(st, m)
    size(Jsp) == (mE + mI, n) || (Jsp = sparse(Matrix(Jsp)))
    Hsp = _slacked_hessian_sparse_generic(m, st, opts)
    δc = δc0
    δw = 1e-10
    for trial in 1:20
        diagK = Vector{Float64}(undef, N)
        @inbounds for i in 1:n
            diagK[i] = Hsp[i, i] + δw
        end
        @inbounds for i in 1:mE
            diagK[n + i] = -δc
        end
        @inbounds for i in 1:mI
            diagK[n + mE + i] = -δc - st.s[i]^2 / st.mu
        end
        svec = sqrt.(max.(abs.(diagK), 1e-20))
        Kfull, Kupper = _scaled_sparse_kkt_matrices(
            Hsp, Jsp, svec, δw, δc, n, mE, mI; slacked=true, sval=st.s, mu=st.mu
        )
        okf = try
            F = LDLFactorizations.ldl(Symmetric(Kupper))
            D = F.d
            dmax = maximum(abs, D)
            npos = count(>(1e-12 * dmax), D)
            nneg = count(<(-1e-12 * dmax), D)
            if npos == n && npos + nneg == N && minimum(abs, D) > _SPARSE_PIVOT_RATIO * dmax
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
        δw *= (trial == 1 ? 100.0 : 10.0)
    end
    return false
end

function solve_slacked_kkt_dense!(
    st::SlackedState, m::IPMModel, opts::IPMOptions; δc0::Float64=1e-8, keep_rhs::Bool=false
)
    n = st.n
    δc = δc0
    δw = 1e-10
    rhs0 = keep_rhs ? copy(st.rhs) : nothing
    # assemble the blocks once; regularization retries only shift the
    # diagonal blocks in place instead of reassembling the Jacobian/Hessian
    assemble_slacked_kkt!(st, m, opts, δw, δc)
    for trial in 1:14
        if trial > 1
            δw_new = max(δw * 100.0, 1e-4)
            δc_new = δc * 10.0
            dδw = δw_new - δw
            dδc = δc_new - δc
            @inbounds for i in 1:n
                st.K[i, i] += dδw
            end
            @inbounds for i in 1:(st.mE + st.mI)
                idx = n + i
                st.K[idx, idx] -= dδc
            end
            δw = δw_new
            δc = δc_new
        end
        rhs0 === nothing || copyto!(st.rhs, rhs0)
        if _scaled_eigen_kkt_solve!(st, n)
            return true
        end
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
    αmax = Inf
    @inbounds for i in 1:m.n
        m.fixed_bounds[i] && continue
        # leave a representable margin to the bound: landing within a few
        # ulps of a bound rounds the trial iterate onto it and makes the
        # strict barrier infinite (forcing 2^-20 backtracking in the endgame)
        floor = eps() * max(1.0, abs(x[i]))
        if dx[i] < -1e-16 && isfinite(m.xl[i])
            allowance = max(x[i] - m.xl[i] - floor, 0.0)
            αmax = min(αmax, allowance / -dx[i])
        elseif dx[i] > 1e-16 && isfinite(m.xu[i])
            allowance = max(m.xu[i] - x[i] - floor, 0.0)
            αmax = min(αmax, allowance / dx[i])
        end
    end
    @inbounds for i in eachindex(s)
        ds[i] < -1e-16 && (αmax = min(αmax, -s[i] / ds[i]))
    end
    # IPOPT/Uno adaptive fraction-to-boundary on the filter path: τ =
    # max(τ_min, 1 - μ) removes the fixed-τ geometric crawl in the endgame;
    # the merit path keeps the fixed τ (its Armijo test lacks feasibility
    # pressure). The outward bound relaxation handles on-bound rounding.
    τ = if opts.adaptive_tau && opts.line_search === :filter
        max(opts.tau_min, 1.0 - min(mu, 1.0))
    else
        opts.tau
    end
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
    changed = false
    @inbounds for i in 1:m.n
        m.fixed_bounds[i] && continue
        min_slack = max(eps() * min(1.0, mu), 4.0 * eps() * max(1.0, abs(x[i])))
        if isfinite(m.xl[i]) && x[i] > m.xl[i] && x[i] - m.xl[i] < min_slack
            newb = min(x[i] - min_slack, prevfloat(x[i]))
            if newb != m.xl[i]
                m.xl[i] = newb
                changed = true
            end
        end
        if isfinite(m.xu[i]) && x[i] < m.xu[i] && m.xu[i] - x[i] < min_slack
            newb = max(x[i] + min_slack, nextfloat(x[i]))
            if newb != m.xu[i]
                m.xu[i] = newb
                changed = true
            end
        end
    end
    return changed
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
# Push variables near their finite bounds into the barrier interior
# (IPOPT/Uno push_variable_to_interior: k1 = k2 = 1e-2).
function _push_slacked_to_interior!(m::IPMModel, x::AbstractVector)
    k1 = 1e-2
    k2 = 1e-2
    @inbounds for i in 1:m.n
        m.fixed_bounds[i] && continue
        lo, hi = m.xl[i], m.xu[i]
        if isfinite(lo) && isfinite(hi)
            range = hi - lo
            range > 0.0 || continue
            lp = min(k1 * max(1.0, abs(lo)), k2 * range)
            up = min(k1 * max(1.0, abs(hi)), k2 * range)
            if x[i] < lo + lp
                x[i] = lo + lp
            elseif x[i] > hi - up
                x[i] = hi - up
            end
        elseif isfinite(lo)
            x[i] = max(x[i], lo + k1 * max(1.0, abs(lo)))
        elseif isfinite(hi)
            x[i] = min(x[i], hi - k1 * max(1.0, abs(hi)))
        end
    end
    return x
end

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
            st.rhs[n + mE + i] = -rI[i] + (st.s[i]^2 * st.lamI[i] / st.mu - 2 * st.s[i])
        end
        # the WB "same factorization": solve the already-assembled st.K with
        # the SOC RHS directly. NOTE: the dense solve functions must NOT be
        # used here — they re-assemble the RHS from the state and would
        # discard the SOC right-hand side.
        ok =
            if n + mE + mI > 600 && (
                _can_use_generic_sparse_kkt(m, opts; slacked=true) ||
                _can_use_sparse_kkt(m, opts; slacked=true)
            )
                solve_slacked_kkt_mumps!(st, m, opts; reuse_factorization=true) ||
                    solve_slacked_kkt_lu_sparse!(st, m, opts; reuse_factorization=true) ||
                    solve_slacked_kkt_schur_sparse!(st, m, opts) ||
                    solve_slacked_kkt_sparse_generic!(st, m, opts) ||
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
        _relax_bounds_around!(m, xt, st.mu)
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
                θt = _slacked_filter_theta!(cE_new, cI_new, m, xt, stt; buf=st.jump_g)
                β = opts.filter_beta
                γ = opts.slacked_filter_gamma
                pred = -αsoc * filter_ctx.dφbar
                switching =
                    pred > 0.0 &&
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
                        (
                            θt < β * filter_ctx.θ_cur ||
                            φbt < filter_ctx.φbar_cur - γ * filter_ctx.θ_cur
                        ) &&
                        _slacked_filter_acceptable(filter_ctx.filter, θt, φbt, β, γ)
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
        eval_slacked_cons!(cE_new, cI_new, m, xt; buf=st.jump_g)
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
# The slacked formulation absorbs inequalities through its slacks, so the
# pre-barrier stage only needs to move the iterate into a reasonable basin.
# Running it to the generic 200-iteration feasibility polish tries to make all
# slacked inequalities strictly feasible with a 1e-6 tolerance, which is both
# unnecessary and very expensive on large AC-OPF cases; cap the slacked stage
# budget (a user-provided smaller feasibility_max_iter is still honored).
# The slacked path only needs the stage to provide a reasonable starting
# point for the barrier; capping it at 20 avoids spending ~45% of the solve
# on a high-accuracy violation optimization that the barrier would redo.
# Validated on all PGLib Rosetta OPF cases (case5..case2869): same optima,
# fewer total barrier/stage evaluations than the previous 50-iteration cap.
const _SLACKED_STAGE_MAX_ITER = 20
# Direct barrier solves from mildly infeasible starts faster than paying for
# the pre-barrier feasibility stage; the stage is kept for larger violations
# (e.g. heavy equality-infeasible starts) where it substantially reduces the
# barrier work.
const _SLACKED_STAGE_VIOLATION_THRESHOLD = 5.0

function _lsq_multipliers!(st::SlackedState, m::IPMModel, opts::IPMOptions)
    n, mE, mI = st.n, st.mE, st.mI
    mcon = mE + mI
    mcon == 0 && return st
    if n + mcon > 2500
        # sparse least-squares multiplier initialization using MUMPS:
        # [I J'; J -delta I] [w; lambda] = [-g; 0]
        m.jump === nothing && return st
        Jsl = _slacked_jacobian_cached!(st, m)
        nlsq = n + mcon
        irn = Int32[]
        jcn = Int32[]
        vals = Float64[]
        for i in 1:n
            push!(irn, Int32(i))
            push!(jcn, Int32(i))
            push!(vals, 1.0)
        end
        delta = n < mcon ? _LSQ_DUAL_REG : 0.0
        @inbounds for col in 1:size(Jsl, 2)
            for p in nzrange(Jsl, col)
                r = Jsl.rowval[p]
                push!(irn, Int32(n + r))
                push!(jcn, Int32(col))
                push!(vals, Jsl.nzval[p])
            end
        end
        for i in 1:mcon
            push!(irn, Int32(n + i))
            push!(jcn, Int32(n + i))
            push!(vals, -delta)
        end
        gf = zeros(n)
        slacked_barrier_gradient!(gf, m, st.x, st.s, st.mu, opts)
        rhs = vcat(-gf, zeros(mcon))
        sol = _mumps_solve_lower_coo(nlsq, irn, jcn, vals, rhs)
        sol === nothing && return st
        λ = view(sol, (n + 1):nlsq)
        isfinite(maximum(abs, λ; init=0.0)) || return st
        maximum(abs, λ; init=0.0) <= _LSQ_MAX_NORM || return st
        copyto!(st.lamE, view(λ, 1:mE))
        @inbounds for i in 1:mI
            coef = st.mu / st.s[i]
            st.lamI[i] = clamp(λ[mE + i], coef / _K_SIGMA, _K_SIGMA * coef)
        end
        return st
    end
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
    isfinite(maximum(abs, λ; init=0.0)) || return st
    maximum(abs, λ; init=0.0) <= _LSQ_MAX_NORM || return st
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
        # sparse layout is [equalities; slacked inequalities] matching
        # [lamE; lamI]; avoids materializing the dense Jacobian
        Jsl = _slacked_jacobian_cached!(st, m)
        mul!(rstat, Jsl', [st.lamE; st.lamI], 1.0, 1.0)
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
            mul!(rstat, As', view(st.lamI, (n_nl_sl + 1):(n_nl_sl + size(As, 1))), 1.0, 1.0)
        end
    end
    return rstat
end

# Primal-dual stationarity residual with the explicit lagged box duals
# (the Newton RHS keeps the eliminated-barrier form from st.rstat). The log
# box barrier gradient in st.gf is mu/d, which loses precision when x sits
# within an ulp of a bound; the explicit duals are smooth there.
function _slacked_explicit_box_adjust!(
    rstat::AbstractVector, m::IPMModel, st::SlackedState, opts::IPMOptions
)
    (opts.barrier.box && opts.barrier.box_type === :log) || return rstat
    strict = m.strict[] || _slacked_strict_feasible(m, st.x, opts)
    strict || return rstat
    μ = st.mu
    @inbounds for i in 1:st.n
        m.fixed_bounds[i] && continue
        if isfinite(m.xl[i])
            d = st.x[i] - m.xl[i]
            if d > 0.0
                z = st.zL[i] > 0.0 ? st.zL[i] : μ / d
                rstat[i] += μ / d - z
            end
        end
        if isfinite(m.xu[i])
            d = m.xu[i] - st.x[i]
            if d > 0.0
                z = st.zU[i] > 0.0 ? st.zU[i] : μ / d
                rstat[i] += z - μ / d
            end
        end
    end
    return rstat
end

function _slacked_stationarity_explicit!(
    rstat::AbstractVector, m::IPMModel, st::SlackedState, opts::IPMOptions
)
    _slacked_stationarity!(rstat, m, st)
    return _slacked_explicit_box_adjust!(rstat, m, st, opts)
end

# Fill the slacked KKT right-hand side from the current state without
# requiring the dense Jacobian st.J (sparse/Krylov paths).
function _fill_slacked_rhs!(
    st::SlackedState, m::IPMModel; rstat::Union{Nothing,AbstractVector}=nothing
)
    n, mE, mI = st.n, st.mE, st.mI
    if rstat === nothing
        rstat = st.rstat
        _slacked_stationarity!(rstat, m, st)
    end
    st.rhs[1:n] .= .-rstat
    st.rhs[(n + 1):(n + mE)] .= .-st.cE
    @inbounds for i in 1:mI
        st.rhs[n + mE + i] = -st.cI[i] + (st.s[i]^2 * st.lamI[i] / st.mu - 2 * st.s[i])
    end
    return st.rhs
end

# Uno/IPOPT-style multiplier scalings for the barrier problem. Our slacks are
# eliminated, so lambda_I plays both the slacked-row multiplier and the
# magnitude of the corresponding slack-bound multiplier; box-bound duals are
# implicit (mu / distance).
function _slacked_multiplier_scales(st::SlackedState, m::IPMModel)
    lamE1 = sum(abs, st.lamE)
    lamI1 = sum(abs, st.lamI)
    box = 0.0
    nbox = 0
    @inbounds for i in 1:m.n
        m.fixed_bounds[i] && continue
        if isfinite(m.xl[i])
            nbox += 1
            d = st.x[i] - m.xl[i]
            d > 0.0 && (box += st.zL[i] > 0.0 ? st.zL[i] : st.mu / d)
        end
        if isfinite(m.xu[i])
            nbox += 1
            d = m.xu[i] - st.x[i]
            d > 0.0 && (box += st.zU[i] > 0.0 ? st.zU[i] : st.mu / d)
        end
    end
    stat_total = max(1, nbox + st.mE + 2 * st.mI)
    comp_total = max(1, nbox + st.mI)
    stat_scale = max(1.0, (lamE1 + 2 * lamI1 + box) / (100.0 * stat_total))
    comp_scale = max(1.0, (lamI1 + box) / (100.0 * comp_total))
    return stat_scale, comp_scale
end

function _slacked_complementarity_error(st::SlackedState, m::IPMModel)
    comp = 0.0
    @inbounds for i in eachindex(st.lamI)
        comp = max(comp, abs(st.lamI[i] * st.s[i]))
    end
    @inbounds for i in 1:st.n
        m.fixed_bounds[i] && continue
        if isfinite(m.xl[i])
            d = st.x[i] - m.xl[i]
            d > 0.0 && st.zL[i] > 0.0 && (comp = max(comp, abs(st.zL[i] * d)))
        end
        if isfinite(m.xu[i])
            d = m.xu[i] - st.x[i]
            d > 0.0 && st.zU[i] > 0.0 && (comp = max(comp, abs(st.zU[i] * d)))
        end
    end
    return comp
end

# IPOPT/MadNLP centrality error: complementarity products shifted by mu for
# all slacked rows and explicit variable bounds.
function _slacked_centrality_error(st::SlackedState, m::IPMModel, mu::Float64)
    cent = if isempty(st.lamI)
        0.0
    else
        maximum(i -> abs(st.lamI[i] * st.s[i] - mu), eachindex(st.lamI); init=0.0)
    end
    @inbounds for i in 1:st.n
        m.fixed_bounds[i] && continue
        if isfinite(m.xl[i])
            d = st.x[i] - m.xl[i]
            d > 0.0 && st.zL[i] > 0.0 && (cent = max(cent, abs(st.zL[i] * d - mu)))
        end
        if isfinite(m.xu[i])
            d = m.xu[i] - st.x[i]
            d > 0.0 && st.zU[i] > 0.0 && (cent = max(cent, abs(st.zU[i] * d - mu)))
        end
    end
    return cent
end

# Componentwise stationarity residual after removing the floating-point
# quantization floor of the implicit box-barrier gradient. With eliminated
# bound duals (z = mu / distance), an active bound at distance d=mu/z has
# curvature mu/d^2; a one-ulp change of x changes z by (mu/d^2)*eps(x), which
# can exceed the requested stationarity tolerance in the barrier endgame.
function _slacked_effective_dual_inf(st::SlackedState, m::IPMModel)
    # The explicit-dual stationarity residual no longer suffers from the
    # implicit mu/d box-gradient quantization; taking the raw residual avoids
    # an expensive O(nnz(J)) |J||lambda| magnitude pass on every iteration.
    isempty(st.rexpl) && return 0.0
    return maximum(abs, st.rexpl)
end

# Evaluate objective/barrier gradient/constraint residuals at st.x and
# return the primal feasibility, stationarity, and gradient-scale measures.
function _slacked_eval_residuals!(
    m::IPMModel, st::SlackedState, opts::IPMOptions; cons_cached::Bool=false
)
    reuse_x = st.cons_valid && st.cons_x == st.x
    if !reuse_x
        st.f = _aug_objective(m, st.x)
        m.counter[] += 1 + length(m.relaxed_eqs) + length(m.relaxed_ineqs)
    end
    slacked_barrier_gradient!(st.gf, m, st.x, st.s, st.mu, opts)
    if !(cons_cached || reuse_x)
        eval_slacked_cons!(st.cE, st.cI, m, st.x; buf=st.jump_g)
        copyto!(st.cons_x, st.x)
        st.cons_valid = true
    elseif cons_cached && !reuse_x
        # the caller supplied cE/cI at the new x (accepted trial point)
        copyto!(st.cons_x, st.x)
        st.cons_valid = true
    end
    primal_inf = if st.mI == NonconvexInteriorPoint.mI(m)
        # all inequalities are slacked: cE/cI already contain every constraint
        # value, just undo the constraint scaling for the raw violation measure
        sc = m.con_scale
        pE = if isempty(st.cE)
            0.0
        elseif isempty(sc)
            maximum(abs, st.cE)
        else
            maximum(i -> abs(st.cE[i] / sc[i]), eachindex(st.cE); init=0.0)
        end
        pI = if isempty(st.cI)
            0.0
        elseif isempty(sc)
            maximum(v -> max(v, 0.0), st.cI)
        else
            nE = st.mE
            maximum(i -> max(st.cI[i] / sc[nE + i], 0.0), eachindex(st.cI); init=0.0)
        end
        # slack consistency residual c_I + s (scaled barrier constraint)
        pS = if isempty(st.cI)
            0.0
        else
            maximum(i -> abs(st.cI[i] + st.s[i]), eachindex(st.cI); init=0.0)
        end
        max(pE, pI, pS, _set_violation(m, st.x))
    else
        cI_all = zeros(NonconvexInteriorPoint.mI(m))
        cE_all = zeros(st.mE)
        eval_nonlinear_cons!(cE_all, cI_all, m, st.x)
        eval_linear_cons!(cE_all, cI_all, m, st.x)
        max(
            isempty(cE_all) ? 0.0 : maximum(abs, cE_all),
            isempty(cI_all) ? 0.0 : maximum(v -> max(v, 0.0), cI_all),
            _set_violation(m, st.x),
        )
    end
    rstat = st.rstat
    _slacked_stationarity!(rstat, m, st)
    copyto!(st.rexpl, rstat)
    _slacked_explicit_box_adjust!(st.rexpl, m, st, opts)
    dual_inf = isempty(st.rexpl) ? 0.0 : maximum(abs, st.rexpl)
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
    gn = maximum(abs, g; init=0.0)
    if isfinite(gn) && gn > 0.0
        m.obj_scale = clamp(100.0 / gn, 1e-8, 1.0)
    end
    J = _jump_slacked_jacobian_sparse(m, x)
    mE_ = NonconvexInteriorPoint.mE(m)
    mI_ = n_slacked_rows(m)
    size(J, 1) == mE_ + mI_ || (m.obj_scale=1.0; return m)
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
    cE::AbstractVector,
    cI::AbstractVector,
    m::IPMModel,
    x::AbstractVector,
    s::AbstractVector;
    buf::Union{Nothing,AbstractVector}=nothing,
)
    eval_slacked_cons!(cE, cI, m, x; buf=buf)
    tE = isempty(cE) ? 0.0 : sum(abs, cE)
    tI = isempty(cI) ? 0.0 : sum(abs, cI .+ s)
    return tE + tI
end

function _slacked_filter_acceptable(
    filter::Vector{Tuple{Float64,Float64}}, θ::Float64, φ::Float64, β::Float64, γ::Float64
)
    @inbounds for (θj, φj) in filter
        (θ <= β * θj || φ <= φj - γ * θj) || return false
    end
    return true
end

function _slacked_filter_add!(
    filter::Vector{Tuple{Float64,Float64}},
    θ::Float64,
    φ::Float64,
    β::Float64,
    γ::Float64,
    capacity::Int=0,
)
    # an existing entry dominates the new pair if the new pair is not
    # acceptable with respect to it
    _slacked_filter_acceptable(filter, θ, φ, β, γ) || return Inf
    # drop entries whose forbidden region is contained in the new one
    filter2 = Tuple{Float64,Float64}[]
    for (θj, φj) in filter
        if θ <= θj && (φ - γ * θ) <= (φj - γ * θj)
            continue
        end
        push!(filter2, (θj, φj))
    end
    push!(filter2, (θ, φ))
    sort!(filter2; by=first)
    dropped = Inf
    if capacity > 0 && length(filter2) > capacity
        # fixed capacity: drop the largest-infeasibility entry and lower the
        # infeasibility upper bound to it (returned for the caller)
        dropped = filter2[end][1]
        pop!(filter2)
    end
    resize!(filter, length(filter2))
    copyto!(filter, filter2)
    return dropped
end

function _ipm_solve_slacked!(m::IPMModel, opts::IPMOptions, x0::Vector{Float64})
    _reset_bounds!(m)
    m.strict[] = false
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
    if !_strictly_feasible_zone(m, x) &&
        _raw_violation_max(m, x) > _SLACKED_STAGE_VIOLATION_THRESHOLD
        opts.verbose && println("feasibility stage: restoring feasibility")
        _feasibility_stage!(
            m,
            x,
            opts;
            slacked=true,
            max_iter=min(opts.feasibility_max_iter, _SLACKED_STAGE_MAX_ITER),
            deadline=t0 + opts.max_time,
        )
    end
    _push_slacked_to_interior!(m, x)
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
    initial_theta = _slacked_filter_theta!(
        _theta0_work, _thetaI_work, m, st.x, st.s; buf=st.jump_g
    )
    theta_upper = max(
        opts.filter_upper_bound, opts.filter_upper_bound_factor * initial_theta
    )
    theta_min = opts.filter_small_infeasibility_factor * max(1.0, initial_theta)
    filter_mu = st.mu
    restorations = 0
    filter_resets = 0
    successive_filter_rejections = 0
    ub_raises = 0
    ub_limited_streak = 0
    shortened_iterations = 0
    watchdog_active = false
    watchdog_trials = 0
    watchdog_x = similar(x)
    watchdog_s = similar(s)
    watchdog_theta = 0.0
    watchdog_phi = 0.0
    mu_floor = max(opts.mu_min, opts.tol / opts.barrier_update_fraction)
    need_eval = true
    primal_inf = Inf
    dual_inf = Inf
    scale = 1.0
    last_proj_iter = -100
    force_mu_decrease = false

    for iter in 1:opts.max_iter
        force_mu_decrease = false
        if time() - t0 > opts.max_time
            return _slacked_final_result(m, st, :time_limit, iter, opts; reason=:time_limit)
        end
        strict_changed = false
        if !m.strict[] && _slacked_strict_feasible(m, st.x, opts)
            m.strict[] = true
            strict_changed = true
        end
        bounds_changed = _relax_bounds_around!(m, st.x, st.mu)
        # --- evaluate (reuse the accepted-point evaluation when μ and the
        # bounds did not change since the end of the previous iteration) ---
        if need_eval || strict_changed || bounds_changed
            primal_inf, dual_inf, scale = _slacked_eval_residuals!(m, st, opts)
            need_eval = false
        end
        if opts.line_search === :filter && st.mu != filter_mu
            # a new barrier subproblem invalidates the old (theta, phi) filter
            empty!(slacked_filter)
            filter_mu = st.mu
            θr = sum(abs, st.cE) + sum(abs, st.cI .+ st.s)
            initial_theta = θr
            theta_upper = max(opts.filter_upper_bound, opts.filter_upper_bound_factor * θr)
            theta_min = opts.filter_small_infeasibility_factor * max(1.0, θr)
            ub_raises = 0
            ub_limited_streak = 0
            successive_filter_rejections = 0
            watchdog_active = false
            watchdog_trials = 0
            shortened_iterations = 0
        end

        # --- convergence ---
        stat_scale, comp_scale = _slacked_multiplier_scales(st, m)
        comp_err = _slacked_complementarity_error(st, m)
        dual_eff = _slacked_effective_dual_inf(st, m)
        if primal_inf <= opts.tol &&
            dual_eff <= 10 * opts.tol * stat_scale &&
            comp_err <= 10 * opts.tol * comp_scale
            return _slacked_final_result(m, st, :converged, iter, opts)
        end
        # practical convergence only near the terminal barrier: the projected
        # (NNLS) stationarity covers degenerate active sets (cost-piece
        # definitions) where the raw residual cannot shrink further
        if st.mu <= mu_floor && primal_inf <= opts.tol && iter - last_proj_iter >= 10
            last_proj_iter = iter
            gf_true = zeros(m.n)
            _objective_gradient(m, st.x, gf_true)
            m.obj_scale != 1.0 && (gf_true ./= m.obj_scale)
            dual_proj = _projected_dual(m, st.x, gf_true)
            proj_scale = max(1.0, maximum(abs, gf_true; init=0.0))
            if dual_proj <= max(
                opts.projected_dual_factor * opts.tol * proj_scale,
                opts.projected_dual_tolerance,
            )
                return _slacked_final_result(
                    m, st, :converged, iter, opts; reason=:acceptable
                )
            end
        end

        # --- KKT solve ---
        _fill_slacked_rhs!(st, m; rstat=st.rstat)
        ok = if mode === :direct
            if n + mE + mI > 600 && _can_use_generic_sparse_kkt(m, opts; slacked=true)
                solve_slacked_kkt_mumps!(st, m, opts) ||
                    solve_slacked_kkt_lu_sparse!(st, m, opts) ||
                    solve_slacked_kkt_schur_sparse!(st, m, opts) ||
                    solve_slacked_kkt_sparse_generic!(st, m, opts) ||
                    solve_slacked_kkt_dense!(st, m, opts; keep_rhs=true)
            elseif n + mE + mI > 600 && _can_use_sparse_kkt(m, opts; slacked=true)
                solve_slacked_kkt_mumps!(st, m, opts) ||
                    solve_slacked_kkt_lu_sparse!(st, m, opts) ||
                    solve_slacked_kkt_schur_sparse!(st, m, opts) ||
                    solve_slacked_kkt_sparse!(st, m, opts) ||
                    solve_slacked_kkt_dense!(st, m, opts; keep_rhs=true)
            else
                solve_slacked_kkt_dense!(st, m, opts; keep_rhs=true)
            end
        else
            true
        end
        if mode === :krylov
            op = SlackedKKTOp(m, st, opts, 1e-10, 1e-8)
            prec = if n + mE + mI <= 1500
                H = if m.jump !== nothing
                    _jump_slacked_lagrangian_hessian!(
                        zeros(n, n), m, st.x, st.lamE, st.lamI; mu=st.mu, opts=opts
                    )
                else
                    Hsc = value_hessian(
                        _slacked_lagrangian(
                            m,
                            st.lamE,
                            st.lamI;
                            mu=st.mu,
                            opts=opts,
                            include_linear_barriers=false,
                        ),
                        st.x,
                    )
                    _add_linear_ineq_barrier_hessian!(Hsc, m, st.x, st.mu, opts)
                    Hsc
                end
                for (k, (c, set, mode2)) in enumerate(m.setcons)
                    Hh = similar(H)
                    sd_barrier_hess_x!(
                        Hh,
                        c,
                        set,
                        st.x,
                        Val(_eff_mode(mode2, st.mu, opts)),
                        opts.barrier.sd_type,
                        opts,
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
        dφ = dφbar - ν * (sum(abs, st.cE) + sum(abs, st.cI .+ st.s))
        if dφ >= 0.0 && mode === :krylov
            ok = solve_slacked_kkt_dense!(st, m, opts)
            ok || return _slacked_final_result(m, st, :diverged, iter, opts)
            dx = view(st.sol, 1:n)
            dlam = view(st.sol, (n + 1):(n + mE + mI))
            dlamI = view(dlam, (mE + 1):(mE + mI))
            ds = _slacked_ds(st)
            dφbar = dot(st.gf, dx) - st.mu * (isempty(st.s) ? 0.0 : sum(ds ./ st.s))
            dφ = dφbar - ν * (sum(abs, st.cE) + sum(abs, st.cI .+ st.s))
        end

        # --- backtracking: WB filter (IPOPT preset) or exact-penalty merit ---
        α = _slacked_bound_step(st.x, st.s, dx, ds, m, opts, st.mu)
        α0 = α
        h0 = max(
            isempty(st.cE) ? 0.0 : maximum(abs, st.cE),
            isempty(st.cI) ? 0.0 : maximum(abs, st.cI .+ st.s; init=0.0),
        )
        θ_cur = sum(abs, st.cE) + sum(abs, st.cI .+ st.s)
        is_filter = opts.line_search === :filter
        φ0 = is_filter ? Inf : slacked_merit(m, st, st.x, st.s, opts; ν=ν)
        φbar_cur = is_filter ? slacked_barrier_value(m, st.x, st.s, st.mu, opts) : Inf
        dφ = if is_filter
            0.0
        else
            dφbar - ν * (sum(abs, st.cE) + sum(abs, st.cI .+ st.s))
        end
        accepted = false
        cons_valid = false
        htype = false
        filter_rejection = false
        ub_rejections = 0
        other_rejections = 0
        watchdog_full = false
        # watchdog (IPOPT): after a streak of shortened steps try full steps
        # without the globalization test for a few iterations; if the trial
        # is acceptable wrt the watchdog reference stop the watchdog, and if
        # the budget is exhausted revert to the watchdog iterate.
        if is_filter && opts.watchdog_shortened_iterations_trigger > 0
            if !watchdog_active &&
                shortened_iterations >= opts.watchdog_shortened_iterations_trigger
                watchdog_active = true
                watchdog_trials = 0
                watchdog_x .= st.x
                watchdog_s .= st.s
                watchdog_theta = θ_cur
                watchdog_phi = φbar_cur
                shortened_iterations = 0
            end
        end
        tiny_dir =
            maximum(i -> abs(dx[i]) / (1.0 + abs(st.x[i])), 1:n; init=0.0) <=
            opts.tiny_step_factor * eps()
        # Uno/IPOPT minimum step length for the filter line search
        pred_opt = -dφbar
        gamma_theta = 1.0 - opts.filter_beta
        alpha_min = gamma_theta
        if pred_opt > 0.0
            alpha_min = min(alpha_min, opts.slacked_filter_gamma * θ_cur / pred_opt)
            if θ_cur <= theta_min
                alpha_min = min(
                    alpha_min,
                    opts.switching_delta * θ_cur^opts.switching_infeasibility_exponent /
                    pred_opt^opts.switching_merit_exponent,
                )
            end
        end
        minimum_step_length = opts.line_search_gamma_alpha * alpha_min
        if watchdog_active
            xt .= st.x .+ α0 .* dx
            stt .= st.s .+ α0 .* ds
            _relax_bounds_around!(m, xt, st.mu)
            φt = slacked_barrier_value(m, xt, stt, st.mu, opts)
            if isfinite(φt) && all(>(0.0), stt)
                θt = _slacked_filter_theta!(cE_trial, cI_trial, m, xt, stt; buf=st.jump_g)
                cons_valid = true
                β = opts.filter_beta
                γ = opts.slacked_filter_gamma
                ref_ok = θt < β * watchdog_theta || φt < watchdog_phi - γ * watchdog_theta
                if ref_ok
                    watchdog_active = false
                    watchdog_trials = 0
                    shortened_iterations = 0
                    α = α0
                    accepted = true
                    watchdog_full = true
                elseif watchdog_trials < opts.watchdog_max_trial_iterations
                    watchdog_trials += 1
                    α = α0
                    accepted = true
                    watchdog_full = true
                else
                    st.x .= watchdog_x
                    st.s .= watchdog_s
                    _init_slacked_box_duals!(st, m)
                    _invalidate_slacked_jacobian!(st)
                    watchdog_active = false
                    watchdog_trials = 0
                    shortened_iterations = 0
                    primal_inf, dual_inf, scale = _slacked_eval_residuals!(m, st, opts)
                    need_eval = false
                    continue
                end
            else
                st.x .= watchdog_x
                st.s .= watchdog_s
                _init_slacked_box_duals!(st, m)
                _invalidate_slacked_jacobian!(st)
                watchdog_active = false
                watchdog_trials = 0
                shortened_iterations = 0
                primal_inf, dual_inf, scale = _slacked_eval_residuals!(m, st, opts)
                continue
            end
        elseif tiny_dir
            # tiny direction: accept the full step unchecked (IPOPT/MadNLP)
            # and force one barrier decrease at the end of the iteration.
            xt .= st.x .+ α0 .* dx
            stt .= st.s .+ α0 .* ds
            _relax_bounds_around!(m, xt, st.mu)
            if all(>(0.0), stt) && isfinite(slacked_barrier_value(m, xt, stt, st.mu, opts))
                α = α0
                accepted = true
                shortened_iterations = 0
                force_mu_decrease = true
            end
        end
        if !accepted
            while α > 1e-14
                xt .= st.x .+ α .* dx
                stt .= st.s .+ α .* ds
                _relax_bounds_around!(m, xt, st.mu)
                if is_filter
                    φbt = slacked_barrier_value(m, xt, stt, st.mu, opts)
                    if isfinite(φbt)
                        θt = _slacked_filter_theta!(
                            cE_trial, cI_trial, m, xt, stt; buf=st.jump_g
                        )
                        cons_valid = true
                        pred = -α * dφbar
                        β = opts.filter_beta
                        γ = opts.slacked_filter_gamma
                        switching =
                            pred > 0.0 &&
                            α * ((-dφbar)^opts.switching_merit_exponent) >
                            opts.switching_delta *
                            max(θ_cur, 0.0)^opts.switching_infeasibility_exponent
                        if θt < β * theta_upper
                            if switching && θ_cur <= theta_min
                                actual = φbar_cur - φbt
                                if actual >= opts.filter_armijo_fraction * max(0.0, pred)
                                    accepted = true
                                    break
                                end
                                other_rejections += 1
                            else
                                # IPOPT obj_max_inc: reject astronomical
                                # objective increases of h-type iterates
                                merit_ok = true
                                if φbt > φbar_cur && isfinite(φbar_cur)
                                    mag = abs(φbar_cur) > 10.0 ? log10(abs(φbar_cur)) : 1.0
                                    if opts.filter_merit_max_increase + mag <
                                        log10(φbt - φbar_cur)
                                        merit_ok = false
                                    end
                                end
                                θ_ok = θt <= β * θ_cur + 10 * eps() * abs(θ_cur)
                                φ_ok =
                                    φbt <= φbar_cur - γ * θ_cur + 10 * eps() * abs(φbar_cur)
                                if merit_ok && θ_cur > 0.0 && (θ_ok || φ_ok)
                                    if _slacked_filter_acceptable(
                                        slacked_filter, θt, φbt, β, γ
                                    )
                                        htype = true
                                        accepted = true
                                        break
                                    else
                                        filter_rejection = true
                                    end
                                end
                                other_rejections += 1
                            end
                        else
                            ub_rejections += 1
                        end
                    else
                        other_rejections += 1
                    end
                else
                    cons_valid = false
                    φ = slacked_merit(m, st, xt, stt, opts; ν=ν)
                    if isfinite(φ) && φ <= φ0 + 1e-4 * α * dφ
                        accepted = true
                        break
                    end
                end
                if α == α0 && mode === :direct
                    if is_filter
                        # cE_trial/cI_trial were just evaluated for the trial;
                        # trigger SOC on failure to reduce the filter
                        # infeasibility (MadNLP/IPOPT), not the inf-norm.
                        h_trial = max(
                            isempty(cE_trial) ? 0.0 : maximum(abs, cE_trial),
                            if isempty(cI_trial)
                                0.0
                            else
                                maximum(abs, cI_trial .+ stt; init=0.0)
                            end,
                        )
                        soc_trigger = isfinite(φbt) && θt >= θ_cur
                    else
                        eval_slacked_cons!(cE_trial, cI_trial, m, xt; buf=st.jump_g)
                        h_trial = max(
                            isempty(cE_trial) ? 0.0 : maximum(abs, cE_trial),
                            if isempty(cI_trial)
                                0.0
                            else
                                maximum(abs, cI_trial .+ stt; init=0.0)
                            end,
                        )
                        soc_trigger = h_trial >= h0
                    end
                    if soc_trigger
                        sol0 = copy(st.sol)
                        rhs0 = copy(st.rhs)
                        ctx = if is_filter
                            (
                            filter=slacked_filter,
                            θ_cur=θ_cur,
                            φbar_cur=φbar_cur,
                            dφbar=dφbar,
                            theta_upper=theta_upper,
                            theta_min=theta_min,
                        )
                        else
                            nothing
                        end
                        cons_valid = false
                        ok, αsoc, htype_soc = _slacked_soc!(
                            st,
                            m,
                            opts,
                            ν,
                            φ0,
                            dφ,
                            α0,
                            dx,
                            ds,
                            dlam,
                            xt,
                            stt,
                            h_trial,
                            cE_trial,
                            cI_trial;
                            filter_ctx=ctx,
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
                if is_filter && α <= minimum_step_length
                    other_rejections += 1
                    break
                end
            end
        end
        # filter upper-bound raise: a streak of steps whose only rejected
        # trials violated the infeasibility upper bound adapts the ceiling
        if accepted && is_filter && !watchdog_full
            if ub_rejections > 0 && other_rejections == 0
                ub_limited_streak += 1
                trigger = opts.filter_ubd_raise_trigger
                if trigger > 0 &&
                    ub_limited_streak >= trigger &&
                    ub_raises < opts.filter_ubd_max_raises &&
                    opts.filter_upper_bound_factor > 1.0
                    newub = opts.filter_upper_bound_factor * theta_upper
                    if isfinite(newub)
                        theta_upper = newub
                        ub_raises += 1
                    end
                    ub_limited_streak = 0
                end
            else
                ub_limited_streak = 0
            end
        else
            ub_limited_streak = 0
        end
        if htype
            dropped = _slacked_filter_add!(
                slacked_filter,
                θ_cur,
                φbar_cur,
                opts.filter_beta,
                opts.slacked_filter_gamma,
                opts.filter_capacity,
            )
            isfinite(dropped) && (theta_upper = min(theta_upper, dropped))
        end
        # filter reset heuristic after a streak of accepted iterates that
        # needed a filter-rejected trial
        if accepted && is_filter
            if filter_rejection
                successive_filter_rejections += 1
                if successive_filter_rejections >= opts.filter_reset_iteration_threshold &&
                    filter_resets < opts.max_number_filter_resets
                    empty!(slacked_filter)
                    filter_resets += 1
                    successive_filter_rejections = 0
                end
            else
                successive_filter_rejections = 0
            end
        end
        if !accepted
            if time() - t0 > opts.max_time
                return _slacked_final_result(
                    m, st, :time_limit, iter, opts; reason=:time_limit
                )
            end
            stat_scale, comp_scale = _slacked_multiplier_scales(st, m)
            dual_eff = _slacked_effective_dual_inf(st, m)
            comp_err = _slacked_complementarity_error(st, m)
            if primal_inf <= max(opts.projected_dual_factor * opts.tol, 1e-7) &&
                dual_eff <= max(100 * opts.tol * stat_scale, 1e-5) &&
                comp_err <= max(10 * opts.tol * comp_scale, 1e-7)
                return _slacked_final_result(
                    m, st, :converged, iter, opts; reason=:acceptable
                )
            end
            old_viol = _raw_violation_max(m, st.x)
            if old_viol > max(10 * opts.tol, 1e-6) && restorations < opts.max_restorations
                restorations += 1
                x_old = copy(st.x)
                opts.verbose && println("iter $iter: elastic restoration $restorations")
                _feasibility_stage!(
                    m,
                    st.x,
                    opts;
                    slacked=true,
                    max_iter=opts.restoration_max_iter,
                    x_ref=x_old,
                    prox=opts.restoration_prox_weight,
                    margin=opts.slacked_feasibility_margin,
                    stop_tol=max(10 * opts.tol, 1e-7),
                    deadline=t0 + opts.max_time,
                )
                viol_new = _raw_violation_max(m, st.x)
                target = max(opts.restoration_reduction_factor * old_viol, 10 * opts.tol)
                # elastic restoration exit tests: sufficient violation
                # reduction or reaching feasibility while improving
                restored_ok =
                    isfinite(viol_new) && viol_new < old_viol && viol_new <= target
                if !restored_ok && isfinite(viol_new)
                    restored_ok =
                        viol_new <= max(10 * opts.tol, 1e-6) && viol_new < old_viol
                end
                if restored_ok
                    _push_slacked_to_interior!(m, st.x)
                    cE_r = zeros(mE)
                    cI_r = zeros(mI)
                    eval_slacked_cons!(cE_r, cI_r, m, st.x; buf=st.jump_g)
                    st.s .= if is_filter
                        [max(-cI_r[i], 1e-2) for i in 1:mI]
                    else
                        [max(-cI_r[i] + 1.0, 1.0) for i in 1:mI]
                    end
                    fill!(st.lamE, 0.0)
                    st.mu = opts.mu_init
                    for i in 1:mI
                        st.lamI[i] = st.mu / st.s[i]
                    end
                    _lsq_multipliers!(st, m, opts)
                    if is_filter
                        empty!(slacked_filter)
                        θr = _slacked_filter_theta!(
                            _theta0_work, _thetaI_work, m, st.x, st.s; buf=st.jump_g
                        )
                        filter_mu = st.mu
                        initial_theta = θr
                        theta_upper = max(
                            opts.filter_upper_bound, opts.filter_upper_bound_factor * θr
                        )
                        theta_min = opts.filter_small_infeasibility_factor * max(1.0, θr)
                        ub_raises = 0
                        ub_limited_streak = 0
                        successive_filter_rejections = 0
                    end
                    _init_slacked_box_duals!(st, m)
                    _invalidate_slacked_jacobian!(st)
                    watchdog_active = false
                    watchdog_trials = 0
                    shortened_iterations = 0
                    st.last_E = Inf
                    nstall = 0
                    prev_dual = Inf
                    need_eval = true
                    continue
                else
                    st.x .= x_old
                    _init_slacked_box_duals!(st, m)
                end
            end
            return _slacked_final_result(m, st, :max_iter, iter, opts)
        end
        if !watchdog_full
            if α < 0.999 * α0 && α0 > 0.0
                shortened_iterations += 1
            else
                shortened_iterations = 0
            end
        end
        _update_slacked_box_duals!(st, m, α, dx)
        st.x .= st.x .+ α .* dx
        st.s .= st.s .+ α .* ds
        _invalidate_slacked_jacobian!(st)
        αd = opts.scale_duals_with_step_length ? α : 1.0
        τd = if opts.adaptive_tau && opts.line_search === :filter
            max(opts.tau_min, 1.0 - min(st.mu, 1.0))
        else
            opts.tau
        end
        # keep lamI nonnegative with a dual fraction-to-boundary cap (the
        # same adaptive τ as the primal rule on the filter path)
        @inbounds for i in 1:mI
            if dlamI[i] < 0.0
                αmax_i = -st.lamI[i] / dlamI[i]
                αmax_i >= 0.0 && (αd = min(αd, τd * αmax_i))
            end
        end
        αd = max(αd, 0.0)
        st.lamE .+= αd .* view(dlam, 1:mE)
        # the λI are the row duals of the slacked constraints; their
        # positivity is safeguarded by the separate dual step length above
        st.lamI .+= αd .* dlamI
        st.lamI .= max.(st.lamI, 0.0)
        # μ-aware slack floor: keep only a tiny numerical floor so active
        # slacks can follow the central path s* ≈ μ/λ* even for large scaled
        # multipliers (the earlier 1e-3μ clamp capped λ* at ~1e3 and pinned
        # the Newton step to the floor in the OPF endgame).
        sfloor = max(1e-300, min(opts.s_min, 1e-12 * st.mu))
        st.s .= max.(st.s, sfloor)
        # Ipopt Eq. 16 kappa-Sigma reset of the slacked bound multipliers
        @inbounds for i in 1:mI
            coef = st.mu / st.s[i]
            if isfinite(coef) && coef > 0.0
                st.lamI[i] = clamp(st.lamI[i], coef / _K_SIGMA, coef * _K_SIGMA)
            end
        end
        # the adaptive τ (→ 1 as μ → 0) can round a step exactly onto a
        # bound once the (1-τ) slack falls below the FP resolution; move
        # the bound outward instead of letting the barrier Hessian see a
        # zero slack (Ipopt's AdjustVariableBounds / Uno's
        # relax_bounds_around)
        _relax_bounds_around!(m, st.x, st.mu)
        # recompute residuals at the accepted point before the μ update
        # (never mix pre-step primal/stationarity values with post-step duals);
        # a normal filter trial already evaluated cE/cI at this exact x.
        if cons_valid
            copyto!(st.cE, cE_trial)
            copyto!(st.cI, cI_trial)
            primal_inf, dual_inf, scale = _slacked_eval_residuals!(
                m, st, opts; cons_cached=true
            )
        else
            primal_inf, dual_inf, scale = _slacked_eval_residuals!(m, st, opts)
        end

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
        sc_stat, sc_comp = _slacked_multiplier_scales(st, m)
        centrality = _slacked_centrality_error(st, m, st.mu)
        dual_eff = _slacked_effective_dual_inf(st, m)
        E_mu = max(dual_eff / sc_stat, primal_inf, centrality / sc_comp)
        stagnant = st.last_E <= 1.1 * E_mu
        st.last_E = E_mu
        # Uno/IPOPT Eq. 7 barrier update: while E_mu <= k_epsilon * mu, drop
        # mu by min(k_mu*mu, mu^theta_mu), recomputing the centrality error.
        mu_before = st.mu
        if force_mu_decrease || E_mu <= opts.barrier_k_epsilon * st.mu
            if opts.line_search === :filter
                while true
                    mu_next = max(
                        mu_floor,
                        min(
                            opts.mu_linear_decrease_factor * st.mu,
                            st.mu^opts.mu_superlinear_decrease_power,
                        ),
                    )
                    mu_next < st.mu || break
                    st.mu = mu_next
                    centrality = _slacked_centrality_error(st, m, st.mu)
                    E_mu = max(dual_eff / sc_stat, primal_inf, centrality / sc_comp)
                    st.mu <= mu_floor && break
                    E_mu <= opts.barrier_k_epsilon * st.mu || break
                end
            else
                st.mu = max(
                    mu_floor,
                    min(
                        opts.mu_linear_decrease_factor * st.mu,
                        st.mu^opts.mu_superlinear_decrease_power,
                    ),
                )
            end
        end
        need_eval = (st.mu != mu_before)

        opts.verbose && println(
            "iter $iter: mu = $(st.mu), primal_inf = $primal_inf, dual = $dual_inf, " *
            "f = $(st.f), alpha = $(α), alpha_d = $(αd), theta = $(θ_cur)",
        )
        if time() - t0 > opts.max_time
            return _slacked_final_result(m, st, :time_limit, iter, opts; reason=:time_limit)
        end
        # global stall: at the terminal barrier, the state has stopped
        # moving (frozen objective and residuals) — further iterations
        # cannot improve anything; let _slacked_final_result apply the
        # practical-convergence upgrade instead of burning max_iter
        fhist[iter % 3 + 1] = st.f
        fwindow = abs(st.f - fhist[(iter + 1) % 3 + 1]) <= 1e-8 * max(abs(st.f), 1.0)
        if st.mu <= mu_floor && primal_inf <= max(10 * opts.tol, 1e-8)
            if fwindow && abs(dual_inf - prev_dual) <= 1e-8 * max(dual_inf, 1.0)
                nstall += 1
            else
                nstall = 0
            end
            prev_dual = dual_inf
            if nstall >= 2
                stat_scale, comp_scale = _slacked_multiplier_scales(st, m)
                dual_eff = _slacked_effective_dual_inf(st, m)
                comp_err = _slacked_complementarity_error(st, m)
                if primal_inf <= max(10 * opts.tol, 1e-7) &&
                    dual_eff <= max(10 * opts.tol * stat_scale, 1e-7) &&
                    comp_err <= max(10 * opts.tol * comp_scale, 1e-7)
                    return _slacked_final_result(
                        m, st, :converged, iter, opts; reason=:acceptable
                    )
                end
                return _slacked_final_result(m, st, :max_iter, iter, opts)
            end
        end
    end
    return _slacked_final_result(m, st, :max_iter, opts.max_iter, opts)
end

function _slacked_final_result(
    m::IPMModel,
    st::SlackedState,
    status::Symbol,
    iterations::Int,
    opts::IPMOptions;
    reason::Union{Nothing,Symbol}=nothing,
)
    # compute truthful final residuals for every termination status
    primal_inf = _raw_violation_max(m, st.x)
    rstat = st.rstat
    _slacked_stationarity_explicit!(rstat, m, st, opts)
    dual_inf = isempty(rstat) ? 0.0 : maximum(abs, rstat)
    need_proj = status in (:diverged, :max_iter) || m.n <= 128
    dual_proj = dual_inf
    proj_tol = Inf
    if need_proj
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
    upgraded = false
    if status in (:diverged, :max_iter)
        if primal_inf <= max(100 * opts.tol, 1e-6) && dual_proj <= proj_tol
            status = :converged
            upgraded = true
        elseif primal_inf <= max(100 * opts.tol, 1e-6)
            _slacked_stationarity_explicit!(rstat, m, st, opts)
            stat_scale, comp_scale = _slacked_multiplier_scales(st, m)
            dual_eff = _slacked_effective_dual_inf(st, m)
            comp_err = _slacked_complementarity_error(st, m)
            if dual_eff <= max(10 * opts.tol * stat_scale, 1e-7) &&
                comp_err <= max(10 * opts.tol * comp_scale, 1e-7)
                status = :converged
                upgraded = true
            end
        end
    end
    fmin = m.obj === nothing ? 0.0 : Float64(m.obj(st.x))
    reason_final = if reason !== nothing
        reason
    elseif status === :converged
        upgraded ? :acceptable : :optimal
    elseif status === :diverged
        :restoration_failed
    elseif status === :time_limit
        :time_limit
    else
        status
    end
    comp = if isempty(st.lamI)
        0.0
    else
        maximum(abs, st.lamI[i] * st.s[i] for i in eachindex(st.lamI); init=0.0)
    end
    lbdual = zeros(m.n)
    ubdual = zeros(m.n)
    if opts.barrier.box && (m.strict[] || _slacked_strict_feasible(m, st.x, opts))
        @inbounds for i in 1:m.n
            m.fixed_bounds[i] && continue
            use_z = opts.barrier.box_type === :log
            if isfinite(m.xl[i])
                d = st.x[i] - m.xl[i]
                d > 0 && (lbdual[i] = (use_z && st.zL[i] > 0.0) ? st.zL[i] : st.mu / d)
            end
            if isfinite(m.xu[i])
                d = m.xu[i] - st.x[i]
                d > 0 && (ubdual[i] = (use_z && st.zU[i] > 0.0) ? st.zU[i] : st.mu / d)
            end
        end
    end
    duals = (;
        equality=copy(st.lamE),
        inequality=copy(st.lamI),
        lower_bounds=lbdual,
        upper_bounds=ubdual,
    )
    residuals = (;
        primal_inf,
        dual_inf,
        projected_dual_inf=dual_proj,
        complementarity=comp,
        barrier_mu=st.mu,
        scaled=!isempty(m.con_scale) || m.obj_scale != 1.0,
    )
    return IPMResult(
        copy(st.x),
        fmin,
        status,
        m.counter[],
        iterations,
        duals,
        copy(st.s),
        residuals,
        reason_final,
        st.mu,
        0.0,
    )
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
    Jsl::Any # cached sparse slacked Jacobian [equalities; slacked I]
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
    Jsl = m.jump === nothing ? nothing : _jump_slacked_jacobian_sparse(m, st.x)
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
        _jump_slacked_lagrangian_hessprod!(
            yx, m, st.x, dx, st.lamE, st.lamI; mu=st.mu, opts=op.opts
        )
    else
        hvp!(
            yx,
            _slacked_lagrangian(
                m, st.lamE, st.lamI; mu=st.mu, opts=op.opts, include_linear_barriers=false
            ),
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
    @inbounds for i in 1:n
        yx[i] += (op.σx[i] + op.δw) * dx[i]
    end
    # (1,2): J' dλ (dλ layout is [equality rows; slacked ineq rows])
    if m.jump !== nothing
        Jsl = op.Jsl # sparse rows [equalities; slacked inequalities]
        mul!(yx, view(Jsl, 1:mE, :)', view(dλ, 1:mE), 1.0, 1.0)
        mul!(yx, view(Jsl, (mE + 1):(mE + mI), :)', view(dλ, (mE + 1):(mE + mI)), 1.0, 1.0)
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
        Jsl = op.Jsl
        mul!(view(yλ, 1:mE), view(Jsl, 1:mE, :), dx)
        mul!(view(yλ, (mE + 1):(mE + mI)), view(Jsl, (mE + 1):(mE + mI), :), dx)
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
