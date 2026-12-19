"""
    FirstOrderInnerAlg

Built-in first-order inner optimizer for [`IPMAlg`](@ref)'s primal-barrier
subproblems. It uses a limited-memory BFGS method (L-BFGS) with an Armijo
backtracking line search on the smoothly-extended barrier objective
`barrier_objective_ext`. Only first-order gradients of the objective and
constraints are required; no Hessians are formed.

Box bounds are enforced as hard bounds via coordinatewise projection/active
bounds, matching the bound-constrained barrier submodel used with generic
inner optimizers; inequalities enter through the extended barrier. Models
with equality constraints use a different inner optimizer (e.g.
`PercivalAlg()` or `IpoptAlg()`), since equalities need a constrained
subproblem solver.

Options are passed through `IPMOptions(inner_options=FirstOrderInnerOptions(...))`.
"""
struct FirstOrderInnerAlg <: AbstractOptimizer end

"""
    FirstOrderInnerOptions(; memory=10, max_iter=200, max_feval=2000,
        tol=1e-4, rel_tol=1e-4, c1=1e-4, max_ls=30, ls_backoff=0.5,
        keep_memory=true)

Options for [`FirstOrderInnerAlg`](@ref).

- `memory`: number of L-BFGS curvature pairs retained.
- `max_iter`: maximum L-BFGS iterations per barrier subproblem.
- `max_feval`: maximum objective evaluations per barrier subproblem.
- `tol`, `rel_tol`: stop when the infinity norm of the gradient over free
  variables is at most `tol + rel_tol * g0norm`.
- `c1`: Armijo sufficient-decrease parameter.
- `max_ls`: maximum backtracking trials per line search.
- `ls_backoff`: backtracking factor.
- `keep_memory`: reuse L-BFGS curvature history across outer barrier
  iterations (when `false`, memory is cleared for each subproblem).
"""
struct FirstOrderInnerOptions
    memory::Int
    max_iter::Int
    max_feval::Int
    tol::Float64
    rel_tol::Float64
    c1::Float64
    max_ls::Int
    ls_backoff::Float64
    keep_memory::Bool
end

function FirstOrderInnerOptions(;
    memory::Integer=10,
    max_iter::Integer=200,
    max_feval::Integer=2000,
    tol::Real=1e-4,
    rel_tol::Real=1e-4,
    c1::Real=1e-4,
    max_ls::Integer=30,
    ls_backoff::Real=0.5,
    keep_memory::Bool=true,
)
    memory >= 1 || throw(ArgumentError("memory must be positive"))
    max_iter >= 1 || throw(ArgumentError("max_iter must be positive"))
    max_feval >= 1 || throw(ArgumentError("max_feval must be positive"))
    tol >= 0 || throw(ArgumentError("tol must be nonnegative"))
    rel_tol >= 0 || throw(ArgumentError("rel_tol must be nonnegative"))
    0 < c1 < 1 || throw(ArgumentError("c1 must lie in (0, 1)"))
    max_ls >= 1 || throw(ArgumentError("max_ls must be positive"))
    0 < ls_backoff < 1 || throw(ArgumentError("ls_backoff must lie in (0, 1)"))
    return FirstOrderInnerOptions(
        Int(memory),
        Int(max_iter),
        Int(max_feval),
        Float64(tol),
        Float64(rel_tol),
        Float64(c1),
        Int(max_ls),
        Float64(ls_backoff),
        keep_memory,
    )
end

mutable struct _FirstOrderInnerState
    S::Vector{Vector{Float64}}
    Y::Vector{Vector{Float64}}
    gamma::Float64
    q::Vector{Float64}
    alpha::Vector{Float64}
    gp_old::Vector{Float64}
    yvec::Vector{Float64}
    wbuf::Vector{Float64}
    lin_v::Vector{Float64}
    lin_w::Vector{Float64}
end
function _FirstOrderInnerState()
    return _FirstOrderInnerState(
        Vector{Float64}[],
        Vector{Float64}[],
        1.0,
        Float64[],
        Float64[],
        Float64[],
        Float64[],
        Float64[],
        Float64[],
        Float64[],
    )
end

struct FirstOrderInnerResult <: AbstractResult
    minimizer::Vector{Float64}
    minimum::Float64
    raw_objective::Float64
    status::Symbol
    fcalls::Int
    iterations::Int
    gradient::Union{Nothing,Vector{Float64}}
end

function _first_order_clear!(state::_FirstOrderInnerState)
    empty!(state.S)
    empty!(state.Y)
    state.gamma = 1.0
    return state
end

function _first_order_push!(
    state::_FirstOrderInnerState, s::Vector{Float64}, y::Vector{Float64}, memory::Int
)
    sy = dot(s, y)
    yy = dot(y, y)
    ss = dot(s, s)
    sy > 1e-12 * sqrt(ss * yy) || return state
    yy > 0.0 || return state
    if length(state.S) == memory
        popfirst!(state.S)
        popfirst!(state.Y)
    end
    push!(state.S, copy(s))
    push!(state.Y, copy(y))
    state.gamma = sy / yy
    return state
end

function _first_order_direction!(
    d::Vector{Float64}, g::Vector{Float64}, state::_FirstOrderInnerState
)
    k = length(state.S)
    if k == 0
        @inbounds for i in eachindex(d)
            d[i] = -g[i]
        end
        return d
    end
    q = state.q
    resize!(q, length(g))
    copyto!(q, g)
    α = state.alpha
    resize!(α, k)
    @inbounds for i in k:-1:1
        s = state.S[i]
        y = state.Y[i]
        ρ = inv(dot(s, y))
        α[i] = ρ * dot(s, q)
        axpy!(-α[i], y, q)
    end
    @inbounds for i in eachindex(d)
        d[i] = state.gamma * q[i]
    end
    @inbounds for i in 1:k
        s = state.S[i]
        y = state.Y[i]
        ρ = inv(dot(s, y))
        β = ρ * dot(y, d)
        axpy!(α[i] - β, s, d)
    end
    @inbounds for i in eachindex(d)
        d[i] = -d[i]
    end
    return d
end

# Box-bound projection helpers. The submodel enforces variable bounds as hard
# box constraints (while inequalities are handled via the extended barrier),
# so steps are clipped coordinatewise instead of blocking the whole direction
# when one variable reaches a bound.
function _first_order_clip!(
    xt::Vector{Float64},
    x::AbstractVector,
    d::AbstractVector,
    α::Float64,
    m::IPMModel,
    opts::IPMOptions,
)
    @inbounds for i in 1:m.n
        v = x[i] + α * d[i]
        if !m.fixed_bounds[i] && opts.barrier.box
            isfinite(m.xl[i]) && (v = max(v, m.xl[i]))
            isfinite(m.xu[i]) && (v = min(v, m.xu[i]))
        end
        xt[i] = v
    end
    return xt
end

# Projected gradient for the box constraints (components pointing outside a
# bound are set to zero; inward components remain active).
function _first_order_projected_gradient!(
    gp::Vector{Float64},
    blocked::BitVector,
    g::AbstractVector,
    x::AbstractVector,
    m::IPMModel,
    opts::IPMOptions,
)
    tol = 1e-12
    @inbounds for i in 1:m.n
        blocked[i] = false
        if m.fixed_bounds[i]
            gp[i] = 0.0
            blocked[i] = true
        elseif opts.barrier.box &&
            isfinite(m.xl[i]) &&
            x[i] <= m.xl[i] + tol * (1 + abs(m.xl[i]))
            if g[i] > 0.0
                gp[i] = 0.0
                blocked[i] = true
            else
                gp[i] = g[i]
            end
        elseif opts.barrier.box &&
            isfinite(m.xu[i]) &&
            x[i] >= m.xu[i] - tol * (1 + abs(m.xu[i]))
            if g[i] < 0.0
                gp[i] = 0.0
                blocked[i] = true
            else
                gp[i] = g[i]
            end
        else
            gp[i] = g[i]
        end
    end
    return blocked
end

# Value and gradient of the smoothly-extended barrier in one pass, using the
# objective gradient from one reverse pass and analytic/adjoint barrier terms.
# Mirrors `barrier_objective_ext` exactly for non-JuMP models.
function _first_order_value_gradient!(
    g::AbstractVector,
    m::IPMModel,
    aug,
    x::AbstractVector,
    mu::Float64,
    opts::IPMOptions,
    state::_FirstOrderInnerState,
)
    f, gobj = value_gradient(aug, x)
    gobj === nothing ? fill!(g, 0.0) : copyto!(g, gobj)
    φ = f
    isfinite(φ) || return (Inf, f)
    sel = opts.barrier
    ε = 1e-6
    PEN = 1e8
    @inline function bval_dt(t)
        if t > ε
            return -mu * log(t), -mu / t
        elseif t > 0.0
            return mu * (-log(ε) - (t - ε) / ε), -mu / ε
        else
            return PEN * t^2, 2 * PEN * t
        end
    end
    w = state.wbuf
    for (k, c) in enumerate(m.nlineqs)
        m.nlineq_barrier[k] || continue
        y, back = Zygote.pullback(c, x)
        if y isa Number
            resize!(w, 1)
            t = -y
            val, dt = bval_dt(t)
            φ += val
            w[1] = -dt
            seed = w[1]
        else
            v = y isa AbstractArray ? vec(y) : _vec(y)
            nv = length(v)
            resize!(w, nv)
            @inbounds for j in 1:nv
                t = -v[j]
                val, dt = bval_dt(t)
                φ += val
                w[j] = -dt
            end
            seed = y isa AbstractArray ? reshape(w, size(y)) : w
        end
        gz = back(seed)
        ge = gz === nothing ? nothing : (gz isa Tuple ? gz[1] : gz)
        ge === nothing || (g .+= ge)
    end
    if m.linAineq !== nothing && any(m.lin_ineq_barrier)
        nrows = size(m.linAineq, 1)
        v = resize!(state.lin_v, nrows)
        wlin = resize!(state.lin_w, nrows)
        mul!(v, m.linAineq, x)
        @. v -= m.linbineq
        fill!(wlin, 0.0)
        mask = m.lin_ineq_barrier
        @inbounds for i in eachindex(mask)
            mask[i] || continue
            t = -v[i]
            val, dt = bval_dt(t)
            φ += val
            wlin[i] = -dt
        end
        mul!(g, m.linAineq', wlin, 1.0, 1.0)
    end
    if sel.box
        @inbounds for i in 1:m.n
            m.fixed_bounds[i] && continue
            if isfinite(m.xl[i])
                t = x[i] - m.xl[i]
                val, dt = bval_dt(t)
                φ += val
                g[i] += dt
            end
            if isfinite(m.xu[i])
                t = m.xu[i] - x[i]
                val, dt = bval_dt(t)
                φ += val
                g[i] -= dt
            end
        end
    end
    for (k, (c, set, mode)) in enumerate(m.setcons)
        effm = _eff_mode(mode, mu, opts)
        bv = sd_barrier_value_c(c, set, x, Val(effm), sel.sd_type, opts)
        isfinite(bv) || return (Inf, f)
        φ += mu * bv
        grad = resize!(state.wbuf, m.n)
        sd_barrier_grad_x!(grad, c, set, x, Val(effm), sel.sd_type, opts)
        g .+= mu .* grad
    end
    return (φ, f)
end

# First-order feasibility restoration for the built-in first-order path:
# projected L-BFGS on the C¹ violation objective, keeping box bounds enforced
# so domain-limited models (e.g. stress^q with a density floor) stay valid.
function _first_order_feasibility_stage!(
    m::IPMModel,
    x::Vector{Float64},
    opts::IPMOptions,
    inner::FirstOrderInnerOptions,
    state::_FirstOrderInnerState,
    t0::Float64,
)
    _strictly_feasible_zone(m, x) && return x
    opts.feasibility_max_iter > 0 || return x
    m.jump === nothing || begin
        _feasibility_stage!(m, x, opts; deadline=t0 + opts.max_time)
        return x
    end
    _first_order_clear!(state)
    n = m.n
    ε = opts.feasibility_margin
    wstage = opts.feasibility_objective_weight
    feas_obj = z -> begin
        val = _violation_objective(m, z; ε=ε)
        if wstage != 0.0 && m.obj !== nothing
            val += wstage * m.obj_scale * m.obj(z)
        end
        val
    end
    xt = similar(x)
    g = zeros(Float64, n)
    gp = zeros(Float64, n)
    blocked = falses(n)
    d = zeros(Float64, n)
    gnew = zeros(Float64, n)
    svec = zeros(Float64, n)
    f, grad0 = value_gradient(feas_obj, x)
    m.counter[] += 1
    grad0 === nothing ? fill!(g, 0.0) : copyto!(g, grad0)
    isfinite(f) || return x
    _first_order_projected_gradient!(gp, blocked, g, x, m, opts)
    g0norm = maximum(abs, gp; init=0.0)
    gtol = max(1e-8, 1e-6 * g0norm)
    fcalls = 1
    iter = 0
    status = :max_iter
    while iter < opts.feasibility_max_iter
        time() > t0 + opts.max_time && break
        _strictly_feasible_zone(m, x) && (status=:converged; break)
        gnorm = maximum(abs, gp; init=0.0)
        if gnorm <= gtol
            status = :converged
            break
        end
        accepted = false
        fnew = f
        ls_status = :line_search_failed
        for attempt in 1:2
            if attempt == 1
                _first_order_direction!(d, gp, state)
            else
                _first_order_clear!(state)
                @inbounds for i in 1:n
                    d[i] = -gp[i]
                end
            end
            @inbounds for i in 1:n
                blocked[i] && (d[i] = 0.0)
            end
            dg = dot(gp, d)
            if !(dg < 0.0) || !isfinite(dg)
                attempt == 1 && continue
                ls_status = :stalled
                break
            end
            α = 1.0
            if isempty(state.S)
                gnorm2 = norm(gp)
                gnorm2 > 0.0 && (α = min(1.0, 0.1 * sqrt(n) / gnorm2))
            end
            for ls in 1:inner.max_ls
                time() > t0 + opts.max_time && (ls_status=:time_limit; break)
                _first_order_clip!(xt, x, d, α, m, opts)
                svec .= xt .- x
                dg_actual = dot(g, svec)
                if !(dg_actual < 0.0) || !isfinite(dg_actual)
                    α *= inner.ls_backoff
                    α < 1e-24 && break
                    continue
                end
                trial_grad = false
                if ls == 1
                    ft, gradt = value_gradient(feas_obj, xt)
                    m.counter[] += 1
                    fcalls += 1
                    if isfinite(ft)
                        gradt === nothing ? fill!(gnew, 0.0) : copyto!(gnew, gradt)
                        trial_grad = true
                    end
                else
                    ft = feas_obj(xt)
                    m.counter[] += 1
                    fcalls += 1
                end
                if isfinite(ft) && ft <= f + inner.c1 * dg_actual
                    accepted = true
                    fnew = ft
                    if !trial_grad
                        fval, gradt = value_gradient(feas_obj, xt)
                        fnew = fval
                        m.counter[] += 1
                        fcalls += 1
                        gradt === nothing ? fill!(gnew, 0.0) : copyto!(gnew, gradt)
                    end
                    break
                end
                fcalls >= inner.max_feval && (ls_status=:max_feval; break)
                α *= inner.ls_backoff
                α < 1e-24 && break
            end
            accepted && break
            (ls_status in (:time_limit, :max_feval, :stalled)) && break
        end
        accepted || break
        resize!(state.gp_old, n)
        copyto!(state.gp_old, gp)
        x .= xt
        f = fnew
        g .= gnew
        _first_order_projected_gradient!(gp, blocked, g, x, m, opts)
        resize!(state.yvec, n)
        @. state.yvec = gp - state.gp_old
        _first_order_push!(state, svec, state.yvec, inner.memory)
        iter += 1
    end
    _strictly_feasible_zone(m, x) ||
        opts.verbose && println(
            "first-order feasibility stage: residual violation remains " *
            "$(_raw_violation_max(m, x))",
        )
    _first_order_clear!(state)
    return x
end

# Solve one barrier subproblem at μ with projected L-BFGS.
function _first_order_inner_solve!(
    m::IPMModel,
    opts::IPMOptions,
    x0::AbstractVector,
    mu::Float64,
    inner::FirstOrderInnerOptions,
    state::_FirstOrderInnerState,
    t0::Float64,
)
    inner.keep_memory || _first_order_clear!(state)
    n = m.n
    x = Vector{Float64}(x0)
    xt = similar(x)
    g = zeros(Float64, n)
    gp = zeros(Float64, n)
    blocked = falses(n)
    d = zeros(Float64, n)
    gnew = zeros(Float64, n)
    svec = zeros(Float64, n)
    f_eval = z -> barrier_objective_ext(m, z, mu, opts)
    use_fast_eval = m.jump === nothing
    aug = use_fast_eval ? _aug_obj_closure(m) : nothing

    if use_fast_eval
        f, raw_f = _first_order_value_gradient!(g, m, aug, x, mu, opts, state)
    else
        f, grad0 = value_gradient(f_eval, x)
        grad0 === nothing ? fill!(g, 0.0) : copyto!(g, grad0)
        raw_f = _aug_objective(m, x)
    end
    m.counter[] += 1
    isfinite(f) ||
        return FirstOrderInnerResult(x, f, raw_f, :not_strictly_feasible, 1, 0, nothing)
    _first_order_projected_gradient!(gp, blocked, g, x, m, opts)
    g0norm = maximum(abs, gp; init=0.0)
    gtol = inner.tol + inner.rel_tol * g0norm
    fcalls = 1
    iter = 0
    status = :max_iter

    while iter < inner.max_iter
        time() > t0 + opts.max_time && (status=:time_limit; break)
        gnorm = maximum(abs, gp; init=0.0)
        if gnorm <= gtol
            status = :converged
            break
        end
        accepted = false
        fnew = f
        rawnew = raw_f
        trial_grad = false
        ls_status = :line_search_failed
        for attempt in 1:2
            if attempt == 1
                _first_order_direction!(d, gp, state)
            else
                # L-BFGS line search failed or direction was not a descent
                # direction: retry once with a fresh steepest-descent step.
                _first_order_clear!(state)
                @inbounds for i in 1:n
                    d[i] = -gp[i]
                end
            end
            @inbounds for i in 1:n
                blocked[i] && (d[i] = 0.0)
            end
            dg = dot(gp, d)
            if !(dg < 0.0) || !isfinite(dg)
                if attempt == 1
                    continue
                else
                    ls_status = :stalled
                    break
                end
            end
            α = 1.0
            if isempty(state.S)
                gnorm2 = norm(gp)
                if gnorm2 > 0.0
                    α = min(1.0, 0.1 * sqrt(n) / gnorm2)
                end
            end
            ls_status = :line_search_failed
            for ls in 1:inner.max_ls
                time() > t0 + opts.max_time && (ls_status=:time_limit; break)
                _first_order_clip!(xt, x, d, α, m, opts)
                svec .= xt .- x
                dg_actual = dot(g, svec)
                if !(dg_actual < 0.0) || !isfinite(dg_actual)
                    α *= inner.ls_backoff
                    α < 1e-24 && break
                    continue
                end
                trial_grad = false
                trial_raw = raw_f
                if ls == 1
                    if use_fast_eval
                        ft, trial_raw = _first_order_value_gradient!(
                            gnew, m, aug, xt, mu, opts, state
                        )
                    else
                        fv, gradt = value_gradient(f_eval, xt)
                        if isfinite(fv)
                            gradt === nothing ? fill!(gnew, 0.0) : copyto!(gnew, gradt)
                        end
                        ft = fv
                        trial_raw = _aug_objective(m, xt)
                    end
                    m.counter[] += 1
                    fcalls += 1
                    if isfinite(ft)
                        trial_grad = true
                    end
                else
                    ft = f_eval(xt)
                    m.counter[] += 1
                    fcalls += 1
                end
                if isfinite(ft) && ft <= f + inner.c1 * dg_actual
                    accepted = true
                    fnew = ft
                    if trial_grad
                        rawnew = trial_raw
                    end
                    ls_status = :accepted
                    break
                end
                fcalls >= inner.max_feval && (ls_status=:max_feval; break)
                α *= inner.ls_backoff
                α < 1e-24 && break
            end
            if accepted
                if !trial_grad
                    if use_fast_eval
                        fgrad, rawnew = _first_order_value_gradient!(
                            gnew, m, aug, xt, mu, opts, state
                        )
                    else
                        fgrad, gradt = value_gradient(f_eval, xt)
                        gradt === nothing ? fill!(gnew, 0.0) : copyto!(gnew, gradt)
                        rawnew = _aug_objective(m, xt)
                    end
                    m.counter[] += 1
                    fcalls += 1
                end
                break
            end
            (ls_status in (:time_limit, :max_feval, :stalled)) && break
        end
        accepted || (status=ls_status; break)
        x .= xt
        f = fnew
        raw_f = rawnew
        resize!(state.gp_old, n)
        copyto!(state.gp_old, gp)
        g .= gnew
        _first_order_projected_gradient!(gp, blocked, g, x, m, opts)
        resize!(state.yvec, n)
        @. state.yvec = gp - state.gp_old
        _first_order_push!(state, svec, state.yvec, inner.memory)
        iter += 1
        fcalls >= inner.max_feval && (status=:max_feval; break)
        if iter == inner.max_iter
            status = :max_iter
        end
    end

    return FirstOrderInnerResult(
        copy(x), f, raw_f, status, fcalls, iter, use_fast_eval ? copy(g) : nothing
    )
end
