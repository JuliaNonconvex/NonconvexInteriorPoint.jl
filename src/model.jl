# Flattening of a NonconvexCore VecModel into the interior-point form.
#
# Conversion rules:
# - classical `EqConstraint`/`IneqConstraint` become equality/slacked-inequality
#   constraints (the wrappers already return the violation `f(x) - rhs`),
# - `FunctionInSet` constraints are normalized: order sets (`LessThan`,
#   `GreaterThan`, `Interval`, `Nonnegatives`, `Nonpositives`), `EqualTo` and
#   `Zeros` become classical equalities/inequalities, `Simplex` becomes a
#   nonnegativity inequality plus a sum-to-one equality, `SetProduct`s are
#   split into their components, `Reals` is dropped, and `PSDCone` (plus the
#   legacy `SDConstraint`) remains as a barrier set constraint,
# - constraints with a `LinearFunction` (or a constant Jacobian, when the
#   `linear_constraints` probe is enabled) are collected into native sparse
#   linear blocks with cached Jacobians,
# - constraints whose labels are selected in `relaxed_labels` are moved into a
#   quadratic penalty instead of being enforced.

const _SetCons = Tuple{Any,AbstractSet,Symbol}

"""
    IPMModel

The flattened interior-point model: objective, box bounds, nonlinear
equalities and (per-constraint barrier-masked) inequalities, native linear
equality/inequality blocks with cached Jacobians, and barrier set
constraints (PSD cones). Built from a NonconvexCore `VecModel` by
`build_ipm_model`; the masks `nlineq_barrier`/`lin_ineq_barrier` record
which inequalities enter the barrier (`true`) and which are slacked
(`false`).
"""
mutable struct IPMModel
    n::Int
    xl::Vector{Float64}
    xu::Vector{Float64}
    # variables with xl == xu (fixed): they carry no bound barrier — a
    # zero-width log barrier is infinite everywhere — and are instead
    # pinned by identity rows appended to the linear equality block
    fixed_bounds::BitVector
    x0::Vector{Float64}
    # objective (callable, or nothing for feasibility problems)
    obj::Any
    # nonlinear (non-relaxed) constraints in violation form
    nleqs::Vector{Any}
    nlineqs::Vector{Any}
    nleq_modes::Vector{Symbol}
    nlineq_modes::Vector{Symbol}
    # per-inequality barrier selection (true = in the barrier, false =
    # slacked): per nonlinear constraint and per linear row
    nlineq_barrier::Vector{Bool}
    lin_ineq_barrier::Vector{Bool}
    # native linear constraints (constant Jacobians)
    linAeq::Union{Nothing,SparseMatrixCSC{Float64,Int}}
    linbeq::Union{Nothing,Vector{Float64}}
    linAineq::Union{Nothing,SparseMatrixCSC{Float64,Int}}
    linbineq::Union{Nothing,Vector{Float64}}
    # barrier set constraints (PSDCone): (callable, set, mode)
    setcons::Vector{_SetCons}
    # relaxed constraints (quadratic penalty)
    relaxed_eqs::Vector{Any}
    relaxed_ineqs::Vector{Any}
    rho::Float64
    # strict-barrier mode: set once the iterate is feasible w.r.t. the
    # inequalities/bounds, so the line search can never accept infeasible
    # points again (the smooth extension is only for infeasible starts)
    strict::Base.RefValue{Bool}
    counter::Base.RefValue{Int}
    # The shared MathOptInterface evaluator of the JuMP-converted part of
    # the model (nothing otherwise): values, Jacobians and Lagrangian
    # Hessians of the JuMP rows are read from it directly — the evaluator
    # cannot be traced by AD. Mixed models (JuMP + native constraints) keep
    # the evaluator for the JuMP rows and use AD for the native rows; the
    # JuMP rows always come first in the constraint layout.
    jump::Union{Nothing,NonconvexCore.JuMPEvaluator}
    # the objective is JuMP-backed (its gradient/Hessian come from the
    # evaluator); the JuMP inequality rows are nlineqs[1] (n_jump_ineq of
    # them), the JuMP equality rows are nleqs[1] (n_jump_eq of them)
    jump_obj::Bool
    n_jump_ineq::Int
    n_jump_eq::Int
    # cached sparse-KKT structures (pattern + symbolic LDL factorization),
    # built lazily on the first sparse solve — one for the primal-barrier
    # layout and one for the slacked layout (the patterns differ)
    kkt_cache::Any
    slacked_kkt_cache::Any
    # IPOPT-style function scaling (set by the slacked filter path):
    # objective is multiplied by obj_scale and constraint row i by
    # con_scale[i] in the dense [equalities; slacked inequalities] layout.
    obj_scale::Float64
    con_scale::Vector{Float64}
    # pristine copies of the variable bounds: the solver performs temporary
    # outward bound relaxations (`_relax_bounds_around!`) and must not leak
    # them across solves
    xl_orig::Vector{Float64}
    xu_orig::Vector{Float64}
end

function _reset_bounds!(m::IPMModel)
    copyto!(m.xl, m.xl_orig)
    copyto!(m.xu, m.xu_orig)
    return m
end

mE(m::IPMModel) = n_eq_nl(m) + n_eq_lin(m)
mI(m::IPMModel) = n_ineq_nl(m) + n_ineq_lin(m)

isfixed_bound(m::IPMModel, i::Integer) = m.fixed_bounds[i]

# Numbers of equality/inequality rows (constraint functions may be
# vector-valued).
n_eq_nl(m::IPMModel) = sum(c -> getdim(c), m.nleqs; init=0)
n_eq_lin(m::IPMModel) = m.linAeq === nothing ? 0 : size(m.linAeq, 1)
n_ineq_nl(m::IPMModel) = sum(c -> getdim(c), m.nlineqs; init=0)
n_ineq_lin(m::IPMModel) = m.linAineq === nothing ? 0 : size(m.linAineq, 1)

# Per-row barrier masks (true = in the barrier, false = slacked).
function ineq_barrier_rows(m::IPMModel)
    rows = Bool[]
    for (k, c) in enumerate(m.nlineqs)
        append!(rows, fill(m.nlineq_barrier[k], getdim(c)))
    end
    append!(rows, m.lin_ineq_barrier)
    return rows
end

# Any inequality excluded from the barrier (→ the slacked/mixed path).
function any_ineq_slacked(m::IPMModel)
    any(!, m.nlineq_barrier) && return true
    any(!, m.lin_ineq_barrier) && return true
    return false
end

# Constraint labels (NonconvexCore's flag mechanism).
_flags(c) = hasfield(typeof(c), :flags) ? c.flags : Set{Symbol}()

# Per-constraint evaluation mode selected through the labels.
function _mode(flags::Set{Symbol}, opts::IPMOptions)
    sel = opts.evaluation
    # explicit per-constraint labels dominate the *_all defaults; when both
    # explicit labels are present trace wins over matrixfree
    !isempty(intersect(flags, sel.trace)) && return :trace
    !isempty(intersect(flags, sel.matrixfree)) && return :matrixfree
    sel.trace_all && return :trace
    sel.matrixfree_all && return :matrixfree
    return :dense
end

# A scalar bound as a vector of the right length.
_vec_b(v::Real, dim::Int) = fill(Float64(v), dim)
_vec_b(v::AbstractVector, ::Int) = vec(Float64.(v))

# Extract (A, b) from a LinearFunction-backed constraint, if any.
function _linear_parts(f)
    f isa LinearFunction || return nothing
    b = f.b === nothing ? zeros(eltype(f.A), size(f.A, 1)) : f.b
    return f.A, b
end

# Convert a `FunctionInSet` whose function is a `LinearFunction` into native
# linear blocks. Returns `nothing` if the set cannot be converted this way
# (i.e. PSD blocks), or a tuple of `(:eq, A, rhs)` / `(:ineq, A, ub)` pieces.
function _convert_linear_set(c::FunctionInSet)
    f = getfunction(c)
    (A, b) = _linear_parts(f)
    A === nothing && return nothing
    set = c.set
    # A PSD component cannot be converted into a linear block: fall back to
    # the generic conversion (which keeps it as a barrier set constraint).
    _linear_set_supported(set) || return nothing
    out = Tuple{Symbol,Any,Any}[]
    _linear_set_rows!(out, A, b, set)
    return out
end

_linear_set_supported(::PSDCone) = false
function _linear_set_supported(set::SetProduct)
    return all(_linear_set_supported, components(set))
end
_linear_set_supported(::AbstractSet) = true

function _linear_set_rows!(out, A, b, set::LessThan)
    return push!(out, (:ineq, A, _vec_b(set.upper, size(A, 1)) .- b))
end
function _linear_set_rows!(out, A, b, set::GreaterThan)
    return push!(out, (:ineq, -A, b .- _vec_b(set.lower, size(A, 1))))
end
function _linear_set_rows!(out, A, b, set::Interval)
    push!(out, (:ineq, A, _vec_b(set.upper, size(A, 1)) .- b))
    return push!(out, (:ineq, -A, b .- _vec_b(set.lower, size(A, 1))))
end
function _linear_set_rows!(out, A, b, set::EqualTo)
    return push!(out, (:eq, A, _vec_b(set.value, size(A, 1)) .- b))
end
function _linear_set_rows!(out, A, b, ::Zeros)
    return push!(out, (:eq, A, .-b))
end
function _linear_set_rows!(out, A, b, ::Nonnegatives)
    return push!(out, (:ineq, -A, b))
end
function _linear_set_rows!(out, A, b, ::Nonpositives)
    return push!(out, (:ineq, A, .-b))
end
function _linear_set_rows!(out, A, b, set::Simplex)
    push!(out, (:ineq, -A, b))
    onesrow = ones(1, size(A, 1))
    return push!(out, (:eq, onesrow * A, [1.0 - sum(b)]))
end
function _linear_set_rows!(out, A, b, set::SetProduct)
    comps = collect(components(set))
    # Split the rows of A per component (vector sets take `dim` rows, PSD
    # blocks take `dim^2` rows).
    offset = 1
    for s in comps
        d = _set_rows(s)
        rows = collect(offset:(offset + d - 1))
        Ablock = A[rows, :]
        bblock = b[rows]
        _linear_set_rows!(out, Ablock, bblock, s)
        offset += d
    end
end
_linear_set_rows!(out, A, b, ::Reals) = nothing
function _linear_set_rows!(out, A, b, set::PSDCone)
    # Handled as a barrier set constraint; nothing to do here.
    return nothing
end
function _linear_set_rows!(out, A, b, set)
    return throw(ArgumentError("set $set of $(typeof(set)) is not supported by IPMAlg"))
end

# Number of rows a component set occupies in a vector value.
_set_rows(s::PSDCone) = s.dim^2
_set_rows(s) = getdim(s)

# Generic (nonlinear) conversion of a FunctionInSet into classical
# constraints + barrier set constraints. Returns a vector of entries:
# `(:eq, callable)`, `(:ineq, callable)`, `(:set, callable, set)`.
function _convert_set(c::FunctionInSet)
    out = Any[]
    _convert_set_rec!(out, c, getfunction(c), c.set)
    return out
end

function _convert_set_rec!(out, c, f, set::LessThan)
    ub = _vec_b(set.upper, set.dim)
    return push!(out, (:ineq, FunctionWrapper(x -> f(x) .- ub, set.dim)))
end
function _convert_set_rec!(out, c, f, set::GreaterThan)
    lb = _vec_b(set.lower, set.dim)
    return push!(out, (:ineq, FunctionWrapper(x -> lb .- f(x), set.dim)))
end
function _convert_set_rec!(out, c, f, set::Interval)
    ub = _vec_b(set.upper, set.dim)
    lb = _vec_b(set.lower, set.dim)
    push!(out, (:ineq, FunctionWrapper(x -> f(x) .- ub, set.dim)))
    return push!(out, (:ineq, FunctionWrapper(x -> lb .- f(x), set.dim)))
end
function _convert_set_rec!(out, c, f, set::EqualTo)
    return push!(
        out, (:eq, FunctionWrapper(x -> f(x) .- _vec_b(set.value, set.dim), set.dim))
    )
end
function _convert_set_rec!(out, c, f, set::Zeros)
    return push!(out, (:eq, FunctionWrapper(f, set.dim)))
end
function _convert_set_rec!(out, c, f, set::Nonnegatives)
    return push!(out, (:ineq, FunctionWrapper(x -> -f(x), set.dim)))
end
function _convert_set_rec!(out, c, f, set::Nonpositives)
    return push!(out, (:ineq, FunctionWrapper(f, set.dim)))
end
function _convert_set_rec!(out, c, f, set::Simplex)
    push!(out, (:ineq, FunctionWrapper(x -> -f(x), set.dim)))
    return push!(out, (:eq, FunctionWrapper(x -> [sum(f(x)) - 1.0], 1)))
end
function _convert_set_rec!(out, c, f, ::Reals)
    return nothing
end
function _convert_set_rec!(out, c, f, set::PSDCone)
    return push!(out, (:set, f, set))
end
function _convert_set_rec!(out, c, f, set::SetProduct)
    comps = collect(components(set))
    # Tuple outputs carry each component separately; flat vector/matrix
    # outputs concatenate the components (each occupying _set_rows(s) rows).
    offset = 1
    for (j, s) in enumerate(comps)
        d = _set_rows(s)
        rows = offset:(offset + d - 1)
        fj = let rows = rows, j = j
            x -> _component_value(f(x), j, rows)
        end
        _convert_set_rec!(out, c, fj, s)
        offset += d
    end
end
# The j-th component of a product-set value (tuple carries components
# separately; flat vectors/matrices are sliced by the component rows).
_component_value(v::Tuple, j, rows) = v[j]
function _component_value(v::AbstractVector, j, rows)
    return v[rows]
end
function _component_value(v::AbstractMatrix, j, rows)
    return vec(v)[rows]
end
function _convert_set_rec!(out, c, f, set)
    return throw(ArgumentError("set $set of $(typeof(set)) is not supported by IPMAlg"))
end

# Jacobian-constancy probe: detect (numerically) linear constraints so their
# Jacobians can be cached once. A value-only affine test runs first so that
# large nonlinear vector constraints (e.g. element-wise stress constraints)
# are rejected without ever materializing their full Jacobian. The
# perturbation is deterministic (no RNG: the user's rng in IPMOptions is
# reserved for the trace estimators, whose probe draws must not be disturbed
# by model construction).
function _probe_linear(c, x0)
    try
        n = length(x0)
        v0 = _vec(c(x0))
        Δ1 = 1e-3 .* sin.(1.0:n)
        v1p = _vec(c(x0 .+ Δ1))
        v1m = _vec(c(x0 .- Δ1))
        all(isfinite, v0) && all(isfinite, v1p) && all(isfinite, v1m) ||
            return nothing
        isapprox(v1p .+ v1m, 2 .* v0; rtol=1e-9, atol=1e-11) ||
            return nothing
        Δ2 = 1e-3 .* cos.(1.7 .* (1:n))
        v2p = _vec(c(x0 .+ Δ2))
        v2m = _vec(c(x0 .- Δ2))
        all(isfinite, v2p) && all(isfinite, v2m) || return nothing
        isapprox(v2p .+ v2m, 2 .* v0; rtol=1e-9, atol=1e-11) ||
            return nothing
        v12 = _vec(c(x0 .+ Δ1 .+ Δ2))
        all(isfinite, v12) || return nothing
        isapprox(v12, v1p .+ v2p .- v0; rtol=1e-9, atol=1e-11) ||
            return nothing
        _, J0 = value_jacobian(c, x0)
        b = v0 .- J0 * x0
        return J0, b
    catch
        return nothing
    end
end

# Compatibility accessor for the shared JuMP/MOI evaluator. Released
# NonconvexCore 2.3.2 exposes the JuMP evaluator types and derivative
# routines but not the newer jump_evaluator/_raw_jump_function convenience
# helpers, so keep the small probe local.
_raw_jump_function(f) =
    if f isa NonconvexCore.FlattenedFunction
        _raw_jump_function(NonconvexCore.getrawfunction(f))
    elseif f isa NonconvexCore.FunctionWrapper
        _raw_jump_function(NonconvexCore.getfunction(f))
    else
        f
    end

function _model_jump_evaluator(model::AbstractModel)
    obj = getobjective(model)
    obj === nothing && return nothing
    raw = _raw_jump_function(getfunction(obj))
    raw isa NonconvexCore.JuMPModelObjective || return nothing
    m = raw.m
    for (cs, T, count) in (
        (model.ineq_constraints, NonconvexCore.JuMPModelIneq, m.nineq),
        (model.eq_constraints, NonconvexCore.JuMPModelEq, m.neq),
    )
        if count == 0
            isempty(cs.fs) || return nothing
        else
            length(cs.fs) == 1 || return nothing
            c = only(cs.fs)
            f = _raw_jump_function(c.f)
            (f isa T && f.m === m && getdim(c) == count && all(iszero, c.rhs)) ||
                return nothing
        end
    end
    return m
end

"""
    build_ipm_model(m::VecModel, opts::IPMOptions)

Convert the `VecModel` `m` into the interior-point [`IPMModel`](@ref) form.
"""
function build_ipm_model(m::AbstractModel, opts::IPMOptions)
    # A JuMP-converted model keeps its constraints in one shared MOI
    # evaluator: the linear-constancy probe must not split its rows (the
    # evaluator already handles affine rows in closed form).
    jump = _model_jump_evaluator(m) # the pure-model fast path probe
    n = length(getmin(m))
    xl = Float64.(getmin(m))
    xu = Float64.(getmax(m))
    # Unbounded variables get pseudo-bounds (Ipopt-style bound push): every
    # variable then carries bound-barrier curvature, so the barrier Hessian
    # has no structural null directions.
    x0v = Float64.(getinit(m))
    @inbounds for i in 1:n
        isfinite(xl[i]) || (xl[i] = -1e4 * (1 + abs(x0v[i])))
        isfinite(xu[i]) || (xu[i] = 1e4 * (1 + abs(x0v[i])))
    end
    # Fixed variables (xl == xu): no bound barrier is possible on a
    # zero-width interval, so they are pinned by linear equality rows
    # instead. The mask keeps every barrier/strict-feasibility/bound-step
    # site from treating them as box barriers.
    fixed_bounds = falses(n)
    @inbounds for i in 1:n
        if xl[i] == xu[i]
            fixed_bounds[i] = true
        end
    end
    x0 = Float64.(getinit(m))
    counter = Ref(0)

    # Objective (augmented later with relaxed-constraint penalties).
    obj = getobjective(m)
    objf = obj

    relaxed = _relaxed_set(opts)

    nleqs = Any[]
    nlineqs = Any[]
    nleq_modes = Symbol[]
    nlineq_modes = Symbol[]
    nlineq_barrier = Bool[]
    setcons = _SetCons[]
    relaxed_eqs = Any[]
    relaxed_ineqs = Any[]
    sel = opts.barrier

    # Linear blocks collected as (A, rhs) pairs, converted to sparse at the end.
    lin_eq_parts = Tuple{AbstractMatrix,Vector{Float64}}[]
    lin_ineq_parts = Tuple{AbstractMatrix,Vector{Float64}}[]
    lin_ineq_barrier_parts = Bool[]

    # --- classical equality constraints ---
    for c in getfunctions(geteqconstraints(m))
        cf = c
        flags = _flags(c)
        if !isempty(intersect(flags, relaxed))
            push!(relaxed_eqs, cf)
            continue
        end
        f = getfunction(c)
        if f isa LinearFunction
            A, b = _linear_parts(f)
            push!(lin_eq_parts, (A, _vec(c.rhs) .- b))
            continue
        end
        if opts.linear_constraints && jump === nothing && getdim(c) == 1
            probed = _probe_linear(c, x0)
            if probed !== nothing
                J0, b = probed
                push!(lin_eq_parts, (J0, _vec(c.rhs) .- b))
                continue
            end
        end
        push!(nleqs, cf)
        push!(nleq_modes, _mode(flags, opts))
    end

    # --- classical inequality constraints ---
    for c in getfunctions(getineqconstraints(m))
        cf = c
        flags = _flags(c)
        if !isempty(intersect(flags, relaxed))
            push!(relaxed_ineqs, cf)
            continue
        end
        in_bar = (!opts.slacks) && sel.ineq && isempty(intersect(flags, sel.labels))
        f = getfunction(c)
        if f isa LinearFunction
            A, b = _linear_parts(f)
            push!(lin_ineq_parts, (A, _vec(c.rhs) .- b))
            append!(lin_ineq_barrier_parts, fill(in_bar, size(A, 1)))
            continue
        end
        if opts.linear_constraints && jump === nothing && getdim(c) == 1
            probed = _probe_linear(c, x0)
            if probed !== nothing
                J0, b = probed
                push!(lin_ineq_parts, (J0, _vec(c.rhs) .- b))
                append!(lin_ineq_barrier_parts, fill(in_bar, size(J0, 1)))
                continue
            end
        end
        push!(nlineqs, cf)
        push!(nlineq_modes, _mode(flags, opts))
        push!(nlineq_barrier, in_bar)
    end

    # --- legacy semidefinite constraints ---
    for c in getfunctions(getsdconstraints(m))
        cf = c
        d = getdim(c)
        flags = _flags(c)
        mode = _mode(flags, opts)
        (sel.sd && isempty(intersect(flags, sel.labels))) || continue # sd exclusion: not enforced
        push!(setcons, (cf, PSDCone(d), mode))
    end

    # --- set constraints ---
    for c in getfunctions(getsetconstraints(m))
        flags = _flags(c)
        mode = _mode(flags, opts)
        if !isempty(intersect(flags, relaxed))
            throw(
                ArgumentError(
                    "relaxing set constraints is not supported by IPMAlg " *
                    "(constraint flags: $(collect(flags)))",
                ),
            )
        end
        # sd/barrier exclusion: the constraint is not enforced
        if !(sel.sd) || !isempty(intersect(flags, sel.labels))
            continue
        end
        in_bar = (!opts.slacks) && sel.ineq && isempty(intersect(flags, sel.labels))
        if c isa FunctionInSet && getfunction(c) isa LinearFunction
            pieces = _convert_linear_set(c)
            if pieces !== nothing
                for (kind, A, rhs) in pieces
                    if kind === :eq
                        push!(lin_eq_parts, (A, Vector(rhs)))
                    else
                        push!(lin_ineq_parts, (A, Vector(rhs)))
                        append!(lin_ineq_barrier_parts, fill(in_bar, size(A, 1)))
                    end
                end
                continue
            end
        end
        for entry in _convert_set(c)
            kind = entry[1]
            if kind === :eq
                push!(nleqs, entry[2])
                push!(nleq_modes, mode)
            elseif kind === :ineq
                push!(nlineqs, entry[2])
                push!(nlineq_modes, mode)
                push!(nlineq_barrier, in_bar)
            else # :set
                push!(setcons, (entry[2], entry[3], mode))
            end
        end
    end

    # --- JuMP/native split for mixed models ---
    # Every non-deprecated JuMP feature converts into at most one vector
    # inequality and one vector equality constraint backed by one shared
    # evaluator; native constraints may sit next to them. The evaluator
    # fast path covers the JuMP rows (reordered to the front of each
    # constraint block), the native rows keep the generic AD path.
    _jump_of(f) = _raw_jump_function(f)
    objraw = objf === nothing ? nothing : _jump_of(getfunction(objf))
    obj_jump_eval = objraw isa NonconvexCore.JuMPModelObjective ? objraw.m : nothing
    jump_eval = obj_jump_eval
    ineq_is_jump = Bool[]
    for c in nlineqs
        r = _jump_of(getfunction(c))
        isj = r isa NonconvexCore.JuMPModelIneq
        if isj && jump_eval === nothing
            jump_eval = r.m
        end
        push!(ineq_is_jump, isj && r.m === jump_eval)
    end
    eq_is_jump = Bool[]
    for c in nleqs
        r = _jump_of(getfunction(c))
        isj = r isa NonconvexCore.JuMPModelEq
        if isj && jump_eval === nothing
            jump_eval = r.m
        end
        push!(eq_is_jump, isj && r.m === jump_eval)
    end
    jump_obj = obj_jump_eval === jump_eval && jump_eval !== nothing
    n_jump_ineq = 0
    n_jump_eq = 0
    if jump_eval !== nothing
        # reorder: the JuMP constraints first in each block (with their
        # modes and barrier masks)
        ord_ineq = vcat(findall(ineq_is_jump), findall(.!ineq_is_jump))
        ord_eq = vcat(findall(eq_is_jump), findall(.!eq_is_jump))
        nlineqs = nlineqs[ord_ineq]
        nlineq_modes = nlineq_modes[ord_ineq]
        nlineq_barrier = nlineq_barrier[ord_ineq]
        nleqs = nleqs[ord_eq]
        nleq_modes = nleq_modes[ord_eq]
        n_jump_ineq = sum(
            getdim(c) for (c, b) in zip(nlineqs, ineq_is_jump[ord_ineq]) if b; init=0
        )
        n_jump_eq = sum(getdim(c) for (c, b) in zip(nleqs, eq_is_jump[ord_eq]) if b; init=0)
    end

    # --- assemble sparse linear blocks ---
    # Fixed-variable pins (identity rows) close the equality block: they
    # must come last so cE, the Jacobian rows and the multipliers all agree.
    if any(fixed_bounds)
        for i in findall(fixed_bounds)
            row = spzeros(1, n)
            row[1, i] = 1.0
            push!(lin_eq_parts, (row, [xl[i]]))
        end
    end
    linAeq =
        isempty(lin_eq_parts) ? nothing : sparse(reduce(vcat, [p[1] for p in lin_eq_parts]))
    linbeq = isempty(lin_eq_parts) ? nothing : reduce(vcat, [p[2] for p in lin_eq_parts])
    linAineq = if isempty(lin_ineq_parts)
        nothing
    else
        sparse(reduce(vcat, [p[1] for p in lin_ineq_parts]))
    end
    linbineq =
        isempty(lin_ineq_parts) ? nothing : reduce(vcat, [p[2] for p in lin_ineq_parts])

    return IPMModel(
        n,
        xl,
        xu,
        fixed_bounds,
        x0,
        objf,
        nleqs,
        nlineqs,
        nleq_modes,
        nlineq_modes,
        nlineq_barrier,
        lin_ineq_barrier_parts,
        linAeq,
        linbeq,
        linAineq,
        linbineq,
        setcons,
        relaxed_eqs,
        relaxed_ineqs,
        Float64(opts.relaxed_penalty_rho),
        Ref(false),
        counter,
        jump_eval,
        jump_obj,
        n_jump_ineq,
        n_jump_eq,
        nothing,
        nothing,
        1.0,
        Float64[],
        copy(xl),
        copy(xu),
    )
end

# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

# Augmented objective: user objective plus quadratic penalties for the
# relaxed constraints. NOTE: called inside AD (gradient/Hessian closures), so
# it must not mutate state. The user objective may be domain-limited (e.g.
# -log det on PSD matrices): a violation yields Inf so the line search
# rejects the trial point instead of throwing.
function _aug_objective(m::IPMModel, x::AbstractVector)
    f = try
        if m.jump !== nothing && m.jump_obj
            # evaluator objective value without flattening/unflattening the
            # JuMP variable dictionary on every line-search evaluation
            m.jump.objective_sign *
                NonconvexCore.jump_objective_value(m.jump, x)
        else
            m.obj === nothing ? 0.0 : m.obj(x)::Real
        end
    catch e
        (e isa DomainError || e isa PosDefException || e isa ArgumentError) &&
            return Inf
        rethrow()
    end
    isfinite(f) || return Inf
    for c in m.relaxed_eqs
        v = c(x)
        f += (m.rho / 2) * sum(abs2, v)
    end
    for c in m.relaxed_ineqs
        v = c(x)
        f += (m.rho / 2) * sum(abs2, max.(v, 0.0))
    end
    return m.obj_scale * f
end

_aug_obj_closure(m::IPMModel) = x -> _aug_objective(m, x)

# Lagrangian closure over the *nonlinear* enforced constraints (linear
# constraints have zero Hessians and are excluded).
function _lagrangian_closure(m::IPMModel, lamE::AbstractVector, lamI::AbstractVector)
    # λ layout: [λE_nl; λE_lin; λI_nl; λI_lin]
    return function (x)
        L = _aug_objective(m, x)
        for (k, c) in enumerate(m.nleqs)
            v = c(x)
            L += dot(lamE[k], v)
        end
        for (k, c) in enumerate(m.nlineqs)
            v = c(x)
            L += dot(lamI[k], v)
        end
        return L
    end
end

# A value as a vector (scalars become 1-element vectors).
_vec(v::Number) = [v]
_vec(v) = vec(v)

# Evaluate all enforced nonlinear constraints into preallocated vectors.
function eval_nonlinear_cons!(
    cE::AbstractVector, cI::AbstractVector, m::IPMModel, x::AbstractVector
)
    m.counter[] += length(m.nleqs) + length(m.nlineqs)
    # the JuMP rows come first in the layout and are evaluated in one
    # evaluator pass; the native rows (if any) follow through their
    # per-constraint closures
    nji, nje = m.jump === nothing ? (0, 0) : (m.n_jump_ineq, m.n_jump_eq)
    if nji + nje > 0
        jm = m.jump
        g = zeros(jm.nineq + jm.neq)
        NonconvexCore.jump_constraint_values!(jm, g, x)
        nje > 0 && copyto!(view(cE, 1:nje), view(g, (jm.nineq + 1):(jm.nineq + jm.neq)))
        nji > 0 && copyto!(view(cI, 1:nji), view(g, 1:jm.nineq))
    end
    offset = nje + 1
    for c in m.nleqs[(nje > 0 ? 2 : 1):end]
        v = _vec(c(x))
        d = length(v)
        copyto!(view(cE, offset:(offset + d - 1)), v)
        offset += d
    end
    offset = nji + 1
    for c in m.nlineqs[(nji > 0 ? 2 : 1):end]
        v = _vec(c(x))
        d = length(v)
        copyto!(view(cI, offset:(offset + d - 1)), v)
        offset += d
    end
    return nothing
end

# Values of the linear constraint blocks.
function eval_linear_cons!(cE, cI, m::IPMModel, x::AbstractVector)
    if m.linAeq !== nothing
        m.counter[] += 1
        r = (n_eq_nl(m) + 1):(n_eq_nl(m) + n_eq_lin(m))
        mul!(view(cE, r), m.linAeq, x)
        view(cE, r) .-= m.linbeq
    end
    if m.linAineq !== nothing
        m.counter[] += 1
        r = (n_ineq_nl(m) + 1):(n_ineq_nl(m) + n_ineq_lin(m))
        mul!(view(cI, r), m.linAineq, x)
        view(cI, r) .-= m.linbineq
    end
    return nothing
end
