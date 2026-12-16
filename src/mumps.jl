# Minimal MUMPS C-API backend for symmetric indefinite KKT systems.
# The structure layout mirrors DMUMPS_STRUC_C from MUMPS 5.9 (32-bit MUMPS_INT,
# 64-bit MUMPS_INT8), using the same sequential configuration as Uno's
# MUMPSSolver: SYM=2 (general symmetric), AMD ordering, diagonal scaling,
# null-pivot detection, and inertia queries through INFOG(12)/INFOG(28).

struct _MumpsStruc
    sym::Int32
    par::Int32
    job::Int32
    comm_fortran::Int32
    icntl::NTuple{60,Int32}
    keep::NTuple{500,Int32}
    cntl::NTuple{15,Float64}
    dkeep::NTuple{230,Float64}
    keep8::NTuple{150,Int64}
    n::Int32
    nblk::Int32
    nz_alloc::Int32
    nz::Int32
    nnz::Int64
    irn::Ptr{Int32}
    jcn::Ptr{Int32}
    a::Ptr{Float64}
    nz_loc::Int32
    nnz_loc::Int64
    irn_loc::Ptr{Int32}
    jcn_loc::Ptr{Int32}
    a_loc::Ptr{Float64}
    nelt::Int32
    eltptr::Ptr{Int32}
    eltvar::Ptr{Int32}
    a_elt::Ptr{Float64}
    blkptr::Ptr{Int32}
    blkvar::Ptr{Int32}
    perm_in::Ptr{Int32}
    sym_perm::Ptr{Int32}
    uns_perm::Ptr{Int32}
    colsca::Ptr{Float64}
    rowsca::Ptr{Float64}
    colsca_from_mumps::Int32
    rowsca_from_mumps::Int32
    colsca_loc::Ptr{Float64}
    rowsca_loc::Ptr{Float64}
    rowind::Ptr{Int32}
    colind::Ptr{Int32}
    pivots::Ptr{Float64}
    rhs::Ptr{Float64}
    redrhs::Ptr{Float64}
    rhs_sparse::Ptr{Float64}
    sol_loc::Ptr{Float64}
    rhs_loc::Ptr{Float64}
    rhsintr::Ptr{Float64}
    irhs_sparse::Ptr{Int32}
    irhs_ptr::Ptr{Int32}
    isol_loc::Ptr{Int32}
    irhs_loc::Ptr{Int32}
    glob2loc_rhs::Ptr{Int32}
    glob2loc_sol::Ptr{Int32}
    nrhs::Int32
    lrhs::Int32
    lredrhs::Int32
    nz_rhs::Int32
    lsol_loc::Int32
    nloc_rhs::Int32
    lrhs_loc::Int32
    nsol_loc::Int32
    schur_mloc::Int32
    schur_nloc::Int32
    schur_lld::Int32
    mblock::Int32
    nblock::Int32
    nprow::Int32
    npcol::Int32
    ld_rhsintr::Int32
    info::NTuple{80,Int32}
    infog::NTuple{80,Int32}
    rinfo::NTuple{40,Float64}
    rinfog::NTuple{40,Float64}
    pivnul_list::Ptr{Int32}
    mapping::Ptr{Int32}
    singular_values::Ptr{Float64}
    nb_singular_values::Int32
    size_schur::Int32
    listvar_schur::Ptr{Int32}
    schur::Ptr{Float64}
    wk_user::Ptr{Float64}
    version_number::NTuple{32,UInt8}
    ooc_tmpdir::NTuple{1024,UInt8}
    ooc_prefix::NTuple{256,UInt8}
    write_problem::NTuple{1024,UInt8}
    lwk_user::Int32
    save_dir::NTuple{1024,UInt8}
    save_prefix::NTuple{256,UInt8}
    metis_options::NTuple{40,Int32}
    instance_number::Int32
end

const _MUMPS_FIDX = Dict(name => i for (i, name) in enumerate(fieldnames(_MumpsStruc)))

@inline function _mumps_off(name::Symbol)
    return Base.fieldoffset(_MumpsStruc, _MUMPS_FIDX[name])
end
@inline function _mumps_set!(ptr::Ptr{UInt8}, name::Symbol, val)
    FT = fieldtype(_MumpsStruc, _MUMPS_FIDX[name])
    unsafe_store!(Ptr{FT}(ptr + _mumps_off(name)), convert(FT, val))
    return nothing
end
@inline function _mumps_get(ptr::Ptr{UInt8}, name::Symbol)
    FT = fieldtype(_MumpsStruc, _MUMPS_FIDX[name])
    return unsafe_load(Ptr{FT}(ptr + _mumps_off(name)))
end

mutable struct _MumpsWorkspace
    buf::Vector{UInt8}
    n::Int
    nnz::Int
    irn::Vector{Int32}
    jcn::Vector{Int32}
    a::Vector{Float64}
    rhs::Vector{Float64}
    initialized::Bool
    analyzed::Bool
    aborted_singular::Bool
    prev_primal_reg::Float64
end

function _MumpsWorkspace(n::Int, irn::Vector{Int32}, jcn::Vector{Int32})
    nnz = length(irn)
    ws = _MumpsWorkspace(
        zeros(UInt8, sizeof(_MumpsStruc)), n, nnz, irn, jcn,
        zeros(Float64, nnz), zeros(Float64, n), false, false, false, 0.0,
    )
    finalizer(_mumps_finalize!, ws)
    return ws
end

function _mumps_call!(ws::_MumpsWorkspace)
    ptr = Ptr{UInt8}(pointer(ws.buf))
    GC.@preserve ws begin
        ccall(
            (:dmumps_c, MUMPS_seq_jll.libdmumps), Cvoid, (Ptr{UInt8},), ptr
        )
    end
    return ptr
end

function _mumps_finalize!(ws::_MumpsWorkspace)
    ws.initialized || return
    ws.initialized = false
    try
        ptr = Ptr{UInt8}(pointer(ws.buf))
        _mumps_set!(ptr, :job, Int32(-2))
        _mumps_call!(ws)
    catch
    end
    return
end

function _mumps_initialize!(ws::_MumpsWorkspace)
    ws.initialized && return ws
    fill!(ws.buf, 0x00)
    ptr = Ptr{UInt8}(pointer(ws.buf))
    GC.@preserve ws begin
        _mumps_set!(ptr, :sym, Int32(2)) # general symmetric
        _mumps_set!(ptr, :par, Int32(1))
        _mumps_set!(ptr, :job, Int32(-1))
        _mumps_set!(ptr, :comm_fortran, Int32(0))
        _mumps_call!(ws)

        icntl = collect(_mumps_get(ptr, :icntl))
        icntl[1] = -1   # error stream off
        icntl[2] = -1   # diagnostics off
        icntl[3] = -1   # global info off
        icntl[4] = 0    # message level off
        icntl[6] = 0    # no column permutation (Uno: permuting_scaling=0)
        icntl[7] = 0    # AMD pivot order
        icntl[8] = 1    # diagonal scaling during factorization
        icntl[10] = 0   # MUMPS iterative refinement off (solver refines)
        icntl[13] = 1   # root-node parallelism
        icntl[14] = 35  # initial workspace increase percentage
        icntl[24] = 1   # detect null pivot rows
        _mumps_set!(ptr, :icntl, Tuple(icntl))

        cntl = collect(_mumps_get(ptr, :cntl))
        cntl[1] = 1e-6  # relative numerical pivoting threshold
        _mumps_set!(ptr, :cntl, Tuple(cntl))

        _mumps_set!(ptr, :n, Int32(ws.n))
        _mumps_set!(ptr, :nnz, Int64(ws.nnz))
        _mumps_set!(ptr, :nz, Int32(ws.nnz))
        _mumps_set!(ptr, :irn, pointer(ws.irn))
        _mumps_set!(ptr, :jcn, pointer(ws.jcn))
        _mumps_set!(ptr, :a, pointer(ws.a))
        _mumps_set!(ptr, :rhs, pointer(ws.rhs))

        _mumps_set!(ptr, :job, Int32(1)) # symbolic analysis
        _mumps_call!(ws)
    end
    ws.initialized = true
    ws.analyzed = true
    info1 = Int(collect(_mumps_get(Ptr{UInt8}(pointer(ws.buf)), :info))[1])
    info1 >= 0 || throw(ErrorException("MUMPS symbolic analysis failed (info=$info1)"))
    # recompute scaling before numerical factorizations
    ptr = Ptr{UInt8}(pointer(ws.buf))
    icntl = collect(_mumps_get(ptr, :icntl))
    icntl[8] = 8
    _mumps_set!(ptr, :icntl, Tuple(icntl))
    return ws
end

function _mumps_factorize!(ws::_MumpsWorkspace)
    ws.analyzed || _mumps_initialize!(ws)
    ptr = Ptr{UInt8}(pointer(ws.buf))
    tries = 0
    while true
        _mumps_set!(ptr, :a, pointer(ws.a))
        _mumps_set!(ptr, :irn, pointer(ws.irn))
        _mumps_set!(ptr, :jcn, pointer(ws.jcn))
        _mumps_set!(ptr, :job, Int32(2))
        _mumps_call!(ws)
        info1 = Int(collect(_mumps_get(ptr, :info))[1])
        if info1 == -8 || info1 == -9
            tries += 1
            tries <= 12 || return :error
            icntl = collect(_mumps_get(ptr, :icntl))
            icntl[14] = min(icntl[14] * 2, 10000)
            _mumps_set!(ptr, :icntl, Tuple(icntl))
            continue
        elseif info1 == -10
            ws.aborted_singular = true
            return :singular
        elseif info1 < 0
            ws.aborted_singular = false
            return :error
        else
            ws.aborted_singular = false
            return :ok
        end
    end
end

function _mumps_inertia(ws::_MumpsWorkspace)
    if ws.aborted_singular
        return (0, 0, ws.n)
    end
    ptr = Ptr{UInt8}(pointer(ws.buf))
    infog = collect(_mumps_get(ptr, :infog))
    neg = Int(infog[12])
    zero = Int(infog[28])
    pos = ws.n - neg - zero
    return (pos, neg, zero)
end

function _mumps_solve!(ws::_MumpsWorkspace, rhs::AbstractVector, sol::AbstractVector)
    length(rhs) == ws.n && length(sol) == ws.n || return false
    copyto!(ws.rhs, rhs)
    ptr = Ptr{UInt8}(pointer(ws.buf))
    _mumps_set!(ptr, :rhs, pointer(ws.rhs))
    _mumps_set!(ptr, :nrhs, Int32(1))
    _mumps_set!(ptr, :lrhs, Int32(ws.n))
    _mumps_set!(ptr, :job, Int32(3))
    _mumps_call!(ws)
    info1 = Int(collect(_mumps_get(ptr, :info))[1])
    info1 < 0 && return false
    copyto!(sol, ws.rhs)
    return true
end

function _mumps_set_pivtol!(ws::_MumpsWorkspace, pivtol::Float64)
    ptr = Ptr{UInt8}(pointer(ws.buf))
    cntl = collect(_mumps_get(ptr, :cntl))
    cntl[1] = pivtol
    _mumps_set!(ptr, :cntl, Tuple(cntl))
    return nothing
end

# One-shot symmetric lower-triangle solve used by sparse dual initialization.
function _mumps_solve_lower_coo(
    n::Int, irn::Vector{Int32}, jcn::Vector{Int32},
    vals::Vector{Float64}, rhs::Vector{Float64},
)
    ws = _MumpsWorkspace(n, irn, jcn)
    try
        _mumps_initialize!(ws)
        ws.a .= vals
        status = _mumps_factorize!(ws)
        status === :ok || return nothing
        sol = zeros(Float64, n)
        _mumps_solve!(ws, rhs, sol) || return nothing
        all(isfinite, sol) || return nothing
        return sol
    finally
        _mumps_finalize!(ws)
    end
end
