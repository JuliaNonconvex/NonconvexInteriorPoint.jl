module NonconvexInteriorPoint

using Reexport
@reexport using NonconvexCore
using NonconvexCore:
    AbstractOptimizer,
    AbstractModel,
    AbstractResult,
    AbstractSet,
    AbstractFunction,
    FunctionInSet,
    PSDCone,
    getobjective,
    geteqconstraints,
    getineqconstraints,
    getsdconstraints,
    getsetconstraints,
    getmin,
    getmax,
    getinit,
    getdim,
    getfunction,
    getfunctions,
    LinearFunction,
    value_gradient,
    value_jacobian,
    value_hessian,
    set_violation,
    components,
    ConstraintCapabilities,
    solver_capabilities,
    VecModel
import NonconvexCore: Workspace, optimize!
using LinearAlgebra
using SparseArrays
using LDLFactorizations: LDLFactorizations
using MUMPS_seq_jll
using OpenBLAS32_jll
using Random
using Zygote: Zygote
using Krylov: Krylov
using DifferentiationInterface: DifferentiationInterface
using ADTypes: ADTypes

const DI = DifferentiationInterface

export IPMAlg,
    IPMOptions,
    IPMResult,
    IPMEvaluationSelection,
    BarrierSelection,
    FirstOrderInnerAlg,
    FirstOrderInnerOptions

include("options.jl")
include("result.jl")
include("mumps.jl")
include("ad.jl")
include("model.jl")
include("barrier.jl")
include("trace_estimation.jl")
include("kkt.jl")
include("jump.jl")
include("line_search.jl")
include("inner_first_order.jl")
include("slacked.jl")
include("workspace.jl")

function __init__()
    # MUMPS calls LP64 BLAS/LAPACK symbols; Julia's default OpenBLAS is ILP64.
    try
        BLAS.lbt_forward(OpenBLAS32_jll.libopenblas)
    catch
    end
end

end # module
