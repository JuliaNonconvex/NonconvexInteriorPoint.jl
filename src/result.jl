"""
    IPMResult

Result returned by `optimize` with [`IPMAlg`](@ref).

## Fields

- `minimizer`: the best primal solution found,
- `minimum`: the objective value at `minimizer`,
- `status`: `Symbol` summarizing the outcome — `:converged`, `:max_iter`,
  `:time_limit` or `:diverged`,
- `fcalls`: number of objective/constraint evaluations performed,
- `iterations`: number of interior-point iterations run,
- `duals`: structured constraint multipliers (`NamedTuple`),
- `slacks`: explicit slack variables (empty for the primal-barrier path),
- `residuals`: structured final residuals (`primal_inf`, `dual_inf`,
  `projected_dual_inf`, `complementarity`, `barrier_mu`, ...),
- `reason`: detailed termination reason (`:optimal`, `:acceptable`,
  `:time_limit`, `:restoration_failed`, `:max_iter`, `:diverged`, ...),
- `barrier_mu`: final barrier parameter,
- `elapsed`: wall-clock solve time in seconds (0 for direct internal calls).
"""
struct IPMResult{TM1,TM2,TD,TS,TR} <: AbstractResult
    minimizer::TM1
    minimum::TM2
    status::Symbol
    fcalls::Int
    iterations::Int
    duals::TD
    slacks::TS
    residuals::TR
    reason::Symbol
    barrier_mu::Float64
    elapsed::Float64
end

# Backwards-compatible 5-field constructor.
function IPMResult(
    minimizer::TM1, minimum::TM2, status::Symbol, fcalls::Int, iterations::Int
) where {TM1,TM2}
    return IPMResult(
        minimizer,
        minimum,
        status,
        fcalls,
        iterations,
        nothing,
        Float64[],
        nothing,
        status == :converged ? :optimal : status,
        NaN,
        0.0,
    )
end
