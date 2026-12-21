# NonconvexInteriorPoint.jl

Release notes for each version of the package.

## v0.1.0

### Added

- Initial release of `NonconvexInteriorPoint.jl`: a native interior-point
  method (`IPMAlg`) for smooth, generally nonconvex nonlinear programs in the
  Nonconvex ecosystem.
  - Primal barrier IPM with box bounds, inequalities, equalities, and set
    constraints via a barrier-oracle protocol; the barrier gradients are
    assembled from adjoints only (no Jacobians for inequalities or sets).
  - Ipopt-style slacked formulation through `slacks = true`, and
    per-constraint barrier selection through `BarrierSelection` (labels,
    scalar barrier types `:log`/`:inv`/`:quad`, semidefinite barrier types
    `:logdet`/`:inverse`/`:inverse_square`).
  - Hybrid constraint-set support: classical inequalities/equalities can be
    mixed with NonconvexCore set constraints, including `SetProduct` bundles
    and legacy semidefinite constraint blocks, in both unslacked and slacked
    modes.
  - A pre-barrier feasibility stage (`feasibility_max_iter`) that restores
    strict feasibility for infeasible starts before the barrier iterations,
    with smooth $C^1$/quadratic extensions as a fallback.
  - Native linear constraints with cached constant Jacobians and an explicit
    sparse LDL/MUMPS backend for the slacked KKT system.
  - Regularized (inertia-corrected) KKT systems solved densely or
    matrix-free with Krylov methods.
  - Per-constraint evaluation strategies selected via NonconvexCore labels
    (`IPMEvaluationSelection`): dense, matrix-free, and trace-estimated.
  - Randomized log-determinant estimation (stochastic Lanczos quadrature,
    Chebyshev, Hutch++, rational, Taylor, trace integration, low-rank) with
    reverse rules requiring only linear solves, implemented in
    NonconvexSemidefinite.
  - A built-in first-order inner optimizer (`FirstOrderInnerAlg`,
    `FirstOrderInnerOptions`) using projected L-BFGS with Armijo
    backtracking on the extended barrier objective, suitable for models
    exposing only first-order derivatives, plus an optional inner-optimizer
    hook (`IPMOptions(inner=alg)`) for any NonconvexCore solver.
  - Label-based constraint relaxation and bound relaxation.
  - Semidefinite barrier oracles through the optional NonconvexSemidefinite
    dependency.

### Changed and fixed

- Primal-barrier defaults use an initial barrier parameter of `1.0` and
  guard the barrier-update path; the unslacked path uses a larger initial
  parameter and skip/capped feasibility-stage behavior for mild violations.
- Slacked-path filter line search, centrality scaling, bound-dual
  initialization, and MUMPS scaling aligned with the Ipopt/MadNLP/Uno
  lineage; unslacked restoration and extended-barrier gradients fixed.
- Derivative/evaluation paths propagate user-function errors instead of
  masking them, and the first-order IPM path reuses buffers and cache state
  to reduce overhead.
