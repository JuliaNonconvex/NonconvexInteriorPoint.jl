@testitem "Regression: sparse KKT equality curvature, projected dual, slacked operators" begin
    using NonconvexInteriorPoint, NonconvexCore, LinearAlgebra, JuMP
    const N = NonconvexInteriorPoint

    # explicit evaluation labels dominate the *_all defaults
    opts = IPMOptions(evaluation=N.IPMEvaluationSelection(matrixfree=:mf, trace_all=true))
    @test N._mode(Set([:mf]), opts) == :matrixfree

    # linear PSD set conversion must fall back to the generic set path
    A = [1.0 0.0; 0.0 1.0; 0.0 1.0; 1.0 0.0]
    lf = NonconvexCore.LinearFunction(A, zeros(4))
    c = NonconvexCore.FunctionInSet(lf, NonconvexCore.PSDCone(2))
    @test N._convert_linear_set(c) === nothing

    # projected stationarity at an active lower/upper bound must vanish
    mb = NonconvexCore.Model(x -> x[1])
    addvar!(mb, [0.0], [10.0])
    vmb, _, _ = NonconvexCore.tovecmodel(mb, [1.0])
    ipmb = N.build_ipm_model(vmb, IPMOptions())
    @test N._projected_dual(ipmb, [0.0], [1.0]) <= 1e-8
    @test N._projected_dual(ipmb, [10.0], [-1.0]) <= 1e-8

    # JuMP model with a nonlinear equality and inequality
    function make_jm()
        jm = JuMP.Model()
        @variable(jm, -5.0 <= x[1:2] <= 5.0, start=1.0)
        @objective(jm, Min, x[1]^2 + x[2]^2)
        @constraint(jm, x[1]^2 + x[2] <= 3.0)
        @constraint(jm, x[1] + x[2]^2 == 2.0)
        return NonconvexCore.DictModel(jm)
    end
    dm = make_jm()
    vm, _, _ = NonconvexCore.tovecmodel(dm)
    m = N.build_ipm_model(vm, IPMOptions())
    st = N.IPMState(m, [0.8, 0.9], 0.1)
    st.lamE .= 1.0
    N.assemble_jacobian!(st, m)
    N.assemble_kkt_dense!(st, m, IPMOptions(), 0.0, 1e-8)
    Kd = copy(st.K)
    cache = N._sparse_kkt_cache(m, st)
    Ks = Matrix(N._fill_kkt_sparse!(cache, m, st, IPMOptions(), 0.0, 1e-8))
    @test Kd ≈ Ks atol = 1e-12

    # slacked stationarity must count the equality multipliers only once
    ms = N.build_ipm_model(vm, IPMOptions(slacks=true))
    ss = N.SlackedState(ms, [0.8, 0.9], [0.5], 0.1)
    ss.gf .= 0.0
    ss.lamE .= [1.0]
    ss.lamI .= 0.0
    r = zeros(length(ss.gf))
    N._slacked_stationarity!(r, ms, ss)
    Jsl = N._jump_slacked_jacobian(ms, ss.x) # [slacked I; equality E]
    expected = Jsl' * vcat(ss.lamI, ss.lamE)
    @test r ≈ expected atol = 1e-12

    # slacked matrix-free operator must match the dense condensed system
    N.assemble_slacked_jacobian!(ss, ms)
    N.assemble_slacked_kkt!(ss, ms, IPMOptions(), 0.0, 1e-8)
    op = N.SlackedKKTOp(ms, ss, IPMOptions(), 0.0, 1e-8)
    u = [0.3, -0.2, 0.5, -0.4]
    y = zeros(length(u))
    mul!(y, op, u)
    @test y ≈ ss.K * u atol = 1e-10
end

@testitem "Regression: slacked diagnostics, filter management, restoration and mixed sparse blocks" begin
    using NonconvexInteriorPoint, NonconvexCore, JuMP, SparseArrays, LinearAlgebra
    const N = NonconvexInteriorPoint

    # filter dominance/capacity and sorted insertion
    F = Tuple{Float64,Float64}[]
    N._slacked_filter_add!(F, 1.0, 10.0, 0.999, 1e-8)
    @test length(F) == 1
    # a dominated pair is not inserted
    N._slacked_filter_add!(F, 1.0, 10.0, 0.999, 1e-8)
    @test length(F) == 1
    # an improving pair removes the dominated entry
    N._slacked_filter_add!(F, 0.5, 5.0, 0.999, 1e-8)
    @test length(F) == 1 && F[1][1] == 0.5
    # capacity drops the largest-infeasibility entry and reports it
    dropped = N._slacked_filter_add!(F, 2.0, 1.0, 0.999, 1e-8, 1)
    @test isfinite(dropped) && length(F) == 1 && F[1][1] == 0.5
    @test !N._slacked_filter_acceptable(F, 0.6, 5.1, 0.999, 1e-8)

    # structured result diagnostics and time-limit status on a slacked model
    jm = JuMP.Model()
    @variable(jm, -5.0 <= x[1:2] <= 5.0, start=0.1)
    @objective(jm, Min, (x[1] - 1.0)^2 + (x[2] - 2.0)^2)
    @constraint(jm, x[1] + x[2] >= 2.0)
    dm = DictModel(jm)
    x0 = NonconvexCore.getinit(dm)
    r = optimize(dm, IPMAlg(), x0; options=IPMOptions(slacks=true))
    @test r.status == :converged
    @test r.reason in (:optimal, :acceptable)
    @test hasproperty(r.duals, :equality) && hasproperty(r.duals, :inequality)
    @test hasproperty(r.duals, :lower_bounds) && hasproperty(r.duals, :upper_bounds)
    @test length(r.slacks) == length(r.duals.inequality)
    @test r.residuals.primal_inf <= 1e-6
    @test r.residuals.projected_dual_inf <= 1e-4
    @test r.residuals.complementarity <= 1e-8
    @test r.elapsed >= 0.0
    rt = optimize(dm, IPMAlg(), x0; options=IPMOptions(slacks=true, max_time=0.0))
    @test rt.status == :time_limit && rt.reason == :time_limit
    rr = N.IPMResult([1.0], 2.0, :converged, 3, 4)
    @test rr.status == :converged && rr.reason == :optimal && rr.elapsed == 0.0

    # bound relaxation is restored by the reset helper (no state leaks)
    vm, _, _ = NonconvexCore.tovecmodel(dm, x0)
    opts = IPMOptions(
        slacks=true, adaptive_tau=true, watchdog_shortened_iterations_trigger=2
    )
    m = N.build_ipm_model(vm, opts)
    N._relax_bounds_around!(m, [5.0 - 1e-15, -5.0 + 1e-15], 1e-3)
    @test m.xl != m.xl_orig || m.xu != m.xu_orig
    N._reset_bounds!(m)
    @test m.xl == m.xl_orig && m.xu == m.xu_orig
    N._reset_function_scaling!(m)
    @test m.obj_scale == 1.0 && isempty(m.con_scale)

    # mixed JuMP/native model: the generic sparse slacked blocks must match
    # the dense assembly and stay sparse
    jm2 = JuMP.Model()
    @variable(jm2, -5.0 <= y[1:2] <= 5.0, start=0.5)
    @objective(jm2, Min, y[1]^2 + y[2]^2)
    @constraint(jm2, y[1]^2 + y[2] <= 3.0)
    dm2 = DictModel(jm2)
    add_eq_constraint!(dm2, z -> [z[:y][1] + 2.0 * z[:y][2] - 1.0])
    vm2, _, _ = NonconvexCore.tovecmodel(dm2, NonconvexCore.getinit(dm2))
    m2 = N.build_ipm_model(vm2, IPMOptions(slacks=true))
    st = N.SlackedState(m2, [0.5, 0.5], [0.5], 0.1)
    N.assemble_slacked_jacobian!(st, m2)
    Jgen = N._slacked_jacobian_sparse_any(m2, st.x)
    @test Jgen isa SparseMatrixCSC
    @test Matrix(Jgen) ≈ st.J atol = 1e-12
    Hd = N._assemble_slacked_hessian_dense!(zeros(2, 2), m2, st, IPMOptions(slacks=true))
    Hs = N._slacked_hessian_sparse_generic(m2, st, IPMOptions(slacks=true))
    @test Hs isa SparseMatrixCSC
    @test Matrix(Hs) ≈ Hd atol = 1e-10
end

@testitem "Regression: cached slacked sparse KKT blocks match reference assembly" begin
    using NonconvexInteriorPoint, NonconvexCore, JuMP, SparseArrays, LinearAlgebra
    const N = NonconvexInteriorPoint

    jm = JuMP.Model()
    @variable(jm, -5.0 <= x[1:3] <= 5.0, start=0.5)
    fix(x[3], 0.7; force=true)
    @objective(jm, Min, x[1]^2 + 2.0 * x[2]^2)
    @constraint(jm, x[1]^2 + x[2] <= 3.0)
    @constraint(jm, x[1] + x[2] >= 0.2)
    @constraint(jm, x[1] - x[2] == 0.1)
    dm = DictModel(jm)
    vm, _, _ = NonconvexCore.tovecmodel(dm, NonconvexCore.getinit(dm))
    opts = IPMOptions(slacks=true, function_scaling=false)
    m = N.build_ipm_model(vm, opts)
    x = [0.4, 0.5, 0.7]
    cE = zeros(N.mE(m))
    cI = zeros(N.n_slacked_rows(m))
    N.eval_slacked_cons!(cE, cI, m, x)
    s = [max(-cI[i], 1e-2) for i in eachindex(cI)]
    st = N.SlackedState(m, x, s, 0.1)
    st.lamE .= 0.2
    st.lamI .= 0.3
    N._slacked_eval_residuals!(m, st, opts)

    cache = N._get_slacked_jump_cache!(st, m)
    @test cache !== nothing
    Jc = N._slacked_jacobian_cached!(st, m)
    Jref = N._jump_slacked_jacobian_sparse(m, st.x)
    @test Matrix(Jc) ≈ Matrix(Jref) atol = 1e-12

    Hc = N._slacked_hessian_sparse_generic(m, st, opts)
    jm_ = m.jump
    w = N._jump_slacked_weights(m, st.lamE, st.lamI)
    hv = zeros(length(jm_.hess_rows))
    NonconvexCore.jump_hessian_lagrangian!(jm_, hv, st.x, m.obj_scale, w)
    Hraw = sparse(jm_.hess_rows, jm_.hess_cols, hv, m.n, m.n)
    Href = Hraw + sparse(transpose(Hraw)) - spdiagm(0 => diag(Hraw))
    Href = Href + spdiagm(0 => N._slacked_sigma_x(st, m, opts))
    @test Matrix(Hc) ≈ Matrix(Href) atol = 1e-12

    Kc = N._update_slacked_jump_kkt!(cache, m, st, opts, 1e-10, 1e-12, 0.0)
    Kref = N._slacked_kkt_matrix_lu(Hc, Jc, st, 1e-10, 1e-12, 0.0)
    @test Matrix(Kc) ≈ Matrix(Kref) atol = 1e-12
end
