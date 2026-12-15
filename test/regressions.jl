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
