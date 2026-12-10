@testsnippet Solvers begin
  using Tomograms, RegularizedLeastSquares, Random
  using Tomograph: Context, DataTerm, LinearInverseProblem, Penalty, L1, L2, PositiveProjection, CGNRSpec,
                   KaczmarzSpec, FISTASpec, OptISTASpec, POGMSpec, ADMMSpec, SplitBregmanSpec, DirectSolverSpec,
                   PseudoInverseSpec, OSSARTSpec
  n = 16
  A, b = rand(40, n), rand(40)
  W = [(k == 1 ? sqrt(1 / n) : sqrt(2 / n)) * cos(pi * (2j - 1) * (k - 1) / (2n)) for k in 1:n, j in 1:n]  # DCT
  xdom = ImageDomain(GridGeometry((n,)))
  ctx = Context(Vector{Float64})
  # solves with Tomograph and with RegularizedLeastSquares directly, from the same seed
  function compare(spec, solver; term=DataTerm(A=A, b=b), data=b, penalties=(), constraints=(), image=identity)
    Random.seed!(3)
    x = vec(parent(Tomograph.solve(LinearInverseProblem(xdom, term; penalties, constraints), spec; ctx,
                                   eltype=Float64)))
    Random.seed!(3)
    y = image(solve!(solver, data))
    isapprox(x, y; rtol=1e-8)
  end
end

@testitem "Solvers: every option reaches the solver" tags = [:solvers] setup = [Solvers] begin
  @test compare(CGNRSpec(; iterations=7, relTol=1e-3), CGNR(A; reg=L2Regularization(0.1), iterations=7, relTol=1e-3);
                penalties=[Penalty(L2(0.1))])
  @test compare(KaczmarzSpec(; iterations=5, shuffleRows=true, seed=7),
                Kaczmarz(A; reg=[L2Regularization(0.1), L1Regularization(1e-3)], iterations=5, shuffleRows=true,
                         seed=7); penalties=[Penalty(L2(0.1)), Penalty(L1(1e-3))])
  @test compare(FISTASpec(; iterations=20, rho=0.01, restart=:gradient),
                FISTA(A; reg=TransformedRegularization(L1Regularization(1e-3), W), iterations=20, rho=0.01,
                      restart=:gradient); penalties=[Penalty(L1(1e-3); transform=W)])
  @test compare(OptISTASpec(; iterations=20), OptISTA(A; reg=L1Regularization(1e-3), iterations=20);
                penalties=[Penalty(L1(1e-3))])
  @test compare(POGMSpec(; iterations=20, sigma_fac=0.5), POGM(A; reg=L1Regularization(1e-3), iterations=20,
                                                              sigma_fac=0.5); penalties=[Penalty(L1(1e-3))])
  @test compare(DirectSolverSpec(), DirectSolver(A; reg=[L2Regularization(0.1)]); penalties=[Penalty(L2(0.1))])
  @test compare(PseudoInverseSpec(), PseudoInverse(A; reg=[L2Regularization(0.1)]); penalties=[Penalty(L2(0.1))])
  @test compare(OSSARTSpec(; iterations=5, relaxation=0.5), OSSART(A; iterations=5, relaxation=0.5))
  rows = RegularizedLeastSquares.LinearOperatorCollection.RowBlockOp(A, 4)
  @test compare(OSSARTSpec(; iterations=5), OSSART(A; blocks=rows, iterations=5); term=DataTerm(A=rows, b=b))
end

@testitem "Solvers: ADMM and SplitBregman split off transforms" tags = [:solvers] setup = [Solvers] begin
  G = rand(n - 1, n)                  # not orthogonal
  eye = RegularizedLeastSquares.opEye(Float64, n; S=Vector{Float64})
  @test compare(ADMMSpec(; iterations=10, rho=0.5),
                ADMM(A; reg=[L1Regularization(1e-3), L2Regularization(1e-2)], regTrafo=[G, eye], iterations=10,
                     rho=0.5); penalties=[Penalty(L1(1e-3); transform=G), Penalty(L2(1e-2))])
  @test compare(SplitBregmanSpec(; iterations=5),
                SplitBregman(A; reg=[L1Regularization(1e-3), PositiveRegularization()], regTrafo=[G], iterations=5);
                penalties=[Penalty(L1(1e-3); transform=G)], constraints=[PositiveProjection()])
  # from the normal equations
  @test compare(ADMMSpec(), ADMM(nothing; AHA=A' * A, reg=[L1Regularization(1e-3)], regTrafo=[G]);
                term=DataTerm(AHA=A' * A, AHb=A' * b), data=A' * b, penalties=[Penalty(L1(1e-3); transform=G)])
  # with a basis that is not orthogonal: the transform acts on the image B c
  B = rand(n, n)
  @test compare(ADMMSpec(), ADMM(A * B; reg=[L1Regularization(1e-3)], regTrafo=[G * B]);
                term=DataTerm(A=A * B, b=b, basis=B), penalties=[Penalty(L1(1e-3); transform=G)], image=c -> B * c)
end

@testitem "Solvers: what the specs check" tags = [:solvers] setup = [Solvers] begin
  solveit(spec; term=DataTerm(A=A, b=b), kwargs...) =
    Tomograph.solve(LinearInverseProblem(xdom, term; kwargs...), spec; ctx, eltype=Float64)
  @test solveit(ADMMSpec(); penalties=[Penalty(L1(1e-3)), Penalty(L1(1e-3); transform=W), Penalty(L2(1.0))]) isa
        Tomogram
  @test_throws "allows 1 penalties" solveit(OSSARTSpec(); penalties=[Penalty(L1(1.0)), Penalty(L2(1.0))])
  @test_throws "as a matrix" solveit(DirectSolverSpec(); term=DataTerm(A=RegularizedLeastSquares.opEye(Float64, n),
                                                                      b=b[1:n]))
  @test_throws "needs the forward operator" solveit(OSSARTSpec(); term=DataTerm(AHA=A' * A, AHb=A' * b))
  # DirectSolver without an L2 penalty, with a projection
  @test all(>=(0), parent(solveit(DirectSolverSpec(); constraints=[PositiveProjection()])))
end

@testitem "Solvers: initial guess and callbacks" tags = [:solvers] setup = [Solvers] begin
  using Tomograph: Blocks
  # x0 in the data term reaches the solver
  x0 = rand(n)
  @test compare(KaczmarzSpec(; iterations=1), Kaczmarz(A; iterations=1); term=DataTerm(A=A, b=b, x0=x0)) == false
  Random.seed!(3)
  x = vec(parent(Tomograph.solve(LinearInverseProblem(xdom, DataTerm(A=A, b=b, x0=x0)), KaczmarzSpec(; iterations=1);
                                 ctx, eltype=Float64)))
  @test x ≈ solve!(Kaczmarz(A; iterations=1), b; x0)
  @test_throws "x0 has 3 values" DataTerm(A=A, b=b, x0=rand(3))
  # a callback per block, made for its index
  xdom2 = ImageDomain(GridGeometry((n,)); axes=(x=GridAxis(1), frame=1:3))
  blocks = Blocks(:frame, 3) do f, c
    DataTerm(A=A, b=f .* b)
  end
  made = Dict{Any,StoreConvergenceCallback}()
  lk = ReentrantLock()
  factory(i) = lock(() -> (made[i] = StoreConvergenceCallback()), lk)
  Tomograph.solve(LinearInverseProblem(xdom2, blocks), CGNRSpec(; iterations=4); ctx, eltype=Float64,
                  callbacks=factory)
  @test sort(collect(keys(made)); by=i -> i.frame) == [(frame=1,), (frame=2,), (frame=3,)]
  @test all(cb -> length(cb.convMeas[:residual]) == 5, values(made))
end
