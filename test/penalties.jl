@testitem "L1 of a transform with FISTA" tags = [:penalties] begin
  using Tomograms, RegularizedLeastSquares, Random
  using Tomograph: Context, DataTerm, LinearInverseProblem, Penalty, L1, L2, PositiveProjection, CGNRSpec,
                   KaczmarzSpec, FISTASpec
  n = 16
  W = [(k == 1 ? sqrt(1 / n) : sqrt(2 / n)) * cos(pi * (2j - 1) * (k - 1) / (2n)) for k in 1:n, j in 1:n]  # DCT
  A, b = rand(10, n), rand(10)
  xdom = ImageDomain(GridGeometry((n,)))
  ctx = Context(Vector{Float64})
  prob = LinearInverseProblem(xdom, DataTerm(A=A, b=b); penalties=[Penalty(L1(1e-2); transform=W)])
  # FISTA takes its step size from a power iteration with a random start: the same seed gives the
  # same step, so the solutions agree up to rounding
  Random.seed!(1)
  img = Tomograph.solve(prob, FISTASpec(; iterations=100); ctx, eltype=Float64)
  Random.seed!(1)
  x = solve!(FISTA(A; reg=TransformedRegularization(L1Regularization(1e-2), W), iterations=100), b)
  @test vec(parent(img)) ≈ x rtol = 1e-10
  # from the normal equations alone
  normal = LinearInverseProblem(xdom, DataTerm(AHA=A' * A, AHb=A' * b); penalties=[Penalty(L1(1e-2); transform=W)])
  Random.seed!(1)
  @test parent(Tomograph.solve(normal, FISTASpec(; iterations=100); ctx, eltype=Float64)) ≈ parent(img) rtol = 1e-10
  # with a projection
  pos = LinearInverseProblem(xdom, DataTerm(A=A, b=b); penalties=[Penalty(L1(1e-2))], constraints=[PositiveProjection()])
  @test all(>=(0), parent(Tomograph.solve(pos, FISTASpec(); ctx, eltype=Float64)))
  # what the solvers refuse
  @test_throws ArgumentError Tomograph.solve(prob, CGNRSpec(); ctx, eltype=Float64)
  @test_throws ArgumentError Tomograph.solve(LinearInverseProblem(xdom, DataTerm(A=A, b=b);
                                                                  penalties=[Penalty(L2(1e-2); transform=W)]),
                                             KaczmarzSpec(); ctx, eltype=Float64)
  @test_throws ArgumentError Tomograph.solve(LinearInverseProblem(xdom, DataTerm(A=A, b=b);
                                                                  penalties=[Penalty(L1(1e-2)), Penalty(L2(1e-2))]),
                                             FISTASpec(); ctx, eltype=Float64)
end

@testitem "Kaczmarz with L2 and one other penalty" tags = [:penalties] begin
  using Tomograms, RegularizedLeastSquares
  using Tomograph: Context, DataTerm, LinearInverseProblem, Penalty, L1, L2, PositiveProjection, CGNRSpec,
                   KaczmarzSpec, FISTASpec
  n = 16
  A, b = rand(30, n), rand(30)
  xdom = ImageDomain(GridGeometry((n,)))
  ctx = Context(Vector{Float64})
  solveit(spec; kwargs...) = Tomograph.solve(LinearInverseProblem(xdom, DataTerm(A=A, b=b); kwargs...), spec; ctx,
                                             eltype=Float64)
  # the same terms as RegularizedLeastSquares' Kaczmarz directly
  img = solveit(KaczmarzSpec(; iterations=20); penalties=[Penalty(L2(1e-2)), Penalty(L1(1e-3))],
                constraints=[PositiveProjection()])
  x = solve!(Kaczmarz(A; reg=[L2Regularization(1e-2), L1Regularization(1e-3), PositiveRegularization()],
                      iterations=20), b)
  @test vec(parent(img)) ≈ x
  # also without an L2 penalty, and with the other penalty as a term of the backend
  img = solveit(KaczmarzSpec(; iterations=20); penalties=[L1Regularization(1e-3)])
  @test vec(parent(img)) ≈ solve!(Kaczmarz(A; reg=[L1Regularization(1e-3)], iterations=20), b)
  # what the constructors refuse or would misread, refused before any block
  W = rand(n, n)
  @test_throws "allows 1 penalties besides plain L2" solveit(KaczmarzSpec();
                                                               penalties=[Penalty(L1(1.0)), Penalty(L1(2.0))])
  @test_throws "without a transform" solveit(KaczmarzSpec(); penalties=[Penalty(L2(1.0); transform=W)])
  @test_throws "without a transform" solveit(CGNRSpec(); penalties=[L2Regularization(1.0)])
  @test_throws "use FISTASpec" solveit(CGNRSpec(); penalties=[Penalty(L1(1.0))])
  @test_throws "allows 1 penalties" solveit(FISTASpec(); penalties=[Penalty(L2(1.0)), Penalty(L1(1.0))])
  @test_throws "not a projection" solveit(FISTASpec(); constraints=[L1Regularization(1.0)])
  # a backend projection among the penalties counts as a projection
  @test solveit(FISTASpec(; iterations=5); penalties=[Penalty(L1(1e-3)), PositiveRegularization()]) isa Tomogram
end

@testitem "CGNR takes only the real and the positive projection" tags = [:penalties] begin
  using Tomograms, RegularizedLeastSquares
  using Tomograph: Context, DataTerm, LinearInverseProblem, Projection, PositiveProjection, CGNRSpec, FISTASpec
  A, b = rand(20, 8), rand(20)
  xdom = ImageDomain(GridGeometry((8,)))
  ctx = Context(Vector{Float64})
  clamp01(x) = clamp.(x, 0, 1)
  p = LinearInverseProblem(xdom, DataTerm(A=A, b=b); constraints=[Projection(clamp01)])
  @test_throws "takes only RealProjection and PositiveProjection" Tomograph.solve(p, CGNRSpec(); ctx, eltype=Float64)
  @test Tomograph.solve(p, FISTASpec(; iterations=3); ctx, eltype=Float64) isa Tomogram
  q = LinearInverseProblem(xdom, DataTerm(A=A, b=b); constraints=[PositiveRegularization()])
  @test Tomograph.solve(q, CGNRSpec(); ctx, eltype=Float64) isa Tomogram
end
