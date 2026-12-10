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
