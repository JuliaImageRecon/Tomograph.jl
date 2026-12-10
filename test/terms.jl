@testsnippet Shaped begin
  using Tomograms, RegularizedLeastSquares, Random
  using Tomograph: Context, Separable, DataTerm, LinearInverseProblem, JointDomain, OnPart, Transformed, L1, L2, TV,
                   L21, Nuclear, LLR, PlugAndPlay, Projection, FISTASpec, ADMMSpec, KaczmarzSpec
  ctx = Context(Vector{Float64})
  # a subproblem's unknown of 6 x 5 x 4 (x, y, time); an identity operator, so that the solvers only denoise
  nx, ny, nt = 6, 5, 4
  n = nx * ny * nt
  A = [i == j ? 1.0 : 0.0 for i in 1:n, j in 1:n]
  b = rand(n)
  xdom = ImageDomain(GridGeometry((nx, ny)); axes=(x=GridAxis(1), y=GridAxis(2), time=1:nt))
  function compare(term, reg; spec=FISTASpec(; iterations=10), xdomain=xdom, subproblems=DataTerm(A=A, b=b),
                   solver=FISTA(A; reg, iterations=10), data=b)
    Random.seed!(5)
    x = vec(parent(Tomograph.solve(LinearInverseProblem(xdomain, subproblems; penalties=[term]), spec; ctx,
                                   eltype=Float64)))
    Random.seed!(5)
    isapprox(x, solve!(solver, data); rtol=1e-8)
  end
end

@testitem "Shaped terms: shapes and dimensions from the domain" tags = [:terms] setup = [Shaped] begin
  @test compare(TV(1e-2), TVRegularization(1e-2; shape=(nx, ny, nt), dims=[1, 2, 3]))
  @test compare(TV(1e-2; dims=(:x, :y), iterationsTV=5),
                TVRegularization(1e-2; shape=(nx, ny, nt), dims=[1, 2], iterationsTV=5))
  @test compare(TV(1e-2; dims=:time), TVRegularization(1e-2; shape=(nx, ny, nt), dims=3))
  @test compare(L21(1e-2; dims=:time), L21Regularization(1e-2; slices=nt))
  @test compare(Nuclear(1e-2; dims=:time), NuclearRegularization(1e-2; svtShape=(nx * ny, nt)))
  @test compare(LLR(1e-2; block=(x=2, y=2), randshift=false),
                LLRRegularization(1e-2; shape=(nx, ny), blockSize=(2, 2), randshift=false))
  denoise(x) = 0.5 .* x
  @test compare(PlugAndPlay(0.5, denoise; input_transform=RegularizedLeastSquares.IdentityTransform),
                PlugAndPlayRegularization(0.5; model=denoise, shape=[nx, ny, nt],
                                          input_transform=RegularizedLeastSquares.IdentityTransform))
end

@testitem "Shaped terms: the shape of a subproblem" tags = [:terms] setup = [Shaped] begin
  # subproblems along time: each subproblem's unknown is x, y
  m = nx * ny
  Ab = A[1:m, 1:m]
  subproblems = Separable(:time, nt) do t, c
    DataTerm(A=Ab, b=b[(t-1)*m+1:t*m])
  end
  img = Tomograph.solve(LinearInverseProblem(xdom, subproblems; penalties=[TV(1e-2)]), FISTASpec(; iterations=10);
                        ctx, eltype=Float64)
  x = solve!(FISTA(Ab; reg=TVRegularization(1e-2; shape=(nx, ny), dims=[1, 2]), iterations=10), b[2m+1:3m])
  @test vec(parent(img)[:, :, 3]) ≈ x
  # time is no dimension of a subproblem's unknown any more
  @test_throws "time is not a dimension" Tomograph.solve(LinearInverseProblem(xdom, subproblems;
                                                         penalties=[TV(1e-2; dims=:time)]), FISTASpec(); ctx)
end

@testitem "Shaped terms: on a part, and what is refused" tags = [:terms] setup = [Shaped] begin
  # on one part of a joint domain: the part's shape
  bg = ImageDomain(GridGeometry((3,)))
  joint = JointDomain(image=xdom, background=bg)
  G = [A zeros(n, 3); zeros(3, n) [i == j ? 1.0 : 0.0 for i in 1:3, j in 1:3]]
  u = [b; rand(3)]
  mask = [trues(n); falses(3)]
  # RegularizedLeastSquares' TV fails on the view that MaskedRegularization passes (TVParams builds its
  # gradient operator for the type of the view), also when called directly
  @test_broken compare(OnPart(:image, TV(1e-2; dims=(:x, :y))),
                MaskedRegularization(TVRegularization(1e-2; shape=(nx, ny, nt), dims=[1, 2]), mask);
                xdomain=joint, subproblems=DataTerm(A=G, b=u),
                solver=FISTA(G; reg=MaskedRegularization(TVRegularization(1e-2; shape=(nx, ny, nt), dims=[1, 2]), mask),
                             iterations=10), data=u)
  solveit(q; xdomain=xdom, term=DataTerm(A=A, b=b), spec=FISTASpec()) =
    Tomograph.solve(LinearInverseProblem(xdomain, term; penalties=[q]), spec; ctx, eltype=Float64)
  @test_throws "restrict it to one part with OnPart" solveit(TV(1.0); xdomain=joint, term=DataTerm(A=G, b=u))
  @test_throws "must be the last dimensions" solveit(Nuclear(1.0; dims=:x))
  @test_throws "must be the first dimensions" solveit(LLR(1.0; block=(y=2,)))
  @test_throws "give the domain of its transform" solveit(Transformed(A, TV(1.0)))
  @test_throws "give the domain of its transform" solveit(Transformed(A, TV(1.0)); spec=ADMMSpec())
  # Kaczmarz takes one of them besides L2
  @test solveit(TV(1e-3); spec=KaczmarzSpec(; iterations=2)) isa Tomogram
end

@testitem "Shaped terms: a projection by a function" tags = [:terms] setup = [Shaped] begin
  using Tomograph: PositiveProjection
  clamp01(x) = clamp.(x, 0, 1)
  p = LinearInverseProblem(xdom, DataTerm(A=A, b=3 .* b); constraints=[Projection(clamp01)])
  @test all(v -> 0 <= v <= 1, parent(Tomograph.solve(p, FISTASpec(; iterations=5); ctx, eltype=Float64)))
end

@testitem "Shaped terms: of a transform with its domain" tags = [:terms] setup = [Shaped] begin
  using Tomograph: PositiveProjection
  # a transform that reorders the unknown to (time, x, y), and a domain that names its dimensions
  struct Reordered <: Tomograms.AbstractDomain end
  Tomograms.dims(::Reordered) = (:time, :x, :y)
  Base.size(::Reordered) = (nt, nx, ny)
  perm = vec(permutedims(reshape(1:n, nx, ny, nt), (3, 1, 2)))
  P = [perm[i] == j ? 1.0 : 0.0 for i in 1:n, j in 1:n]
  reg = TransformedRegularization(TVRegularization(1e-2; shape=(nt, nx, ny), dims=1), P)
  @test compare(Transformed(P, TV(1e-2; dims=:time); domain=Reordered()), reg)
  @test compare(Transformed(P, Nuclear(1e-2; dims=(:x, :y)); domain=Reordered()),
                TransformedRegularization(NuclearRegularization(1e-2; svtShape=(nt, nx * ny)), P))
  @test_throws DimensionMismatch Transformed(P[1:10, :], TV(1.0); domain=Reordered())
  @test_throws "takes a penalty" Transformed(P, PositiveProjection())
end
