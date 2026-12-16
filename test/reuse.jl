# One solver for the subproblems that differ only in their data

@testsnippet Reuse begin
  using Tomograms, Random, RegularizedLeastSquares
  using Tomograph: Context, Separable, DataTerm, TomographicProblem, JointDomain, OnPart, Transformed, L1, L2,
                   PositiveProjection, CGNRSpec, KaczmarzSpec, FISTASpec, OptISTASpec, POGMSpec, ADMMSpec,
                   SplitBregmanSpec, DirectSolverSpec, PseudoInverseSpec, OSSARTSpec, Threaded, @separable
  n, m, L = 12, 30, 6
  Random.seed!(5)
  A = rand(m, n)
  b = [k .* rand(m) for k in 1:L]
  eye = [Float64(i == j) for i in 1:n, j in 1:n]
  xdom = ImageDomain(GridGeometry((n,)); axes=(x=GridAxis(1), frame=1:L))
  # the result and the solvers that computed it
  function run(data, spec; xdomain=xdom, executor=Tomograph.Serial(), kwargs...)
    solvers, lk = Base.IdSet{Any}(), ReentrantLock()
    record(i) = (solver, k) -> (lock(() -> push!(solvers, solver), lk); nothing)
    p = TomographicProblem(xdomain, data; storage=Vector{Float64}, kwargs...)
    x = parent(Tomograph.solve(p, spec; executor, callbacks=record))
    x, length(solvers)
  end
  frames(; term=(f -> DataTerm(; A, b=b[f])), kwargs...) = Separable((f, ctx) -> term(f), :frame, L; kwargs...)
end

@testitem "Reuse: a reused solver gives the result of a new one" tags = [:reuse] setup = [Reuse] begin
  l2, l1 = [L2(0.1)], [L1(1e-2)]
  SM, MB = SystemMatrixBasedNormalization(), MeasurementBasedNormalization()
  cases = [(CGNRSpec(; iterations=5), l2), (CGNRSpec(; iterations=5, normalizeReg=MB), l2),
           (KaczmarzSpec(; iterations=3), l2), (KaczmarzSpec(; iterations=3, normalizeReg=SM), [L2(0.1), L1(1e-2)]),
           (KaczmarzSpec(; iterations=3, normalizeReg=MB), l2), (KaczmarzSpec(; iterations=3, shuffleRows=true), l2),
           (KaczmarzSpec(; iterations=3, randomized=true), l2),
           (KaczmarzSpec(; iterations=3, greedy_randomized=true), l2),
           (FISTASpec(; iterations=10, rho=1e-3), l1), (FISTASpec(; iterations=10, rho=1e-3, normalizeReg=MB), l1),
           (OptISTASpec(; iterations=10, rho=1e-3), l1), (POGMSpec(; iterations=10, rho=1e-3, restart=:gradient), l1),
           (ADMMSpec(; iterations=5), l1), (ADMMSpec(; iterations=5, vary_rho=:balance), l1),
           (SplitBregmanSpec(; iterations=3), l1), (DirectSolverSpec(), l2), (PseudoInverseSpec(), l2),
           (OSSARTSpec(; iterations=3), l1)]
  for (spec, penalties) in cases
    (x, nx), (y, ny) = run(frames(), spec; penalties), run(frames(; reuse=false), spec; penalties)
    @test (nx, ny) == (1, L)
    @test x == y
  end
  # a weight per part: the solver holds a scaled copy of the operator
  part(k) = ImageDomain(GridGeometry((k,)); axes=(x=GridAxis(1), frame=1:L))
  parts = JointDomain(a=part(n - 4), b=part(4))
  joint(reuse) = Tomograph.solve(TomographicProblem(parts, frames(; reuse); storage=Vector{Float64},
                                                    penalties=[OnPart(:a, L2(0.1)), OnPart(:b, L2(2.0))]),
                                 KaczmarzSpec(; iterations=3))
  @test map(parent, Tuple(joint(true))) == map(parent, Tuple(joint(false)))
  # from the normal equations, with a basis, constraints, and an initial guess for some frames only
  AHA, B = A' * A, eye[randperm(n), :]
  normal(f) = DataTerm(; AHA, AHb=A' * b[f])
  guess(f) = DataTerm(; A, b=b[f], basis=B, x0=isodd(f) ? fill(0.1f, n) : nothing)
  for (term, spec) in ((normal, CGNRSpec(; iterations=5)), (guess, FISTASpec(; iterations=5, rho=1e-3)),
                       (guess, KaczmarzSpec(; iterations=2)))
    constraints = [PositiveProjection()]
    (x, nx), (y, ny) = run(frames(; term), spec; constraints), run(frames(; term, reuse=false), spec; constraints)
    @test (nx, ny) == (1, L) && x == y
  end
end

@testitem "Reuse: only for identical operators and penalties" tags = [:reuse] setup = [Reuse] begin
  spec = KaczmarzSpec(; iterations=2)
  solvers(term, spec=spec; kwargs...) = last(run(frames(; term), spec; kwargs...))
  cgnr = CGNRSpec(; iterations=2)
  At = permutedims(A)
  @test solvers(f -> DataTerm(A=transpose(At), b=b[f])) == 1      # a new wrapper of the same array
  @test solvers(f -> DataTerm(A=view(A, :, :), b=b[f]), cgnr) == 1
  @test solvers(f -> DataTerm(A=copy(A), b=b[f])) == L            # equal, but another array
  @test solvers(f -> DataTerm(; A, b=b[f], basis=copy(eye))) == L
  @test solvers(f -> DataTerm(A=f <= 2 ? A : transpose(At), b=b[f])) == 2
  @test solvers(f -> DataTerm(A=view(A, 1:(f <= 2 ? 10 : 20), :), b=b[f][1:(f <= 2 ? 10 : 20)]), cgnr) == 2
  # penalties a function builds: equal numbers are identical, a new operator is not
  @test solvers(f -> DataTerm(; A, b=b[f]); penalties=ctx -> [L2(0.1)]) == 1
  fista(penalties) = last(run(frames(), FISTASpec(; iterations=2, rho=1e-3); penalties))
  @test fista(ctx -> [Transformed(eye, L1(0.1))]) == 1
  @test fista(ctx -> [Transformed(copy(eye), L1(0.1))]) == L
end

@testitem "Reuse: operators changed in place" tags = [:reuse] setup = [Reuse] begin
  buffer = similar(A)
  spec = KaczmarzSpec(; iterations=2)
  changed(f) = DataTerm(A=copyto!(buffer, f .* A), b=b[f])
  expected, _ = run(frames(; term=f -> DataTerm(A=f .* A, b=b[f])), spec)
  @test run(frames(; term=changed, reuse=false), spec) == (expected, L)
  macroform = @separable begin
    @separate frame in 1:L reuse = false
    changed(frame)
  end
  @test !macroform.reuse && run(macroform, spec) == (expected, L)
  named = @separable begin
    @separate frame in 1:L => :period reuse = true
    changed(frame)
  end
  @test named.reuse && Tomograph.dataname(named) == :period
end

@testitem "Reuse: nested dimensions" tags = [:reuse] setup = [Reuse] begin
  nested = ImageDomain(GridGeometry((n,)); axes=(x=GridAxis(1), z=1:3, frame=1:L))
  ops = [z .* A for z in 1:3]
  spec = KaczmarzSpec(; iterations=2)
  zouter(; outer=true, inner=true, op=z -> ops[z]) = Separable(:z, 3; reuse=outer) do z, c
    Separable(:frame, L; reuse=inner) do f, c
      DataTerm(A=op(z), b=b[f])
    end
  end
  x, k = run(zouter(), spec; xdomain=nested)
  @test k == 3                                                             # one per slice
  @test run(zouter(outer=false), spec; xdomain=nested) == (x, 3)
  @test run(zouter(inner=false), spec; xdomain=nested) == (x, 3L)
  @test last(run(zouter(op=z -> A), spec; xdomain=nested)) == 1            # one operator for all
  @test last(run(zouter(op=z -> A, outer=false), spec; xdomain=nested)) == 3
  fouter = Separable(:frame, L) do f, c
    Separable((z, c) -> DataTerm(A=ops[z], b=b[f]), :z, 3)
  end
  @test run(fouter, spec; xdomain=nested) == (x, 3L)                       # only the latest is kept
  # in parallel, along either or both
  for dims in (:z, :frame, (:z, :frame))
    y, k = run(zouter(), spec; xdomain=nested, executor=Threaded(; dims))
    @test y == x && 3 <= k <= 3L
  end
end

@testitem "Reuse: one solver per subproblem running at the same time" tags = [:reuse] setup = [Reuse] begin
  using Tomograph: AbstractExecutor, Worker
  import Tomograph: paralleldims, workers
  struct Pool <: AbstractExecutor end
  paralleldims(::Pool) = (:frame,)
  workers(::Pool, ctx::Context) = [Worker(1, ctx), Worker(2, ctx)]
  spec = KaczmarzSpec(; iterations=2, shuffleRows=false)
  x, _ = run(frames(), spec)
  y, k = run(frames(), spec; executor=Pool())
  @test y == x && k <= 2
  ntasks = 3
  scheduler = Tomograph.OhMyThreads.DynamicScheduler(; ntasks)
  y, k = run(frames(), spec; executor=Threaded(; dims=:frame, scheduler))
  @test y == x && k <= ntasks
end

@testitem "Reuse: a backend without reinit!" tags = [:reuse] setup = [Reuse] begin
  import Tomograph: check, init, solve!
  struct PlainSpec <: Tomograph.AbstractLinearSolverSpec end
  inits = Ref(0)
  check(p::TomographicProblem, ::PlainSpec) = nothing
  init(sp::Tomograph.Subproblem, ::PlainSpec; ctx::Context) = (inits[] += 1; sp.term)
  solve!(t::DataTerm; callbacks=nothing) = t.A \ t.b
  x = Tomograph.solve(TomographicProblem(xdom, frames(); storage=Vector{Float64}), PlainSpec())
  @test inits[] == L && parent(x) ≈ reduce(hcat, [A \ b[f] for f in 1:L])
end
