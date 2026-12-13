@testsnippet Executors begin
  using Tomograms
  using Tomograph: Context, Separable, DataTerm, TomographicProblem, L1, L2, CGNRSpec, AbstractExecutor,
                   Serial, Worker
  import Tomograph: paralleldims, workers, withworker
  # an executor with two workers in their own tasks, which records what it ran
  struct TwoWorkers <: AbstractExecutor
    dimensions::Tuple{Vararg{Symbol}}
    prepared::Vector{Int}
  end
  TwoWorkers(dimensions...) = TwoWorkers(dimensions, Int[])
  paralleldims(ex::TwoWorkers) = ex.dimensions
  workers(::TwoWorkers, ctx::Context) = [Worker(1, ctx), Worker(2, ctx)]
  withworker(f, ex::TwoWorkers, w::Worker) = (push!(ex.prepared, w.id); f())
  g = GridGeometry((2, 2))
  xdomain = ImageDomain(g; axes=(x=GridAxis(1), y=GridAxis(2), frame=1:6))
  ctx = Context(Vector{Float64})
  A = [i == j ? 1.0 : 0.0 for i in 1:4, j in 1:4]
  frames(; fail=0) = Separable(:frame, 6) do f, c
    f == fail && error("subproblem $f fails")
    DataTerm(A=A, b=fill(Float64(f), 4))
  end
  solveit(subproblems, ex) =
    Tomograph.solve(TomographicProblem(xdomain, subproblems; storage=Vector{Float64}, penalties=[L2(1e-9)]),
                    CGNRSpec(; iterations=5); executor=ex)
end

@testitem "Execution: a pool of workers gives the serial result" tags = [:execution] setup = [Executors] begin
  serial = solveit(frames(), Serial())
  ex = TwoWorkers(:frame)
  pooled = solveit(frames(), ex)
  # each value of frame f is f
  @test parent(serial) ≈ parent(pooled) ≈ [f for x in 1:2, y in 1:2, f in 1:6]
  # every worker is prepared once
  @test sort(ex.prepared) == [1, 2]
end

@testitem "Execution: the subproblems get the context of their worker" tags = [:execution] setup = [Executors] begin
  seen = Channel{Type}(6)
  subproblems = Separable(:frame, 6) do f, c
    put!(seen, Tomograph.storage(c))
    DataTerm(A=A, b=fill(Float64(f), 4))
  end
  struct OwnStorage <: AbstractExecutor end
  paralleldims(::OwnStorage) = (:frame,)
  workers(::OwnStorage, ctx::Context) = [Worker(1, Context(Vector{Float64})), Worker(2, Context(Vector{Float64}))]
  solveit(subproblems, OwnStorage())
  close(seen)
  @test all(==(Vector{Float64}), collect(seen))
end

@testitem "Execution: the first error stops the solve and is rethrown" tags = [:execution] setup = [Executors] begin
  @test_throws "subproblem 3 fails" solveit(frames(fail=3), TwoWorkers(:frame))
  @test_throws "subproblem 3 fails" solveit(frames(fail=3), Serial())
end

@testitem "Execution: a problem must separate along parallel dimensions" tags = [:execution] setup = [Executors] begin
  @test_throws "does not separate along z" solveit(frames(), TwoWorkers(:z))
end

@testitem "Execution: the spec is checked before any subproblem is built" tags = [:execution] setup = [Executors] begin
  calls = Ref(0)
  subproblems = Separable(:frame, 6) do f, c
    calls[] += 1
    DataTerm(A=A, b=fill(Float64(f), 4))
  end
  p = TomographicProblem(xdomain, subproblems; storage=Vector{Float64}, penalties=[L1(1.0)])
  @test_throws "use FISTASpec" Tomograph.solve(p, CGNRSpec())
  @test calls[] == 0
end

@testitem "Execution: Threaded gives the serial result" tags = [:execution] setup = [Executors] begin
  using Tomograph: Threaded
  using Tomograph.OhMyThreads: DynamicScheduler
  serial = solveit(frames(), Serial())
  @test parent(solveit(frames(), Threaded(dims=:frame))) ≈ parent(serial)
  @test parent(solveit(frames(), Threaded(dims=(:frame,), scheduler=:static))) ≈ parent(serial)
  @test parent(solveit(frames(), Threaded(dims=:frame, scheduler=DynamicScheduler(; ntasks=2)))) ≈ parent(serial)
end

@testitem "Execution: Threaded rethrows the first error, needs dimensions" tags = [:execution] setup = [Executors] begin
  using Tomograph: Threaded
  @test_throws "subproblem 3 fails" solveit(frames(fail=3), Threaded(dims=:frame))
  @test_throws "needs the dimensions" Threaded(dims=())
  @test_throws "does not separate along z" solveit(frames(), Threaded(dims=:z))
end

@testitem "Execution: the result has the element type of the context" tags = [:execution] setup = [Executors] begin
  using Tomograph: Threaded
  typed(T) = Separable(:frame, 6) do f, c
    DataTerm(A=T.(A), b=fill(T(f), 4))
  end
  solvein(T, subproblems, ex) =
    Tomograph.solve(TomographicProblem(xdomain, subproblems; storage=Vector{T}, penalties=[L2(1e-9)]),
                    CGNRSpec(; iterations=5); executor=ex)
  for T in (Float32, Float64, ComplexF32, ComplexF64), ex in (Serial(), Threaded(dims=:frame), TwoWorkers(:frame))
    @test eltype(solvein(T, typed(T), ex)) == T
  end
  @test eltype(Context(Vector{ComplexF32})) == ComplexF32
  # a narrower solution is written into a wider result; a wider one is an error
  @test eltype(solvein(Float64, typed(Float32), Serial())) == Float64
  @test_throws "subproblem (frame = 1,): the solution has element type ComplexF64, but the storage of the problem " *
               "has Float64" solvein(Float64, typed(ComplexF64), Serial())
  @test_throws "a Context needs a storage type with an element type" Context(Vector)
end

@testitem "Execution: the storage of a problem" tags = [:execution] setup = [Executors] begin
  using Tomograph: storage
  # built data terms give the storage; a given storage must match them
  built = Separable(:frame, DataTerm(A=Float32.(A), b=ones(Float32, 4)), 6)
  @test storage(TomographicProblem(xdomain, built).context) == Vector{Float32}
  @test eltype(Tomograph.solve(TomographicProblem(xdomain, built), CGNRSpec())) == Float32
  @test storage(TomographicProblem(xdomain, built; storage=Vector{Float32}).context) == Vector{Float32}
  @test_throws "storage Vector{Float64}, but the data of the first subproblem are Vector{Float32}" TomographicProblem(
    xdomain, built; storage=Vector{Float64})
  # a term with only AHb gives its storage
  normal = Separable(:frame, DataTerm(AHA=Float32.(A), AHb=ones(Float32, 4)), 6)
  @test storage(TomographicProblem(xdomain, normal).context) == Vector{Float32}
  # generated data terms need it, also below a built level
  @test_throws "the subproblems are generated by a function: give the storage" TomographicProblem(xdomain, frames())
  nesteddomain = ImageDomain(g; axes=(x=GridAxis(1), y=GridAxis(2), repetition=1:2, frame=1:3))
  generated = Separable(:frame, 3) do f, c
    DataTerm(A=A, b=ones(4))
  end
  nested = Separable(:repetition, [generated, generated])
  @test_throws "the subproblems are generated by a function: give the storage" TomographicProblem(nesteddomain,
                                                                                                   nested)
  @test storage(TomographicProblem(nesteddomain, nested; storage=Vector{Float64}).context) == Vector{Float64}
end

@testitem "Execution: terms built by a function, per subproblem and for its context" tags = [:execution] setup = [Executors] begin
  using Tomograph: Threaded, Transformed, FISTASpec, PositiveProjection
  # a transform with a buffer, which must not be shared by parallel subproblems
  struct Buffered
    buffer::Vector{Float64}
  end
  Base.size(::Buffered, d) = 4
  Base.size(::Buffered) = (4, 4)
  Base.eltype(::Buffered) = Float64
  Base.:*(W::Buffered, x::AbstractVector) = (W.buffer .= x; copy(W.buffer))
  Base.adjoint(W::Buffered) = W
  calls = Threads.Atomic{Int}(0)
  built = Channel{Buffered}(16)
  function penalties(c)
    @test c isa Context
    Threads.atomic_add!(calls, 1)
    W = Buffered(zeros(4))
    put!(built, W)
    [Transformed(W, L1(1e-3))]
  end
  p = TomographicProblem(xdomain, frames(); storage=Vector{Float64}, penalties, constraints=c -> [PositiveProjection()])
  # building the problem checks the terms once
  @test calls[] == 1
  @test occursin("(built per subproblem)", repr(MIME("text/plain"), p))
  spec = FISTASpec(; iterations=5)
  serial = Tomograph.solve(p, spec)
  @test calls[] == 7
  threaded = Tomograph.solve(p, spec; executor=Threaded(dims=:frame))
  @test calls[] == 13
  @test parent(threaded) ≈ parent(serial)
  # each subproblem got its own transform
  close(built)
  @test length(unique(objectid, collect(built))) == 13
end

@testitem "Execution: terms built by a function get the context of the worker" tags = [:execution] setup = [Executors] begin
  struct Float32Workers <: AbstractExecutor end
  paralleldims(::Float32Workers) = (:frame,)
  workers(::Float32Workers, ctx::Context) = [Worker(1, Context(Vector{Float32})), Worker(2, Context(Vector{Float32}))]
  seen = Channel{Type}(16)
  penalties(c) = (put!(seen, Tomograph.storage(c)); [L2(1e-9)])
  p = TomographicProblem(xdomain, frames(); storage=Vector{Float64}, penalties)
  Tomograph.solve(p, CGNRSpec(; iterations=5); executor=Float32Workers())
  close(seen)
  # the problem's context to check them, then the workers' contexts
  @test collect(seen) == [Vector{Float64}; fill(Vector{Float32}, 6)]
end

@testitem "Execution: terms built by a function must keep their kinds" tags = [:execution] setup = [Executors] begin
  using Tomograph: PositiveProjection, RealProjection, FISTASpec
  n = Ref(0)
  changing(c) = (n[] += 1; n[] == 1 ? [L2(1e-9)] : [L1(1e-9)])
  p = TomographicProblem(xdomain, frames(); storage=Vector{Float64}, penalties=changing)
  @test_throws "the function of the penalties gave L1, but for the problem L2" Tomograph.solve(p, FISTASpec())
  # the result is a list of terms, and its terms are checked like given ones
  @test_throws "penalties are a list of terms" TomographicProblem(xdomain, frames(); storage=Vector{Float64},
                                                                  penalties=c -> L2(1.0))
  @test_throws "is not a constraint" TomographicProblem(xdomain, frames(); storage=Vector{Float64},
                                                        constraints=c -> [L2(1.0)])
  # the solver is checked against the terms built for the problem
  @test_throws "use FISTASpec" TomographicProblem(xdomain, frames(); storage=Vector{Float64}, penalties=c -> [L1(1.0)]) |>
                               p -> Tomograph.solve(p, CGNRSpec())
end
