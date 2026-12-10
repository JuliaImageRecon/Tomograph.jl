@testsnippet Executors begin
  using Tomograms
  using Tomograph: Context, Separable, DataTerm, LinearInverseProblem, L1, L2, CGNRSpec, AbstractExecutor,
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
  solveit(subproblems, ex) = Tomograph.solve(LinearInverseProblem(xdomain, subproblems; penalties=[L2(1e-9)]),
                                        CGNRSpec(; iterations=5); ctx, eltype=Float64, executor=ex)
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
  p = LinearInverseProblem(xdomain, subproblems; penalties=[L1(1.0)])
  @test_throws "use FISTASpec" Tomograph.solve(p, CGNRSpec(); ctx, eltype=Float64)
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
