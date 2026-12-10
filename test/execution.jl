@testsnippet Executors begin
  using Tomograms
  using Tomograph: Context, Blocks, DataTerm, LinearInverseProblem, Penalty, L1, L2, CGNRSpec, AbstractExecutor,
                   Serial, Worker
  import Tomograph: parallelaxes, workers, withworker
  # an executor with two workers in their own tasks, which records what it ran
  struct TwoWorkers <: AbstractExecutor
    axes::Tuple{Vararg{Symbol}}
    prepared::Vector{Int}
  end
  TwoWorkers(axes...) = TwoWorkers(axes, Int[])
  parallelaxes(ex::TwoWorkers) = ex.axes
  workers(::TwoWorkers, ctx::Context) = [Worker(1, ctx), Worker(2, ctx)]
  withworker(f, ex::TwoWorkers, w::Worker) = (push!(ex.prepared, w.id); f())
  g = GridGeometry((2, 2))
  xdomain = ImageDomain(g; axes=(x=GridAxis(1), y=GridAxis(2), frame=1:6))
  ctx = Context(Vector{Float64})
  A = [i == j ? 1.0 : 0.0 for i in 1:4, j in 1:4]
  frames(; fail=0) = Blocks(:frame, 6) do f, c
    f == fail && error("block $f fails")
    DataTerm(A=A, b=fill(Float64(f), 4))
  end
  solveit(blocks, ex) = Tomograph.solve(LinearInverseProblem(xdomain, blocks; penalties=[Penalty(L2(1e-9))]),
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

@testitem "Execution: the blocks get the context of their worker" tags = [:execution] setup = [Executors] begin
  seen = Channel{Type}(6)
  blocks = Blocks(:frame, 6) do f, c
    put!(seen, Tomograph.storage(c))
    DataTerm(A=A, b=fill(Float64(f), 4))
  end
  struct OwnStorage <: AbstractExecutor end
  parallelaxes(::OwnStorage) = (:frame,)
  workers(::OwnStorage, ctx::Context) = [Worker(1, Context(Vector{Float64})), Worker(2, Context(Vector{Float64}))]
  solveit(blocks, OwnStorage())
  close(seen)
  @test all(==(Vector{Float64}), collect(seen))
end

@testitem "Execution: the first error stops the solve and is rethrown" tags = [:execution] setup = [Executors] begin
  @test_throws "block 3 fails" solveit(frames(fail=3), TwoWorkers(:frame))
  @test_throws "block 3 fails" solveit(frames(fail=3), Serial())
end

@testitem "Execution: a parallel axis must be an axis of the blocks" tags = [:execution] setup = [Executors] begin
  @test_throws "no blocks along z" solveit(frames(), TwoWorkers(:z))
end

@testitem "Execution: the spec is checked before any block is built" tags = [:execution] setup = [Executors] begin
  built = Ref(0)
  blocks = Blocks(:frame, 6) do f, c
    built[] += 1
    DataTerm(A=A, b=fill(Float64(f), 4))
  end
  p = LinearInverseProblem(xdomain, blocks; penalties=[Penalty(L1(1.0))])
  @test_throws "use FISTASpec" Tomograph.solve(p, CGNRSpec(); ctx, eltype=Float64)
  @test built[] == 0
end

@testitem "Execution: Threaded gives the serial result" tags = [:execution] setup = [Executors] begin
  using Tomograph: Threaded
  using Tomograph.OhMyThreads: DynamicScheduler
  serial = solveit(frames(), Serial())
  @test parent(solveit(frames(), Threaded(over=:frame))) ≈ parent(serial)
  @test parent(solveit(frames(), Threaded(over=(:frame,), scheduler=:static))) ≈ parent(serial)
  @test parent(solveit(frames(), Threaded(over=:frame, scheduler=DynamicScheduler(; ntasks=2)))) ≈ parent(serial)
end

@testitem "Execution: Threaded rethrows the first error and needs axes" tags = [:execution] setup = [Executors] begin
  using Tomograph: Threaded
  @test_throws "block 3 fails" solveit(frames(fail=3), Threaded(over=:frame))
  @test_throws "needs the axes" Threaded(over=())
  @test_throws "no blocks along z" solveit(frames(), Threaded(over=:z))
end
