# Execution: where and when the blocks of a problem run. The driver walks the blocks, the executor
# runs the blocks of the axes it may run in parallel, and the problem solves each leaf.

"""
    AbstractExecutor

Decides where and when the blocks of a problem run. An executor implements
[`parallelaxes`](@ref) and either [`foreachjob`](@ref), or [`workers`](@ref) for the default pool
of workers (and [`withworker`](@ref) if a worker's task needs preparing).
"""
abstract type AbstractExecutor end

"""
    Worker(id, ctx)

One worker of an executor: a number, free for the executor to use (for example to pick a device),
and the [`Context`](@ref) that the blocks it solves are built for.
"""
struct Worker{C<:Context}
  id::Int
  ctx::C
end

"""
    parallelaxes(executor)

The names of the independent axes whose blocks the executor may run in parallel, as a tuple of
`Symbol`s. They are the names in the unknown (the `z` of `:z => :slice`). Only name an axis if
everything the block functions of that axis use without building it themselves (a captured
operator, a buffer) is safe to use from several tasks at once. [`solve`](@ref) throws if the
problem has no blocks along a named axis.
"""
parallelaxes(::AbstractExecutor) = ()

"""
    workers(executor, ctx)

The workers of the default [`foreachjob`](@ref), each with the context its blocks are built for.
Called for every parallel axis that is reached, also nested inside a worker of an outer parallel
axis, with the context of that level (`solve`'s or the outer worker's). Default: one worker with
`ctx`.
"""
workers(::AbstractExecutor, ctx::Context) = [Worker(1, ctx)]

"""
    withworker(f, executor, worker)

Prepares the task of `worker`, for example selects its device, and calls `f()` exactly once in
that task. Default: `f()`.
"""
withworker(f, ::AbstractExecutor, ::Worker) = f()

"""
    foreachjob(f, executor, jobs, ctx)

Runs the blocks of one parallel axis. `jobs` are the block numbers `1:n` of the axis, `ctx` the
context of the level (`solve`'s, or the worker's of an outer parallel axis). The executor must call
`f(job, worker)` exactly once for every job, in any order and on any task, and return only when
all jobs are done. `f` builds the block, solves it and writes its solution; with a further parallel
axis inside, `f` calls `foreachjob` again. If a job throws, no new jobs may start and the error
must propagate.

The default runs a pool of [`workers`](@ref): with one worker it runs the jobs in order in the
calling task; with several, each worker runs in its own task (prepared by [`withworker`](@ref)) and
takes jobs from a shared channel. After the first error no new jobs start, and the error of the
first failed task is rethrown.
"""
function foreachjob(f, ex::AbstractExecutor, jobs, ctx::Context)
  ws = workers(ex, ctx)
  if length(ws) == 1
    w = only(ws)
    withworker(ex, w) do
      for job in jobs
        f(job, w)
      end
    end
    return nothing
  end
  ch = Channel{eltype(jobs)}(length(jobs))
  foreach(job -> put!(ch, job), jobs)
  close(ch)
  failed = Threads.Atomic{Bool}(false)
  try
    @sync for w in ws
      Threads.@spawn try
        withworker(ex, w) do
          for job in ch
            failed[] && break
            f(job, w)
          end
        end
      catch
        failed[] = true
        rethrow()
      end
    end
  catch err
    throwfirst(err)
  end
  nothing
end

# rethrows the error of the first failed task, not the composite of all tasks
function throwfirst(err)
  while true
    if err isa CompositeException && !isempty(err.exceptions)
      err = first(err.exceptions)
    elseif err isa TaskFailedException
      err = err.task.exception
    else
      throw(err)
    end
  end
end

"""
    Serial()

Runs all blocks one after another in the calling task.
"""
struct Serial <: AbstractExecutor end

"""
    Threaded(; over, scheduler=nothing)

Runs the blocks of the axes `over` (a name or a tuple of names) in parallel tasks with
OhMyThreads.jl, on the threads Julia was started with (`julia --threads=N`). See
[`parallelaxes`](@ref) for what naming an axis requires. `scheduler` is an OhMyThreads scheduler or
its name (`:dynamic`, `:static`, ...); `nothing` uses OhMyThreads' default. All blocks share the
context of `solve`. The first error stops the remaining blocks and is rethrown.
"""
struct Threaded{S} <: AbstractExecutor
  over::Tuple{Vararg{Symbol}}
  scheduler::S
  function Threaded(over::Tuple{Vararg{Symbol}}, scheduler::S) where {S}
    isempty(over) && throw(ArgumentError("Threaded needs the axes to run in parallel: Threaded(over = :z)"))
    new{S}(over, scheduler)
  end
end
Threaded(; over, scheduler=nothing) = Threaded(over isa Symbol ? (over,) : Tuple(over), scheduler)
parallelaxes(ex::Threaded) = ex.over
function foreachjob(f, ex::Threaded, jobs, ctx::Context)
  # all tasks share the context; the flag skips the remaining jobs after the first error
  w = Worker(1, ctx)
  failed = Threads.Atomic{Bool}(false)
  run(job) =
    failed[] || try
      f(job, w)
    catch
      failed[] = true
      rethrow()
    end
  try
    if ex.scheduler === nothing
      OhMyThreads.tforeach(run, jobs)
    else
      OhMyThreads.tforeach(run, jobs; scheduler=ex.scheduler)
    end
  catch err
    throwfirst(err)
  end
  nothing
end

# --- The driver ---------------------------------------------------------------------------------

"""
    Tomograph.allocate(T, domain)

The array the solution on `domain` (a part of the unknown) is written to: a `Tomogram` for an
`ImageDomain`, a zero `Array` of `size(domain)` for other domains. A modality may add a method for its
own domain; the result must have an array in the domain's memory order as its `parent`.
"""
allocate(::Type{T}, d::ImageDomain) where {T} = similar(Array{T}, d)
allocate(::Type{T}, d::AbstractDomain) where {T} = zeros(T, size(d))

"""
    solve(problem, spec; ctx, eltype=ComplexF64, executor=Serial(), callbacks=nothing)

Solves the problem with the solver of `spec`, block by block. Returns the solution on the domain of
the unknown (a `Tomogram` for an `ImageDomain`, see [`Tomograph.allocate`](@ref)), or for a
[`JointDomain`](@ref) a `NamedTuple` with one per part. Before any block is built, the backend
checks that its solver accepts the problem ([`check`](@ref)).

`ctx` is the [`Context`](@ref) the blocks are built for, for example `Context(Vector{Float32})`;
block functions receive it, or the context of the worker that runs them. `eltype` is the element type of the result:
the default `ComplexF64` suits complex data such as MRI's; real problems such as CT pass `Float32` or
`Float64`. A complex solution can't be written into a real result. The loops follow the nesting of the blocks: an
outer block is built once for all of its inner blocks. The `executor` runs the blocks of the axes
it names in parallel ([`parallelaxes`](@ref)); the others run in order.

`callbacks` is a function that gives the callbacks of the solver backend for one block: Tomograph
calls `callbacks(i)` with the index of the block, such as `(z = 3,)`, before it solves the block,
in the task that solves it, and passes the result to the solver (for RegularizedLeastSquares a
callback or a vector of callbacks `(solver, iteration) -> ...`). With a parallel executor, the
function may run in several tasks at once.
"""
function solve(p::AbstractInverseProblem, spec; ctx::Context, eltype::Type=ComplexF64,
               executor::AbstractExecutor=Serial(), callbacks=nothing)
  check(p, spec)
  out = map(d -> allocate(eltype, d), partsof(p.xdomain))
  run!(out, p, spec, p.blocks, NamedTuple(), ctx, executor, callbacks)
  p.xdomain isa JointDomain ? out : out[1]
end

function run!(out, p, spec, b::Blocks, i::NamedTuple, ctx::Context, ex::AbstractExecutor, cbs)
  haskey(i, xname(b)) && throw(ArgumentError("block $i: the blocks are split along $(xname(b)) twice"))
  checkaxis(p.xdomain, xname(b), blocklength(b))
  next(k, c) = run!(out, p, spec, block(b.blocks, k, c), merge(i, NamedTuple{(xname(b),)}((k,))), c, ex, cbs)
  if xname(b) in parallelaxes(ex)
    foreachjob((k, w) -> next(k, w.ctx), ex, 1:blocklength(b), ctx)
  else
    for k in 1:blocklength(b)
      next(k, ctx)
    end
  end
  out
end

function run!(out, p, spec, leaf, i::NamedTuple, ctx::Context, ex::AbstractExecutor, cbs)
  for a in parallelaxes(ex)
    haskey(i, a) ||
      throw(ArgumentError("the executor runs the blocks along $a in parallel, but the problem has no blocks along $a"))
  end
  solveleaf!(out, p, spec, leaf, i, ctx, cbs)
end

# writes the flat solution of one block into the result of a part: the axes not in i, in domain order
function writeblock!(img, xdomain, i::NamedTuple, x::AbstractVector)
  names = Tomograms.dims(xdomain)
  idx = map(n -> haskey(i, n) ? i[n] : Colon(), names)
  v = view(parent(img), idx...)
  length(v) == length(x) ||
    throw(DimensionMismatch("block $i: the solution has $(length(x)) values, the domain $(length(v))"))
  copyto!(v, reshape(x, size(v)))
  img
end
