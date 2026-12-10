# Execution: where and when the blocks of a problem run. The driver walks the blocks, the executor
# runs the blocks of the axes it may run in parallel, and the problem solves each leaf.

"""
    AbstractExecutor

Runs the blocks of a problem. An executor implements [`parallelaxes`](@ref) and either
[`foreachjob`](@ref) or, for a pool of workers, [`workers`](@ref) and [`withworker`](@ref).
"""
abstract type AbstractExecutor end

"""
    Worker(id, ctx)

One worker of an executor: its number and the context its blocks are built for.
"""
struct Worker{C<:Context}
  id::Int
  ctx::C
end

"""
    parallelaxes(executor)

The names of the independent axes whose blocks the executor may run in parallel. Naming an axis
vouches that everything built outside the block functions of that axis may be shared by tasks.
"""
parallelaxes(::AbstractExecutor) = ()

"""
    workers(executor, ctx)

The workers of a pool-based executor, each with its own context. Default: one worker with `ctx`.
"""
workers(::AbstractExecutor, ctx::Context) = [Worker(1, ctx)]

"""
    withworker(f, executor, worker)

Prepares the task of `worker` (for example selects its device) and calls `f()`. Default: `f()`.
"""
withworker(f, ::AbstractExecutor, ::Worker) = f()

"""
    foreachjob(f, executor, jobs, ctx)

Calls `f(job, worker)` once for every job. The default runs a pool of [`workers`](@ref): one
worker runs the jobs in order in the calling task; several workers run in their own tasks and take
jobs from a shared channel. The first error stops the remaining jobs and is rethrown.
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
OhMyThreads.jl. Naming an axis vouches that everything
built outside its block functions, such as an operator captured by the block function, may be used
by several tasks at once. `scheduler` is an OhMyThreads scheduler or its name (`:dynamic`,
`:static`, ...); `nothing` uses OhMyThreads' default. All blocks share the context of `solve`. The
first error stops the remaining blocks and is rethrown.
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
[`JointDomain`](@ref) a `NamedTuple` with one per part. `eltype` is the element type of the result:
the default `ComplexF64` suits complex data such as MRI's; real problems such as CT pass `Float32` or
`Float64`. The loops follow the nesting of the blocks: an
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
