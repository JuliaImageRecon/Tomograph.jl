# Execution: where and when the subproblems of a problem run. The driver walks the subproblems, the
# executor runs those of the dimensions it may run in parallel, and the problem solves each data term.

"""
    AbstractExecutor

Decides where and when the subproblems of a problem run. An executor implements
[`paralleldims`](@ref) and either [`foreachsubproblem`](@ref), or [`workers`](@ref) for the default pool
of workers (and [`withworker`](@ref) if a worker's task needs preparing).
"""
abstract type AbstractExecutor end

"""
    Worker(id, ctx)

One worker of an executor: a number, free for the executor to use (for example to pick a device),
and the [`Context`](@ref) that the subproblems it solves are built for.
"""
struct Worker{C<:Context}
  id::Int
  ctx::C
end

"""
    paralleldims(executor)

The names of the dimensions whose subproblems the executor may run in parallel, as a tuple of
`Symbol`s. They are the names in the unknown (the `z` of `:z => :slice`). Only name a dimension if
everything the functions of its [`Separable`](@ref) use without building it themselves (a captured
operator, a buffer), and every object in the penalties and constraints given as a list (see
[`TomographicProblem`](@ref)), is safe to use from several tasks at once. [`solve`](@ref) throws if the
problem does not separate along a named dimension.
"""
paralleldims(::AbstractExecutor) = ()

"""
    workers(executor, ctx)

The workers of the default [`foreachsubproblem`](@ref), each with the context its subproblems are
built for. Called for every parallel dimension that is reached, also nested inside a worker of an
outer parallel dimension, with the context of that level (the problem's or the outer worker's).
Default: one worker with `ctx`.
"""
workers(::AbstractExecutor, ctx::Context) = [Worker(1, ctx)]

"""
    withworker(f, executor, worker)

Prepares the task of `worker`, for example selects its device, and calls `f()` exactly once in
that task. Default: `f()`.
"""
withworker(f, ::AbstractExecutor, ::Worker) = f()

"""
    foreachsubproblem(f, executor, ks, ctx)

Runs the subproblems of one parallel dimension. `ks` are their numbers `1:n`, `ctx` the context of
the level (the problem's, or the worker's of an outer parallel dimension). The executor must call
`f(k, worker)` exactly once for every `k`, in any order and on any task, and return only when all
are done. `f` builds the subproblem, solves it and writes its solution; with a further parallel
dimension inside, `f` calls `foreachsubproblem` again. If a call throws, no new ones may start and
the error must propagate.

The default runs a pool of [`workers`](@ref): with one worker it runs the subproblems in order in
the calling task; with several, each worker runs in its own task (prepared by [`withworker`](@ref))
and takes subproblem numbers from a shared channel. After the first error no new subproblems start,
and the error of the first failed task is rethrown.
"""
function foreachsubproblem(f, ex::AbstractExecutor, ks, ctx::Context)
  ws = workers(ex, ctx)
  if length(ws) == 1
    w = only(ws)
    withworker(ex, w) do
      for k in ks
        f(k, w)
      end
    end
    return nothing
  end
  ch = Channel{eltype(ks)}(length(ks))
  foreach(k -> put!(ch, k), ks)
  close(ch)
  failed = Threads.Atomic{Bool}(false)
  try
    @sync for w in ws
      Threads.@spawn try
        withworker(ex, w) do
          for k in ch
            failed[] && break
            f(k, w)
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

Runs all subproblems one after another in the calling task.
"""
struct Serial <: AbstractExecutor end

"""
    Threaded(; dims, scheduler=:dynamic)

Runs the subproblems of the dimensions `dims` (a name or a tuple of names) in parallel tasks with
OhMyThreads.jl, on the threads Julia was started with (`julia --threads=N`). See
[`paralleldims`](@ref) for what naming a dimension requires. `scheduler` is an OhMyThreads scheduler or
its name (`:dynamic`, `:static`, `:greedy`, ...), by default OhMyThreads' default. All subproblems share
the context of the problem. The first error stops the remaining subproblems and is rethrown.
"""
struct Threaded{S} <: AbstractExecutor
  dims::Tuple{Vararg{Symbol}}
  scheduler::S
  function Threaded(dims::Tuple{Vararg{Symbol}}, scheduler::S) where {S}
    isempty(dims) && throw(ArgumentError("Threaded needs the dimensions to run in parallel: Threaded(dims = :z)"))
    new{S}(dims, scheduler)
  end
end
Threaded(; dims, scheduler=:dynamic) = Threaded(dims isa Symbol ? (dims,) : Tuple(dims), scheduler)
paralleldims(ex::Threaded) = ex.dims
function foreachsubproblem(f, ex::Threaded, ks, ctx::Context)
  # all tasks share the context; the flag skips the remaining subproblems after the first error
  w = Worker(1, ctx)
  failed = Threads.Atomic{Bool}(false)
  run(k) =
    failed[] || try
      f(k, w)
    catch
      failed[] = true
      rethrow()
    end
  try
    OhMyThreads.tforeach(run, ks; scheduler=ex.scheduler)
  catch err
    throwfirst(err)
  end
  nothing
end

# --- The driver ---------------------------------------------------------------------------------

"""
    Tomograph.allocate(T, domain)

The array the solution on `domain` (a part of the unknown) is written to: a `Tomogram` for an
`ImageDomain`, a zero `Array` of `size(domain)` for other domains. `T` is the element type of the
problem's context, see [`solve`](@ref). A modality may add a method for its
own domain; the result must have an array in the domain's memory order as its `parent`.
"""
allocate(::Type{T}, d::ImageDomain) where {T} = similar(Array{T}, d)
allocate(::Type{T}, d::AbstractDomain) where {T} = zeros(T, size(d))

"""
    solve(problem, spec; executor=Serial(), callbacks=nothing)

Solves the problem with the solver of `spec`, subproblem by subproblem. Returns the solution on the domain of
the unknown (a `Tomogram` for an `ImageDomain`, see [`Tomograph.allocate`](@ref)), or for a
[`JointDomain`](@ref) a `NamedTuple` with one per part. Before any subproblem is built, the backend
checks that its solver accepts the problem ([`check`](@ref)).

The functions of a [`Separable`](@ref) receive the [`Context`](@ref) of the problem (see the
`storage` of [`TomographicProblem`](@ref)), or the context of the worker that runs them. The result
has the element type of the problem's storage; a solution with a wider element type, such as a
complex one for real storage, is an error. The loops follow the nesting of the subproblems: an
outer subproblem is built once for all of its inner ones. Subproblems with the same operators and
penalties share a solver, one per subproblem running at the same time (see [`Separable`](@ref)). The
`executor` runs the subproblems of the dimensions it names in parallel ([`paralleldims`](@ref)); the
others run in order.

`callbacks` is a function that gives the callbacks of the solver backend for one subproblem:
Tomograph calls `callbacks(i)` with the index of the subproblem, such as `(z = 3,)`, before it solves it,
in the task that solves it, and passes the result to the solver (for RegularizedLeastSquares a
callback or a vector of callbacks `(solver, iteration) -> ...`). With a parallel executor, the
function may run in several tasks at once.
"""
function solve(p::AbstractInverseProblem, spec; executor::AbstractExecutor=Serial(), callbacks=nothing)
  check(p, spec)
  ctx = p.context
  out = map(d -> allocate(eltype(ctx), d), partsof(p.xdomain))
  run!(out, p, spec, p.data, NamedTuple(), ctx, executor, callbacks, SolverCache())
  p.xdomain isa JointDomain ? out : out[1]
end

function run!(out, p, spec, s::Separable, i::NamedTuple, ctx::Context, ex::AbstractExecutor, cbs, cache::SolverCache)
  d = dimname(s)
  haskey(i, d) && throw(ArgumentError("subproblem $i: the problem separates along $d twice"))
  checkdim(p.xdomain, d, nsubproblems(s))
  function next(k, c, solver)
    run!(out, p, spec, content(s, k, c), merge(i, NamedTuple{(d,)}((k,))), c, ex, cbs, solver)
    s.reuse || clear!(solver)
  end
  if d in paralleldims(ex)
    pool = SolverPool()
    foreachsubproblem(ex, 1:nsubproblems(s), ctx) do k, w
      withcache(solver -> next(k, w.ctx, solver), pool, w.id)
    end
  else
    for k in 1:nsubproblems(s)
      next(k, ctx, cache)
    end
  end
  out
end

function run!(out, p, spec, t, i::NamedTuple, ctx::Context, ex::AbstractExecutor, cbs, cache::SolverCache)
  for d in paralleldims(ex)
    haskey(i, d) || throw(ArgumentError("the executor runs the subproblems along $d in parallel, " *
                                        "but the problem does not separate along $d"))
  end
  solvesubproblem!(out, p, spec, t, i, ctx, cbs, cache)
end

# writes the flat solution of one subproblem into the result of a part: the dimensions not in i, in
# domain order
function writesubproblem!(img, xdomain, i::NamedTuple, x::AbstractVector)
  S, T = eltype(parent(img)), eltype(x)
  promote_type(S, T) == S || throw(ArgumentError("subproblem $i: the solution has element type $T, but the " *
                                                 "storage of the problem has $S"))
  names = Tomograms.dims(xdomain)
  idx = map(n -> haskey(i, n) ? i[n] : Colon(), names)
  v = view(parent(img), idx...)
  length(v) == length(x) ||
    throw(DimensionMismatch("subproblem $i: the solution has $(length(x)) values, the domain $(length(v))"))
  copyto!(v, reshape(x, size(v)))
  img
end
