# # Write an Executor
#
# An executor decides where and when the subproblems of a problem run. Tomograph has two,
# [`Serial()`](@ref Tomograph.Serial) and [`Threaded(dims=...)`](@ref Tomograph.Threaded) (see
# [Reconstruct in Parallel](@ref)). A package that needs something else, for example several GPUs,
# a progress display, or a pool of prepared workers, can write its own. Here we show the interface
# and two executors built on it.

using Tomograph, Tomograms
using Tomograph: AbstractExecutor, Worker
import Tomograph: paralleldims, foreachsubproblem, workers, withworker
nothing #hide

# ## How solve uses an executor
#
# [`solve`](@ref Tomograph.solve) walks the subproblems like nested loops. At each level it asks the
# executor whether this dimension may run in parallel:
#
# * [`paralleldims(executor)`](@ref Tomograph.paralleldims) returns the names of these dimensions.
#   For all other dimensions, `solve` runs the subproblems in order itself.
# * For a dimension in `paralleldims`, `solve` calls
#   [`foreachsubproblem(f, executor, ks, ctx)`](@ref Tomograph.foreachsubproblem). `ks` are the
#   numbers of the subproblems along that dimension, `ctx` the problem's context (or that of the
#   worker of an outer dimension), and the executor has to call `f(k, worker)` once for each of
#   them, in any order and on any task. `f` builds the subproblem (and the subproblems inside it),
#   solves it and writes the result into its place.
#
# A [`Worker`](@ref Tomograph.Worker) is a number and a [`Context`](@ref Tomograph.Context). The
# subproblems that `f` builds for a worker get the worker's context, so a function reads from it
# where to build its operators.
#
# `foreachsubproblem` has a default that most executors use. It takes the workers from
# [`workers(executor, ctx)`](@ref Tomograph.workers) and starts a task per worker. In that task, it
# calls [`withworker(f, executor, worker)`](@ref Tomograph.withworker) to prepare it, and the
# worker takes subproblem numbers from a shared queue until the queue is empty. With a single
# worker, the subproblems run in order in the calling task instead. If one fails, no new ones start,
# and `solve` throws its error. So an executor implements `paralleldims`, and either
# `foreachsubproblem` or `workers`. `withworker` is optional; by default it just calls `f()`.
#
# The interface functions are declared public but not exported. Import them to add methods, as
# below.
#
# ## Setting up a test problem
#
# Twelve frames with a trivial operator, and a function that records the storage type of
# the context it was built for. The `yield()` lets other tasks run, so that the workers take turns
# even when Julia runs with one thread:

grid = GridGeometry((8, 8))
xdomain = ImageDomain(grid; axes=(x=GridAxis(1), y=GridAxis(2), frame=1:12))
A = [i == j ? 1.0 : 0.0 for i in 1:64, j in 1:64]
built = Channel{Tuple{Int,Type}}(Inf)
perframe = Separable(:frame, 12) do f, ctx
  put!(built, (f, storage(ctx)))
  yield()
  DataTerm(A=A, b=fill(Float64(f), 64))
end
problem = TomographicProblem(xdomain, perframe; storage=Vector{Float64}, penalties=[L2(1e-9)])
spec = CGNRSpec(; iterations=5)
nothing #hide

# ## Giving each device a worker
#
# The common case is a pool of workers that differ in where they compute. On a machine with
# several GPUs, each worker gets a device and a context with the device's array type, and
# `withworker` selects the device in the worker's task before any of its subproblems is built. With
# CUDA.jl it could look like this:
#
# ```julia
# using CUDA
# struct MultiGPU <: AbstractExecutor
#   dims::Tuple{Vararg{Symbol}}
#   perdevice::Int                     # workers per device
# end
# paralleldims(ex::MultiGPU) = ex.dims
# workers(ex::MultiGPU, ctx::Context) =
#   [Worker(k, Context(CuVector{Float32})) for k in 1:length(CUDA.devices()) * ex.perdevice]
# withworker(f, ex::MultiGPU, w::Worker) = CUDA.device!(f, (w.id - 1) % length(CUDA.devices()))
# ```
#
# How many workers a device can serve depends on the device and the size of the problem, so the
# executor takes it as a parameter. The functions read the array type with `storage(ctx)`
# and build their operators with it, as in [Run on the GPU](@ref).
#
# The documentation is built without GPUs, so here the two "devices" only differ in their array
# types, and preparing a worker records its number:

struct TwoDevices <: AbstractExecutor
  dims::Tuple{Vararg{Symbol}}
end
paralleldims(ex::TwoDevices) = ex.dims
workers(::TwoDevices, ctx::Context) = [Worker(1, Context(Vector{Float64})), Worker(2, Context(Vector{Float32}))]
const started = Channel{Int}(Inf)
function withworker(f, ::TwoDevices, w::Worker)
  put!(started, w.id)
  f()
end

reco = solve(problem, spec; executor=TwoDevices((:frame,)))
close(started)
sort!(collect(started))

# Both workers started, and each frame was built for the context of the worker that took it:

close(built)
sort!(collect(built))

# The result doesn't depend on which worker solved a frame:

parent(reco)[1, 1, :]

# ## Reporting progress
#
# An executor that doesn't use the pool implements `foreachsubproblem` directly. This one runs the
# subproblems in order in the calling task, as `Serial()` does, and reports each finished
# subproblem:

struct Report <: AbstractExecutor
  dim::Symbol
end
paralleldims(ex::Report) = (ex.dim,)
function foreachsubproblem(f, ex::Report, ks, ctx::Context)
  w = Worker(1, ctx)
  for k in ks
    f(k, w)
    println("$(ex.dim) $k of $(length(ks)) done")
  end
end

perframe = Separable(:frame, 3) do f, ctx
  DataTerm(A=A, b=fill(Float64(f), 64))
end
problem = TomographicProblem(ImageDomain(grid; axes=(x=GridAxis(1), y=GridAxis(2), frame=1:3)), perframe;
                             storage=Vector{Float64})
solve(problem, spec; executor=Report(:frame));
nothing #hide

# ## What every executor must do
#
# * Call `f` exactly once per subproblem number, in any order and on any task.
# * Return only when all subproblems are done, and throw if one failed. After a failure, start no
#   new ones, since the solve has failed anyway.
# * Don't share the context's resources between tasks unless they are safe to share. A worker's
#   context is what its subproblems are built for.
# * With several parallel dimensions, `foreachsubproblem` is called again inside each subproblem of
#   the outer dimension, with that worker's context, and the default builds a new pool of workers
#   each time. An executor for nested dimensions must make sure the pools together don't ask for more than the
#   machine has, for example more workers on a device than fit.
# * `solve` checks that the problem separates along every dimension in `paralleldims`, and throws if
#   not.
