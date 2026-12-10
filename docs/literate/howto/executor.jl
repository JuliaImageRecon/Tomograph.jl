# # Write an Executor
#
# An executor decides where and when the blocks of a problem run. Tomograph has two,
# [`Serial()`](@ref Tomograph.Serial) and [`Threaded(over=...)`](@ref Tomograph.Threaded) (see
# [Reconstruct in Parallel](@ref)). A package that needs something else, for example several GPUs,
# a progress display, or a pool of prepared workers, can write its own. Here we show the interface
# and two executors built on it.

using Tomograph, Tomograms
using Tomograph: Context, Blocks, DataTerm, LinearInverseProblem, Penalty, L2, CGNRSpec, AbstractExecutor, Worker,
                 storage
import Tomograph: parallelaxes, foreachjob, workers, withworker
nothing #hide

# ## How solve uses an executor
#
# [`solve`](@ref Tomograph.solve) walks the blocks like nested loops. At each level it asks the
# executor whether this axis may run in parallel:
#
# * [`parallelaxes(executor)`](@ref Tomograph.parallelaxes) returns the names of these axes. For
#   all other axes, `solve` runs the blocks in order itself.
# * For an axis in `parallelaxes`, `solve` calls
#   [`foreachjob(f, executor, jobs, ctx)`](@ref Tomograph.foreachjob). `jobs` are the block numbers
#   of the axis, and the executor has to call `f(job, worker)` once for each of them, in any order
#   and on any task. `f` builds the block (and the blocks inside it), solves it and writes the
#   result into its place.
#
# A [`Worker`](@ref Tomograph.Worker) is a number and a [`Context`](@ref Tomograph.Context). The
# blocks that `f` builds for a worker get the worker's context, so a block function reads from it
# where to build its operators.
#
# `foreachjob` has a default that most executors use. It takes the workers from
# [`workers(executor, ctx)`](@ref Tomograph.workers) and starts a task per worker. In that task, it
# calls [`withworker(f, executor, worker)`](@ref Tomograph.withworker) to prepare it, and the
# worker takes jobs from a shared queue until the queue is empty. With a single worker, the jobs run
# in order in the calling task instead. If a job fails, no new jobs start, and `solve` throws the
# error of the failed job. So an executor implements `parallelaxes`, and either `foreachjob` or
# `workers`. `withworker` is optional; by default it just calls `f()`.
#
# The interface functions are declared public but not exported. Import them to add methods, as
# below.
#
# ## A test problem
#
# Twelve frames with a trivial operator, and a block function that records the storage type of
# the context it was built for. The `yield()` lets other tasks run, so that the workers take turns
# even when Julia runs with one thread:

grid = GridGeometry((8, 8))
xdomain = ImageDomain(grid; axes=(x=GridAxis(1), y=GridAxis(2), frame=1:12))
A = [i == j ? 1.0 : 0.0 for i in 1:64, j in 1:64]
built = Channel{Tuple{Int,Type}}(Inf)
blocks = Blocks(:frame, 12) do f, ctx
  put!(built, (f, storage(ctx)))
  yield()
  DataTerm(A=A, b=fill(Float64(f), 64))
end
problem = LinearInverseProblem(xdomain, blocks; penalties=[Penalty(L2(1e-9))])
spec = CGNRSpec(; iterations=5)
nothing #hide

# ## An executor with workers: one per device
#
# The common case is a pool of workers that differ in where they compute. On a machine with
# several GPUs, each worker gets a device and a context with the device's array type, and
# `withworker` selects the device in the worker's task before any of its blocks is built. With
# CUDA.jl it could look like this:
#
# ```julia
# using CUDA
# struct MultiGPU <: AbstractExecutor
#   over::Tuple{Vararg{Symbol}}
#   perdevice::Int                     # workers per device
# end
# parallelaxes(ex::MultiGPU) = ex.over
# workers(ex::MultiGPU, ctx::Context) =
#   [Worker(k, Context(CuVector{Float32})) for k in 1:length(CUDA.devices()) * ex.perdevice]
# withworker(f, ex::MultiGPU, w::Worker) = CUDA.device!(f, (w.id - 1) % length(CUDA.devices()))
# ```
#
# How many workers a device can serve depends on the device and the size of the problem, so the
# executor takes it as a parameter. The block functions read the array type with `storage(ctx)`
# and build their operators with it, as in [Run on the GPU](@ref).
#
# The documentation is built without GPUs, so here the two "devices" only differ in their array
# types, and preparing a worker records its number:

struct TwoDevices <: AbstractExecutor
  over::Tuple{Vararg{Symbol}}
end
parallelaxes(ex::TwoDevices) = ex.over
workers(::TwoDevices, ctx::Context) = [Worker(1, Context(Vector{Float64})), Worker(2, Context(Vector{Float32}))]
const started = Channel{Int}(Inf)
function withworker(f, ::TwoDevices, w::Worker)
  put!(started, w.id)
  f()
end

reco = Tomograph.solve(problem, spec; ctx=Context(Vector{Float64}), eltype=Float64, executor=TwoDevices((:frame,)))
close(started)
sort!(collect(started))

# Both workers started, and each frame was built for the context of the worker that took it:

close(built)
sort!(collect(built))

# The result doesn't depend on which worker solved a frame:

parent(reco)[1, 1, :]

# ## An executor that runs the jobs itself: a progress report
#
# An executor that doesn't use the pool implements `foreachjob` directly. This one runs the jobs
# in order in the calling task, as `Serial()` does, and reports each finished block:

struct Report <: AbstractExecutor
  over::Symbol
end
parallelaxes(ex::Report) = (ex.over,)
function foreachjob(f, ex::Report, jobs, ctx::Context)
  w = Worker(1, ctx)
  for job in jobs
    f(job, w)
    println("$(ex.over) $job of $(length(jobs)) done")
  end
end

blocks = Blocks(:frame, 3) do f, ctx
  DataTerm(A=A, b=fill(Float64(f), 64))
end
problem = LinearInverseProblem(ImageDomain(grid; axes=(x=GridAxis(1), y=GridAxis(2), frame=1:3)), blocks)
Tomograph.solve(problem, spec; ctx=Context(Vector{Float64}), eltype=Float64, executor=Report(:frame));
nothing #hide

# ## Rules for an executor
#
# * Call `f` exactly once per job, in any order and on any task.
# * Return only when all jobs are done, and throw if one failed. After a failure, start no new
#   jobs, since the solve has failed anyway.
# * Don't share the context's resources between tasks unless they are safe to share. A worker's
#   context is what its blocks are built for.
# * With several parallel axes, `foreachjob` is called again inside each job of the outer axis,
#   with that worker's context, and the default builds a new pool of workers each time. An
#   executor for nested axes must make sure the pools together don't ask for more than the
#   machine has, for example more workers on a device than fit.
# * `solve` checks that every axis in `parallelaxes` is an axis of the blocks, and throws if not.
