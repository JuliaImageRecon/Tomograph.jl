# # Write an Executor
#
# An executor decides where and when the blocks of a problem run. Tomograph has two, `Serial()` and
# `Threaded(over=...)` ([Reconstruct in Parallel](@ref)). A package that needs something else,
# for example several GPUs, a progress display, or a pool of prepared workers, writes its own.
# This page shows the interface and two executors built on it.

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
# [`workers(executor, ctx)`](@ref Tomograph.workers), starts a task per worker, calls
# [`withworker(f, executor, worker)`](@ref Tomograph.withworker) in that task to prepare it, and
# lets the workers take jobs from a shared queue until it's empty. If a job fails, no new jobs
# start, and `solve` throws the error of the failed job. An executor therefore implements either
# `parallelaxes` and `foreachjob`, or `parallelaxes`, `workers` and `withworker`.
#
# The interface is public but not exported: import the functions to add methods.
#
# ## A test problem
#
# Twelve frames with a trivial operator, and a block function that reports where it runs:

grid = GridGeometry((8, 8))
xdomain = ImageDomain(grid; axes=(x=GridAxis(1), y=GridAxis(2), frame=1:12))
A = [i == j ? 1.0 : 0.0 for i in 1:64, j in 1:64]
built = Channel{Tuple{Int,Type}}(Inf)
blocks = Blocks(:frame, 12) do f, ctx
  put!(built, (f, storage(ctx)))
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
# The documentation is built without GPUs, so here two "devices" are only different array types,
# and preparing a worker records it:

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

# Both workers started, and each frame was built for the worker that took it:

close(built)
sort!(collect(built))

# The result doesn't depend on which worker solved a frame:

parent(reco)[1, 1, :]

# ## An executor that runs the jobs itself: a progress report
#
# An executor that does not run a pool implements `foreachjob` directly. This one runs the jobs in
# order in the calling task, as `Serial()` does, and reports each finished block:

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
# * Call `f` exactly once per job. Order and task are free.
# * Return only when all jobs are done, and throw if one failed. Stop starting new jobs after a
#   failure: the solve has failed anyway.
# * Don't share the context's resources between tasks unless they are safe to share; a worker's
#   context is what its blocks are built for.
# * `solve` checks that every axis in `parallelaxes` is an axis of the blocks, and throws if not.
#   An executor that names an axis a problem doesn't have is used with the wrong problem.
