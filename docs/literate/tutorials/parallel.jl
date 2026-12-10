# # Reconstruct in Parallel
#
# Independent blocks don't depend on each other, so they can be solved at the same time. By
# default [`solve`](@ref Tomograph.solve) solves them one after another. An *executor* changes
# that: `Threaded` solves the blocks of the axes you name on several threads. This tutorial
# reconstructs a time series both ways, shows what may and may not be shared between threads,
# and when threads help.

using Tomograph, Tomograms, LinearOperatorCollection, FFTW, OhMyThreads
using Tomograph: Context, Blocks, DataTerm, LinearInverseProblem, Penalty, L2, CGNRSpec, Serial, Threaded
include(joinpath(pkgdir(Tomograph), "docs", "utils", "data.jl")) #hide
include(joinpath(pkgdir(Tomograph), "docs", "utils", "figures.jl")) #hide
using Random
Random.seed!(6)
nothing #hide

# `Threaded` is implemented with [OhMyThreads.jl](https://github.com/JuliaFolds2/OhMyThreads.jl),
# which has to be loaded. Julia uses the threads it was started with, for example with
# `julia --threads=4`; this page was built with

Threads.nthreads()

# ## The problem
#
# Forty-eight frames of a slice in which a lesion takes up a contrast agent, as in [Reconstruct a
# Time Series](@ref). Each frame is sampled at a random 40 % of its Fourier coefficients, like an
# undersampled Cartesian MRI scan. The block function builds the operator of its frame from the
# frame's own sampling pattern.

n, nt = 128, 48
grid = GridGeometry((n, n); spacing=(2.0, 2.0), center=(0, 0))
frames = [ComplexF64.(dynamic_phantom(GridGeometry((n, n); center=(0, 0)), t / 4)) for t in 0:nt-1]
patterns = [findall(vec(rand(n, n) .< 0.4)) for t in 1:nt]
encoding(t) = SamplingOp(ComplexF64; pattern=patterns[t], shape=(n, n)) * FFTOp(ComplexF64; shape=(n, n))
data = [encoding(t) * vec(frames[t]) for t in 1:nt]

blocks = Blocks(:time, nt) do t, ctx
  DataTerm(A=encoding(t), b=data[t])
end
xdomain = ImageDomain(grid; axes=(x=GridAxis(1), y=GridAxis(2), time=0.0:0.25:(nt-1)/4))
problem = LinearInverseProblem(xdomain, blocks; penalties=[Penalty(L2(1e-2))])
spec = CGNRSpec(; iterations=20)
ctx = Context(Vector{ComplexF64})
nothing #hide

# ## Serial and threaded
#
# Without an executor, `solve` uses `Serial()`. `Threaded(over=:time)` solves the blocks along
# `time` in parallel tasks:

serial = Tomograph.solve(problem, spec; ctx)
threaded = Tomograph.solve(problem, spec; ctx, executor=Threaded(over=:time))
parent(serial) ≈ parent(threaded)

# The result is the same. The time depends on the machine that built this page:

Tomograph.solve(problem, spec; ctx, executor=Threaded(over=:time)) #hide
times = (serial=@elapsed(Tomograph.solve(problem, spec; ctx)),
         threaded=@elapsed(Tomograph.solve(problem, spec; ctx, executor=Threaded(over=:time))))

#-

images_figure(["t = $(t / 4) s" => abs.(parent(threaded)[:, :, t + 1]) for t in 0:12:nt-1]; colorrange=(0, 0.8), #hide
              px=180) #hide

# ## What the threads share
#
# Naming an axis in `Threaded` is a promise: everything the block functions of that axis use
# without building it themselves is safe to use from several threads at once. Tomograph can't
# check this. It does not know the operators, and it does not copy or lock them.
#
# In the problem above each block builds its operator, so nothing is shared but the data, which
# is only read. Many operators are not safe to share, because they keep buffers for their
# products. The normal operator `normalOperator(A)` is one: it computes `A'(A x)` through a buffer
# for `A x`. Two threads that use the same one at the same time write into the same buffer and
# get wrong results, without an error. So a normal operator is built inside the block function,
# once per block:
#
# ```julia
# N = normalOperator(A)                  # shared by all threads: wrong with Threaded
# Blocks(:z, nz) do z, ctx
#   DataTerm(A=A, AHA=N, b=data[z])
# end
#
# Blocks(:z, nz) do z, ctx               # one normal operator per block: safe
#   DataTerm(A=A, AHA=normalOperator(A), b=data[z])
# end
# ```
#
# The second version still shares `A`. That is safe only if a product with `A` keeps nothing
# between calls; the package that provides `A` has to say so. [Share or Copy Operators Across
# Blocks](@ref) has more on this.
#
# ## When threads help
#
# Threads help when a single block can't keep the processor busy. The FFTs above run on one
# thread (`FFTW.get_num_threads()` is 1 by default), so the frames gain from running side by side.
# The CT projectors of CTOperators.jl already spread one projection over all threads; with them,
# parallel blocks gain little on a CPU, and on a GPU the work of one block often fills the device.
# Operators that use threads themselves also compete with the blocks for the same threads: an
# FFT with `FFTW.set_num_threads(4)` or a matrix product with four BLAS threads in each of four
# blocks asks for sixteen threads on four cores.
#
# ## Choosing a scheduler
#
# OhMyThreads distributes the blocks with a *scheduler*. The default starts a task per thread and
# hands out the blocks in chunks; for blocks that take different times, `:greedy` gives the next
# block to whichever task is free:

greedy = Tomograph.solve(problem, spec; ctx, executor=Threaded(over=:time, scheduler=:greedy))
parent(greedy) ≈ parent(serial)

# `scheduler` also takes a scheduler object, for example `DynamicScheduler(; ntasks=2)` to use only
# two tasks. The [OhMyThreads documentation](https://juliafolds2.github.io/OhMyThreads.jl/stable/)
# lists them.
#
# ## Errors
#
# If a block fails, the remaining blocks are not started, and `solve` throws the error of the
# failed block, as it would without threads:

broken = Blocks(:time, nt) do t, ctx
  t == 5 && error("the data of frame 5 is missing")
  DataTerm(A=encoding(t), b=data[t])
end
try
  Tomograph.solve(LinearInverseProblem(xdomain, broken), spec; ctx, executor=Threaded(over=:time))
catch err
  err
end

# ## Nested blocks
#
# With nested blocks, such as slices of every time frame, `over` names the axes to run in parallel,
# for example `Threaded(over=:time)` to run the frames in parallel and the slices of a frame in
# order. The others run in order inside each task. [Write an Executor](@ref) shows how executors
# are built, for example one that gives each task its own GPU.
