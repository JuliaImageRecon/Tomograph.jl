# # Reconstruct in Parallel
#
# The subproblems of a separable problem don't depend on each other, so they can be solved at the
# same time. By default [`solve`](@ref Tomograph.solve) solves them one after another. An *executor*
# changes this: [`Threaded`](@ref Tomograph.Threaded) solves the subproblems along the dimensions
# you name on several threads. We reconstruct a time series both ways and look at what threads may
# share and when they help.

using Tomograph, Tomograms, LinearOperatorCollection, FFTW
include(joinpath(pkgdir(Tomograph), "docs", "utils", "data.jl")) #hide
include(joinpath(pkgdir(Tomograph), "docs", "utils", "figures.jl")) #hide
using Random
Random.seed!(6)
nothing #hide

# `Threaded` uses [OhMyThreads.jl](https://github.com/JuliaFolds2/OhMyThreads.jl) and the threads
# Julia was started with, for example with `julia --threads=4`. With one thread, `Threaded` runs
# the subproblems one after another. The number of threads this page was built with:

Threads.nthreads()

# ## Setting up the frames
#
# Forty-eight frames of a slice in which a lesion takes up a contrast agent, as in [Reconstruct a
# Time Series](@ref), four frames per second. Each frame samples the center of its Fourier space
# fully and a random 40 % of the rest, on the grid of the FFT. The function builds the
# operator of its frame from the frame's own sampling pattern.

n, nt = 128, 48
grid = GridGeometry((n, n); spacing=(2.0, 2.0), center=(0, 0))
frames = [ComplexF64.(dynamic_phantom(GridGeometry((n, n); center=(0, 0)), t / 4)) for t in 0:nt-1]
center(i, j) = hypot(i - (n ÷ 2 + 1), j - (n ÷ 2 + 1)) < n ÷ 8
patterns = [findall(vec([center(i, j) || rand() < 0.4 for i in 1:n, j in 1:n])) for t in 1:nt]
encoding(t) = SamplingOp(ComplexF64; pattern=patterns[t], shape=(n, n)) * FFTOp(ComplexF64; shape=(n, n))
data = [encoding(t) * vec(frames[t]) for t in 1:nt]

perframe = Separable(:time, nt) do t, ctx
  DataTerm(A=encoding(t), b=data[t])
end
times = collect(0.0:0.25:(nt-1)/4)
xdomain = ImageDomain(grid; axes=(x=GridAxis(1), y=GridAxis(2), time=NumericAxis(times; unit="s")))
problem = TomographicProblem(xdomain, perframe; storage=Vector{ComplexF64}, penalties=[L2(1e-2)])
spec = CGNRSpec(; iterations=20)
nothing #hide

# ## Running the frames on threads
#
# Without an executor, `solve` uses `Serial()`. `Threaded(dims=:time)` solves the subproblems along
# `time` in parallel tasks:

serial = solve(problem, spec)
threaded = solve(problem, spec; executor=Threaded(dims=:time))
parent(serial) ≈ parent(threaded)

# The result is the same. How much faster the threaded run is depends on the machine and on the
# operators, so measure it on yours, for example with `@time`.

images_figure(["t = $(t / 4) s" => abs.(parent(threaded)[:, :, t + 1]) for t in 0:12:nt-1]; colorrange=(0, 0.8), #hide
              px=180) #hide

# ## What the threads share
#
# By naming a dimension in `Threaded`, you state that everything the function of the `Separable`
# along it uses without building it itself is safe to use from several threads at once. Tomograph
# can't check this. It doesn't know the operators, and it doesn't copy or lock them.
#
# In the problem above each subproblem builds its operator, so nothing is shared but the data, which
# is only read. Many operators are not safe to share, because they keep buffers for their
# products. The normal operator `normalOperator(A)` is one: it computes `A'(A x)` through a buffer
# for `A x`. Two threads that use the same one at the same time write into the same buffer and
# get wrong results, without an error. So a normal operator is built inside the function, once per
# subproblem:
#
# ```julia
# N = normalOperator(A)                  # shared by all threads: wrong with Threaded
# Separable(:z, nz) do z, ctx
#   DataTerm(A=A, AHA=N, b=data[z])
# end
#
# Separable(:z, nz) do z, ctx            # one normal operator per subproblem: safe
#   DataTerm(A=A, AHA=normalOperator(A), b=data[z])
# end
# ```
#
# The second version still shares `A`. That is safe only if a product with `A` keeps nothing
# between calls; the package that provides `A` has to say so.
#
# The same holds for the penalties: all subproblems share the operator of a `Transformed` penalty,
# such as a wavelet transform with buffers. Given as a function of the context,
# `penalties = ctx -> [Transformed(W(), L1(1e-3))]`, the penalties are built per subproblem instead.
# [Share or Copy Operators Across Subproblems](@ref) has more on both.
#
# ## When threads help
#
# Threads help when a single subproblem can't keep the processor busy. The FFTs above run on one
# thread each (FFTW uses one thread unless `FFTW.set_num_threads` says otherwise), so the frames
# gain from running side by side.
# The CT projectors of CTOperators.jl already spread one projection over all threads; with them,
# parallel subproblems gain little on a CPU, and on a GPU the work of one subproblem often fills
# the device. Operators that use threads themselves also compete with the subproblems for the same
# threads: an FFT with `FFTW.set_num_threads(4)` or a matrix product with four BLAS threads in each
# of four subproblems asks for sixteen threads on four cores.
#
# ## Choosing a scheduler
#
# OhMyThreads distributes the subproblems with a *scheduler*. The default starts a task per thread
# and hands out the subproblems in chunks; for subproblems that take different times, `:greedy`
# gives the next one to whichever task is free:

greedy = solve(problem, spec; executor=Threaded(dims=:time, scheduler=:greedy))
parent(greedy) ≈ parent(serial)

# `scheduler` also takes a scheduler object, for example
# `OhMyThreads.DynamicScheduler(; ntasks=2)` to use only two tasks. The [OhMyThreads
# documentation](https://juliafolds2.github.io/OhMyThreads.jl/stable/) lists them.
#
# ## Handling a failed subproblem
#
# If a subproblem fails, no further subproblems are started. Those already running finish, and then
# `solve` throws the error of the failed subproblem, as it would without threads:

broken = Separable(:time, nt) do t, ctx
  t == 5 && error("the data of frame 5 is missing")
  DataTerm(A=encoding(t), b=data[t])
end
try
  solve(TomographicProblem(xdomain, broken; storage=Vector{ComplexF64}), spec; executor=Threaded(dims=:time))
catch err
  err
end

# ## Running one level of a nested problem in parallel
#
# When a problem separates along several dimensions, such as slices of every time frame, `dims`
# names the dimensions to run in parallel, for example `Threaded(dims=:time)` to run the frames in
# parallel and the slices of a frame in order. The others run in order inside each task. [Write an
# Executor](@ref) shows how executors are built, for example one that gives each task its own GPU.
