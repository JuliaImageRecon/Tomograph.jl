# # Share or Copy Operators Across Blocks
#
# Building an operator can be expensive: a system matrix is loaded from disk, or a non-uniform FFT
# plans its transforms. Where an operator is built decides how often this happens. Tomograph runs
# the code of every block once, and the code of an outer block before that of its inner blocks. It
# never copies an operator, so a block uses what its function built or captured.

using Tomograph, Tomograms, LinearAlgebra
using Tomograph: Context, Blocks, DataTerm, LinearInverseProblem, Penalty, L2, CGNRSpec

grid = GridGeometry((4, 4))
xdomain = ImageDomain(grid; axes=(x=GridAxis(1), y=GridAxis(2), frame=1:3))
builds = Ref(0)
operator() = (builds[] += 1; Matrix(1.0I, 16, 16))
solveit(blocks) = Tomograph.solve(LinearInverseProblem(xdomain, blocks; penalties=[Penalty(L2(1e-6))]), CGNRSpec();
                                  ctx=Context(Vector{Float64}), eltype=Float64)
nothing #hide

# ## One operator for all blocks
#
# An operator built outside the blocks and captured by the block function serves every block:

builds[] = 0
A = operator()
solveit(Blocks(:frame, 3) do f, ctx
  DataTerm(A=A, b=fill(Float64(f), 16))
end)
builds[]

# ## One operator per block
#
# An operator built inside the block function is built for every block:

builds[] = 0
solveit(Blocks(:frame, 3) do f, ctx
  DataTerm(A=operator(), b=fill(Float64(f), 16))
end)
builds[]

# ## Shared at one level, separate at another
#
# With nested blocks, an operator built in an outer block is shared by its inner blocks; see
# [Write Blocks with Macros](@ref).
#
# ## Operators with state
#
# Many operators keep buffers for their products, so two products with the same operator must not
# run at the same time. With the default executor `Serial()` the blocks run one after another, and
# a shared operator is safe. An executor that runs the blocks of an axis in parallel, such as
# `Threaded(over=:frame)`, runs the block functions of that axis in several tasks at once. An
# operator built inside the block function then belongs to its block alone. An operator captured
# from outside is used by all tasks together and must be safe for that, and by naming the axis in
# the executor you state that it is. Tomograph doesn't copy or lock operators, because only the
# package that built an operator knows whether it is safe, and whether a copy or a lock is cheaper.
# [Reconstruct in Parallel](@ref) shows both cases.
#
# ## One operator per task
#
# Between one operator for all and one per block, an operator can also be built once per task. A
# `TaskLocalValue` of [OhMyThreads.jl](https://github.com/JuliaFolds2/OhMyThreads.jl) builds its
# value the first time a task asks for it, and gives each task its own:
#
# ```julia
# using OhMyThreads: TaskLocalValue
# pertask = TaskLocalValue(operator)       # operator() runs once in each task that uses it
# blocks = Blocks(:frame, 3) do f, ctx
#   DataTerm(A=pertask[], b=fill(Float64(f), 16))
# end
# Tomograph.solve(problem, spec; ctx, executor=Threaded(over=:frame))
# ```
#
# With `Threaded`, a task solves several blocks one after another, so its operator is used by one
# block at a time.
