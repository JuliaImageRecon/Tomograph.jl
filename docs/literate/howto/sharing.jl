# # Share or Copy Operators Across Subproblems
#
# Building an operator can be expensive: a system matrix is loaded from disk, or a non-uniform FFT
# plans its transforms. Where an operator is built decides how often this happens. Tomograph runs
# the code of every subproblem once, and the code of an outer subproblem before that of its inner
# ones. It never copies an operator, so a subproblem uses what its function built or captured.

using Tomograph, Tomograms, LinearAlgebra

grid = GridGeometry((4, 4))
xdomain = ImageDomain(grid; axes=(x=GridAxis(1), y=GridAxis(2), frame=1:3))
builds = Ref(0)
operator() = (builds[] += 1; Matrix(1.0I, 16, 16))
solveit(perframe) = solve(LinearInverseProblem(xdomain, perframe; penalties=[L2(1e-6)]), CGNRSpec();
                          ctx=Context(Vector{Float64}), eltype=Float64)
nothing #hide

# ## One operator for all subproblems
#
# An operator built outside the `Separable` and captured by its function serves every subproblem:

builds[] = 0
A = operator()
solveit(Separable(:frame, 3) do f, ctx
  DataTerm(A=A, b=fill(Float64(f), 16))
end)
builds[]

# ## One operator per subproblem
#
# An operator built inside the function is built for every subproblem:

builds[] = 0
solveit(Separable(:frame, 3) do f, ctx
  DataTerm(A=operator(), b=fill(Float64(f), 16))
end)
builds[]

# ## Shared at one level, separate at another
#
# With nested subproblems, an operator built in an outer subproblem is shared by its inner ones; see
# [Write Separable Problems with Macros](@ref).
#
# ## Operators with state
#
# Many operators keep buffers for their products, so two products with the same operator must not
# run at the same time. With the default executor `Serial()` the subproblems run one after another,
# and a shared operator is safe. An executor that runs the subproblems along a dimension in
# parallel, such as `Threaded(dims=:frame)`, runs the function of that dimension in several tasks at
# once. An operator built inside the function then belongs to its subproblem alone. An operator
# captured from outside is used by all tasks together and must be safe for that, and by naming the
# dimension in the executor you state that it is. Tomograph doesn't copy or lock operators, because
# only the package that built an operator knows whether it is safe, and whether a copy or a lock is
# cheaper. [Reconstruct in Parallel](@ref) shows both cases.
#
# ## One operator per task
#
# Between one operator for all and one per subproblem, an operator can also be built once per task.
# A `TaskLocalValue` of [OhMyThreads.jl](https://github.com/JuliaFolds2/OhMyThreads.jl) builds its
# value the first time a task asks for it, and gives each task its own:
#
# ```julia
# using OhMyThreads: TaskLocalValue
# pertask = TaskLocalValue(operator)       # operator() runs once in each task that uses it
# perframe = Separable(:frame, 3) do f, ctx
#   DataTerm(A=pertask[], b=fill(Float64(f), 16))
# end
# solve(problem, spec; ctx, executor=Threaded(dims=:frame))
# ```
#
# With `Threaded`, a task solves several subproblems one after another, so its operator is used by
# one subproblem at a time.
