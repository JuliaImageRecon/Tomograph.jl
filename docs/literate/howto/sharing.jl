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
solveit(perframe) = solve(TomographicProblem(xdomain, perframe; storage=Vector{Float64}, penalties=[L2(1e-6)]),
                          CGNRSpec())
nothing #hide

# ## Sharing one operator
#
# An operator built outside the `Separable` and captured by its function serves every subproblem:

builds[] = 0
A = operator()
solveit(Separable(:frame, 3) do f, ctx
  DataTerm(A=A, b=fill(Float64(f), 16))
end)
builds[]

# The subproblems then also share the solver. A solver computes some values from its operator, such as
# the norms of its rows, and allocates work arrays; with one operator for all frames this happens
# once. Tomograph reuses the solver for the next subproblem if the operators, the basis, the
# penalties and the constraints are identical, which it checks with `===`. With a parallel executor,
# there is one solver for each subproblem running at the same time.
#
# ## Changing an operator in place
#
# `===` sees that two subproblems use the same array, but not that its values have changed. If your
# function writes a new system matrix into the same array for every frame, give `reuse=false`, so
# that every frame gets a new solver. Without it, a solver keeps what it computed from the first
# matrix, and the result is wrong without an error:

buffer = zeros(16, 16)
changing(; reuse) = solve(TomographicProblem(xdomain, Separable(:frame, 3; reuse) do f, ctx
    copyto!(buffer, f * I(16))
    DataTerm(A=buffer, b=fill(Float64(f), 16))
  end; storage=Vector{Float64}), KaczmarzSpec(; iterations=1))
parent(changing(reuse=false))[1, 1, :], parent(changing(reuse=true))[1, 1, :]

# The correct value is 1 in every frame. In the macros, write `@separate frame in 1:3 reuse = false`.
#
# `reuse=false` also saves memory when every subproblem has a large operator of its own: the solver and
# the operator of the last subproblem can be freed before the next operator is built.
#
# ## Building one operator per subproblem
#
# An operator built inside the function is built for every subproblem:

builds[] = 0
solveit(Separable(:frame, 3) do f, ctx
  DataTerm(A=operator(), b=fill(Float64(f), 16))
end)
builds[]

# ## Sharing at one level only
#
# With nested subproblems, an operator built in an outer subproblem is shared by its inner ones; see
# [Write Separable Problems with Macros](@ref). Only the solver of the latest subproblem is kept, so make
# the dimension that shares the operator the inner one: frames inside slices, if every slice has its own
# operator.
#
# ## Copying operators with state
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
# ## Building one operator per task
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
# solve(problem, spec; executor=Threaded(dims=:frame))
# ```
#
# With `Threaded`, a task solves several subproblems one after another, so its operator is used by
# one subproblem at a time.
#
# ## Operators in penalties and constraints
#
# The penalties and constraints belong to the whole problem. Given as a list, every subproblem uses
# the same objects, also the operator of a [`Transformed`](@ref Tomograph.Transformed) penalty, the
# model of [`PlugAndPlay`](@ref Tomograph.PlugAndPlay) and the function of a
# [`Projection`](@ref Tomograph.Projection). In parallel subproblems, these must be safe to use from
# several tasks at once, as a captured operator must. Penalties that hold only numbers, such as
# `L1(1e-3)` or `TV(1e-3)`, are always safe: the solver builds what it needs from them for each
# subproblem.
#
# Given instead as a function of the [`Context`](@ref Tomograph.Context), the penalties are built
# for every subproblem, in its task and for the context it is built for, for example on the device
# of a worker. Building the problem calls the function once more, to check the penalties:

builds[] = 0
transformed(ctx) = [Transformed(operator(), L1(1e-6))]
solve(TomographicProblem(xdomain, Separable(:frame, 3) do f, ctx
        DataTerm(A=Matrix(1.0I, 16, 16), b=fill(Float64(f), 16))
      end; storage=Vector{Float64}, penalties=transformed), FISTASpec(; iterations=5))
builds[]

# The function must give the same kinds of penalties for every subproblem; `solve` throws if it
# doesn't. A `TaskLocalValue` inside it builds the operator once per task instead:
#
# ```julia
# pertask = TaskLocalValue(operator)
# penalties = ctx -> [Transformed(pertask[], L1(1e-3))]
# ```
#
# `constraints` takes a function of the context in the same way.
