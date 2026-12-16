# # Follow the Iterations
#
# Iterative solvers can report on every iteration, for example the residual, the current image, or a
# comparison with a known solution. RegularizedLeastSquares.jl calls *callbacks* for this. In a
# separable problem, each subproblem is solved on its own and needs its own callbacks. So the
# `callbacks` keyword of [`solve`](@ref Tomograph.solve) takes a function, `callbacks = i -> ...`.
# It is called with the index of each subproblem before the subproblem is solved, and returns the
# callbacks for that subproblem.

using Tomograph, Tomograms, CTOperators, LinearOperatorCollection, RegularizedLeastSquares
include(joinpath(pkgdir(Tomograph), "docs", "utils", "data.jl")) #hide
nothing #hide

# Four slices of a volume, each scanned with 60 views, as in [Reconstruct a Stack of Slices](@ref):

n, nz = 64, 4
volume = GridGeometry((n, n, nz); spacing=(2.0, 2.0, 8.0), center=(0, 0, 0))
truth = Float32.(volume_phantom(volume))
slice = GridGeometry((n, n); spacing=(2.0, 2.0), center=(0, 0))
A = JosephProjector(slice, parallel_beam(; angles=range(0, pi, 61)[1:60], nu=96, nv=1, du=2.0))
perslice = Separable(:z, nz) do z, ctx
  DataTerm(A=A, AHA=normalOperator(A), b=vec(A * truth[:, :, z]))
end
xdomain = ImageDomain(volume; axes=(x=GridAxis(1), y=GridAxis(2), z=GridAxis(3)))
problem = TomographicProblem(xdomain, perslice; storage=Vector{Float32}, penalties=[L2(1.0)])
nothing #hide

# ## Tracking each subproblem
#
# `StoreConvergenceCallback` of RegularizedLeastSquares records the residual of every iteration.
# The function below makes one for each subproblem and keeps it under the subproblem's index, a
# `NamedTuple` such as `(z = 2,)`. A problem that doesn't separate has the empty index `(;)`.

convergence = Dict{NamedTuple,StoreConvergenceCallback}()
function track(i)
  cb = StoreConvergenceCallback()
  convergence[i] = cb
  cb
end
solve(problem, CGNRSpec(; iterations=8); callbacks=track)
[i.z => round.(cb.convMeas[:residual][1:4]; sigdigits=3) for (i, cb) in sort(collect(convergence); by=first)]

# Each entry is a slice with the residuals of its first iterations. Instead of a callback object,
# the function may also return a function of the solver and the iteration, for example to print
# progress: `callbacks = i -> (solver, k) -> println(i, " ", k)`. Subproblems with the same operator
# may share one solver, so copy what you keep of it, such as the current image.
#
# ## Tracking subproblems on threads
#
# With a parallel executor such as `Threaded(dims=:z)`, the function is called in the task that
# solves the subproblem, and several tasks may call it at the same time. Writing into a shared
# `Dict` from several tasks is not safe. A vector with one slot per subproblem, allocated
# beforehand, needs no lock, because every task writes only its own slot:
#
# ```julia
# convergence = Vector{StoreConvergenceCallback}(undef, nz)
# track(i) = (convergence[i.z] = StoreConvergenceCallback())
# ```
#
# For a shared `Dict`, use a lock:
#
# ```julia
# lk = ReentrantLock()
# track(i) = (cb = StoreConvergenceCallback(); lock(() -> convergence[i] = cb, lk); cb)
# ```
