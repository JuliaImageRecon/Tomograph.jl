# # Use Operators from Other Packages
#
# Tomograph never looks into an operator. It asks for its size to check the problem, and hands it
# to the solver backend, which multiplies with it and its adjoint. Any operator the backend
# accepts works: a `Matrix`, a sparse matrix, an operator of
# [LinearOperatorCollection.jl](https://github.com/JuliaImageRecon/LinearOperatorCollection.jl) or
# of [LinearOperators.jl](https://github.com/JuliaSmoothOptimizers/LinearOperators.jl), or the
# projector of a modality package. This page solves one small CT problem with each.

using Tomograph, Tomograms, CTOperators, LinearOperatorCollection, LinearOperators, SparseArrays, LinearAlgebra
using Tomograph: Context, DataTerm, LinearInverseProblem, Penalty, L2, CGNRSpec
include(joinpath(pkgdir(Tomograph), "docs", "utils", "data.jl")) #hide
include(joinpath(pkgdir(Tomograph), "docs", "utils", "figures.jl")) #hide

n = 48
grid = GridGeometry((n, n); center=(0, 0))
truth = Float32.(slice_phantom(grid))
xdomain = ImageDomain(grid; axes=(x=GridAxis(1), y=GridAxis(2)))
ctx = Context(Vector{Float32})
function reconstruct(A, b)
  problem = LinearInverseProblem(xdomain, DataTerm(A=A, AHA=normalOperator(A), b=b); penalties=[Penalty(L2(1.0))])
  Tomograph.solve(problem, CGNRSpec(; iterations=40); ctx, eltype=Float32)
end
nothing #hide

# ## The projector of a modality package
#
# The projector of [CTOperators.jl](https://github.com/JuliaImageRecon/CTOperators.jl) is passed as
# it is. Its data is a 3D array (detector cells, rows, views); the data term takes it as a vector
# in the same memory order.

P = JosephProjector(grid, parallel_beam(; angles=range(0, pi, 61)[1:60], nu=72, nv=1, du=1.0))
b = vec(P * truth)
fromprojector = reconstruct(P, b)
size(P)

# ## A matrix
#
# The same operator as a dense matrix, one column per pixel, and as a sparse matrix that stores
# only its nonzero entries:

M = reduce(hcat, (P * reshape(Float32.(1:n^2 .== j), n, n))[:] for j in 1:n^2)
S = sparse(M)
frommatrix, fromsparse = reconstruct(M, b), reconstruct(S, b)
nnz(S) / length(S)

# ## An operator from functions
#
# An operator of LinearOperators.jl is defined by its size and the functions that apply it and its
# adjoint. This is how to wrap the operator of a package that has no matrix and no
# LinearOperators.jl support:

L = LinearOperator(Float32, size(P)..., false, false,
                   (y, x) -> mul!(y, P, x),             # y = A x
                   nothing,                             # transpose: not needed
                   (x, y) -> mul!(x, adjoint(P), y))   # x = A' y
fromfunctions = reconstruct(L, b)
nothing #hide

# ## Compositions
#
# Operators combine: a detector that blurs its signal is the projector followed by a blur of
# every view, a `ProdOp` of LinearOperatorCollection.jl, or simply `B * P`.

blur = spdiagm(-1 => fill(0.25f0, 71), 0 => fill(0.5f0, 72), 1 => fill(0.25f0, 71))
B = kron(sparse(1.0f0I, 60, 60), blur)
blurred = reconstruct(B * L, B * b)
images_figure(["projector" => fromprojector, "dense matrix" => frommatrix, "sparse matrix" => fromsparse, #hide
               "from functions" => fromfunctions, "blurred detector" => blurred]; truth=Tomogram(truth, grid), px=250, #hide
              colorrange=(0, 0.5)) #hide

# All agree up to rounding. The requirements are those of the backend: RegularizedLeastSquares.jl
# needs `size`, `eltype`, and products with the operator and its adjoint (`mul!`). Conjugate
# gradients also need the normal operator `A'A`. Without `AHA` in the data term, the backend
# forms the product `A' * A`, which a matrix has but a projector does not; `normalOperator` of
# LinearOperatorCollection.jl builds it for all of the above. [Write Your Own Operator](@ref) shows what an operator type
# needs.
