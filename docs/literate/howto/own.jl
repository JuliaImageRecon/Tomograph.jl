# # Write Your Own Operator
#
# A modality package often has its own operator: a type that knows the acquisition and computes
# the forward model fast. Tomograph needs nothing of it; the solver backend needs a linear map with
# a size, an element type and in-place products with the operator and its adjoint. This page
# writes such an operator for a toy measurement, a moving-average detector, and uses it in a
# problem.

using Tomograph, Tomograms, LinearAlgebra, LinearOperators
using Tomograph: Context, DataTerm, LinearInverseProblem, Penalty, L2, CGNRSpec
include(joinpath(pkgdir(Tomograph), "docs", "utils", "data.jl")) #hide
include(joinpath(pkgdir(Tomograph), "docs", "utils", "figures.jl")) #hide

# ## The operator
#
# The measurement sums the image along `x` in windows of `w` pixels: every measured value is the
# sum of `w` neighboring pixels of one row. The type stores the image size and the window;
# `mul!` with the operator computes the sums, `mul!` with its adjoint spreads every value back
# over its window.

struct WindowSum
  n::Int
  w::Int
end
nout(A::WindowSum) = (A.n - A.w + 1) * A.n
Base.size(A::WindowSum) = (nout(A), A.n^2)
Base.eltype(::WindowSum) = Float64

function LinearAlgebra.mul!(y::AbstractVector, A::WindowSum, x::AbstractVector)
  X, Y = reshape(x, A.n, A.n), reshape(y, A.n - A.w + 1, A.n)
  for j in 1:A.n, i in axes(Y, 1)
    Y[i, j] = sum(@view X[i:i+A.w-1, j])
  end
  y
end

function adjoint_mul!(x::AbstractVector, A::WindowSum, y::AbstractVector)
  X, Y = reshape(x, A.n, A.n), reshape(y, A.n - A.w + 1, A.n)
  fill!(X, 0)
  for j in 1:A.n, i in axes(Y, 1)
    X[i:i+A.w-1, j] .+= Y[i, j]
  end
  x
end
nothing #hide

# ## As a linear operator
#
# The backend works with operators of LinearOperators.jl. Wrapping the type gives one, with the
# adjoint product as the third function:

function linearoperator(A::WindowSum)
  LinearOperator(eltype(A), size(A)..., false, false, (y, x) -> mul!(y, A, x), nothing,
                 (x, y) -> adjoint_mul!(x, A, y))
end

# A check that the two products are adjoint, `⟨A x, y⟩ = ⟨x, A' y⟩`, catches most mistakes:

A = WindowSum(64, 5)
x, y = rand(64^2), rand(nout(A))
dot(mul!(zeros(nout(A)), A, x), y) ≈ dot(x, adjoint_mul!(zeros(64^2), A, y))

# ## In a problem
#
# The window sums of one direction cannot tell where in a window the signal lies. Two directions,
# sums along `x` and along `y`, are one operator: the second sums the transposed image, and both
# are stacked.

grid = GridGeometry((64, 64); center=(0, 0))
truth = slice_phantom(grid)
L = linearoperator(A)
T = LinearOperator(Float64, 64^2, 64^2, true, true, (y, x) -> copyto!(y, vec(permutedims(reshape(x, 64, 64)))))
E = vcat(L, L * T)
problem = LinearInverseProblem(ImageDomain(grid; axes=(x=GridAxis(1), y=GridAxis(2))), DataTerm(A=E, b=E * vec(truth));
                               penalties=[Penalty(L2(1e-2))])
reco = Tomograph.solve(problem, CGNRSpec(; iterations=100); ctx=Context(Vector{Float64}), eltype=Float64)
images_figure(["phantom" => Tomogram(truth, grid), "reconstruction" => reco]; truth=Tomogram(truth, grid)) #hide

# The transposition `T` is symmetric (the two `true`s), so it needs no adjoint function of its
# own. Operators for the GPU follow the same pattern with kernels in the products; see
# [Run on the GPU](@ref).
