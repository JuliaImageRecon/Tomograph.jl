# # Write Your Own Operator
#
# A modality package often has its own operator: a type that knows the acquisition and computes
# the forward model fast. Tomograph only checks its size. The solver backend needs a linear map
# with a size, an element type, and in-place products with the operator and its adjoint. We write
# such an operator for a toy measurement, sums over windows of pixels, and use it in a problem,
# first directly and then wrapped as a `LinearOperator`.

using Tomograph, Tomograms, LinearAlgebra, LinearOperators, LinearOperatorCollection
using Tomograph: Context, DataTerm, LinearInverseProblem, Penalty, L2, CGNRSpec
include(joinpath(pkgdir(Tomograph), "docs", "utils", "data.jl")) #hide
include(joinpath(pkgdir(Tomograph), "docs", "utils", "figures.jl")) #hide
nothing #hide

# ## The operator
#
# The measurement sums the image along `x` in windows of `w` pixels: every measured value is the
# sum of `w` neighboring pixels of one row. The type stores the image size and the window. Its
# adjoint is a second type that wraps it; `mul!` with the operator computes the sums, and `mul!`
# with the adjoint spreads every value back over its window.

struct WindowSum
  n::Int
  w::Int
end
struct AdjointWindowSum
  A::WindowSum
end
nout(A::WindowSum) = (A.n - A.w + 1) * A.n
Base.size(A::WindowSum) = (nout(A), A.n^2)
Base.size(B::AdjointWindowSum) = reverse(size(B.A))
Base.size(A::Union{WindowSum,AdjointWindowSum}, d) = size(A)[d]
Base.eltype(::Union{WindowSum,AdjointWindowSum}) = Float64
Base.adjoint(A::WindowSum) = AdjointWindowSum(A)
Base.adjoint(B::AdjointWindowSum) = B.A
Base.:*(A::Union{WindowSum,AdjointWindowSum}, x::AbstractVector) = mul!(zeros(size(A, 1)), A, x)

function LinearAlgebra.mul!(y::AbstractVector, A::WindowSum, x::AbstractVector)
  X, Y = reshape(x, A.n, A.n), reshape(y, A.n - A.w + 1, A.n)
  for j in 1:A.n, i in axes(Y, 1)
    Y[i, j] = sum(@view X[i:i+A.w-1, j])
  end
  y
end

function LinearAlgebra.mul!(x::AbstractVector, B::AdjointWindowSum, y::AbstractVector)
  A = B.A
  X, Y = reshape(x, A.n, A.n), reshape(y, A.n - A.w + 1, A.n)
  fill!(X, 0)
  for j in 1:A.n, i in axes(Y, 1)
    X[i:i+A.w-1, j] .+= Y[i, j]
  end
  x
end
nothing #hide

# A check that the two products are adjoint, `⟨A x, y⟩ = ⟨x, A' y⟩`, catches most mistakes:

A = WindowSum(64, 5)
x, y = rand(64^2), rand(nout(A))
dot(A * x, y) ≈ dot(x, A' * y)

# ## The type directly
#
# The solver also needs the normal operator `A'A`. `normalOperator` of LinearOperatorCollection.jl
# builds it from `A` and `A'`, and needs to know which vector type to allocate for its buffer,
# which LinearOperators.jl's `storage_type` tells it:

LinearOperators.storage_type(::Union{WindowSum,AdjointWindowSum}) = Vector{Float64}

grid = GridGeometry((64, 64); center=(0, 0))
truth = slice_phantom(grid)
xdomain = ImageDomain(grid; axes=(x=GridAxis(1), y=GridAxis(2)))
ctx = Context(Vector{Float64})
problem = LinearInverseProblem(xdomain, DataTerm(A=A, AHA=normalOperator(A), b=A * vec(truth));
                               penalties=[Penalty(L2(1e-2))])
onedirection = Tomograph.solve(problem, CGNRSpec(; iterations=100); ctx, eltype=Float64)
nothing #hide

# ## As a linear operator
#
# Sums in one direction can't tell where in a window the signal lies. Sums along `x` and along
# `y` together can. The second direction sums the transposed image, and both are stacked into one
# operator. Stacking and products of operators come from LinearOperators.jl, so we wrap the type
# in a `LinearOperator`, with the adjoint product as the third function:

linearoperator(A::WindowSum) =
  LinearOperator(eltype(A), size(A)..., false, false, (y, x) -> mul!(y, A, x), nothing, (x, y) -> mul!(x, A', y))
L = linearoperator(A)
T = LinearOperator(Float64, 64^2, 64^2, true, true, (y, x) -> copyto!(y, vec(permutedims(reshape(x, 64, 64)))))
E = vcat(L, L * T)
problem = LinearInverseProblem(xdomain, DataTerm(A=E, b=E * vec(truth)); penalties=[Penalty(L2(1e-2))])
twodirections = Tomograph.solve(problem, CGNRSpec(; iterations=100); ctx, eltype=Float64)
images_figure(["phantom" => Tomogram(truth, grid), "sums along x" => onedirection, #hide
               "sums along x and y" => twodirections]; truth=Tomogram(truth, grid)) #hide

# The transposition `T` is symmetric (the two `true`s), so it needs no adjoint function of its
# own. Without `AHA`, the backend forms `E' * E`, which LinearOperators.jl provides for its
# operators. Operators for the GPU follow the same pattern with kernels in the products; see
# [Run on the GPU](@ref).
