# # Solve from the Normal Equations
#
# Some solvers, such as conjugate gradients on the normal equations (`CGNRSpec`), FISTA and ADMM,
# use the data `b` only through its back projection `A'b` and the operator `A` only through the
# normal operator `A'A`. A data term can hold these instead. With an L2 penalty, both describe the
# same solution:
#
# ```math
# \min_x \; \| A x - b \|_2^2 + \lambda \| x \|_2^2 \quad\Longleftrightarrow\quad
# (A^H A + \lambda I) \, x = A^H b .
# ```
#
# This saves memory when the data are much larger than the image (many views, many coils), since
# only `A'b` has to be kept. It is also the natural form when a modality has a fast normal operator
# of its own, such as a Toeplitz form of an NFFT, or a stored normal matrix. Every iteration still
# applies `A'A`, so for an operator like a projector it doesn't make the iterations cheaper.

using Tomograph, Tomograms, CTOperators, LinearOperatorCollection
using Tomograph: Context, DataTerm, LinearInverseProblem, Penalty, L2, CGNRSpec, KaczmarzSpec
include(joinpath(pkgdir(Tomograph), "docs", "utils", "data.jl")) #hide
include(joinpath(pkgdir(Tomograph), "docs", "utils", "figures.jl")) #hide

n = 64
grid = GridGeometry((n, n); center=(0, 0))
truth = Float32.(slice_phantom(grid))
xdomain = ImageDomain(grid; axes=(x=GridAxis(1), y=GridAxis(2)))
ctx = Context(Vector{Float32})
A = JosephProjector(grid, parallel_beam(; angles=range(0, pi, 361)[1:360], nu=96, nv=1, du=1.0))
b = vec(A * truth)
length(b), n^2

# The data have more than eight times as many values as the image.
#
# ## Back projection and normal operator
#
# Give `AHA` and `AHb` instead of `A` and `b`. `normalOperator` of LinearOperatorCollection.jl
# builds the normal operator of the projector, and `A'b` is computed once:

AHA, AHb = normalOperator(A), adjoint(A) * b
problem = LinearInverseProblem(xdomain, DataTerm(AHA=AHA, AHb=vec(AHb)); penalties=[Penalty(L2(1.0))])
normal = Tomograph.solve(problem, CGNRSpec(; iterations=30); ctx, eltype=Float32)
nothing #hide

# The same with `A` and `b`:

full = Tomograph.solve(LinearInverseProblem(xdomain, DataTerm(A=A, AHA=AHA, b=b); penalties=[Penalty(L2(1.0))]),
                       CGNRSpec(; iterations=30); ctx, eltype=Float32)
images_figure(["from A and b" => full, "from A'A and A'b" => normal]; truth=Tomogram(truth, grid)) #hide

# ## Solvers that need the rows
#
# Kaczmarz's method works row by row on `A` and `b`, so it can't run on the normal equations. The
# backend throws an error when the block is set up:

try
  Tomograph.solve(problem, KaczmarzSpec(; iterations=5); ctx, eltype=Float32)
catch err
  sprint(showerror, err)
end

# A data term may hold all four, and each solver takes what it needs. Without `A`, some options are
# not available: an initial guess `x0` and `SystemMatrixBasedNormalization` need `A`, and
# `MeasurementBasedNormalization` is computed from `A'b` instead of `b`.
