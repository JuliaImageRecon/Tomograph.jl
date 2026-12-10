# # Solve from the Normal Equations
#
# Solvers like conjugate gradients on the normal equations (`CGNRSpec`) never need the data `b`
# itself, only its back projection `A'b`, and never the operator `A` alone, only the normal
# operator `A'A`. A data term can therefore hold these instead:
#
# ```math
# \min_x \; \| A x - b \|_2^2 \quad\Longleftrightarrow\quad A^H A \, x = A^H b .
# ```
#
# This pays off when the data is much larger than the image (many views, many coils), when the
# normal operator has a fast form of its own, or when the same normal matrix serves many solves.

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

# The data has eight times as many values as the image.
#
# ## Back projection and normal operator
#
# Give `AHA` and `AHb` instead of `A` and `b`. `normalOperator` of LinearOperatorCollection.jl
# builds the normal operator of the projector:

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
# Kaczmarz's method works row by row on `A` and `b`; it cannot run on the normal equations, and the
# problem says so when it is solved:

try
  Tomograph.solve(problem, KaczmarzSpec(; iterations=5); ctx, eltype=Float32)
catch err
  sprint(showerror, err)
end

# A data term may hold all four; each solver takes what it needs.
