# # Use Terms of the Backend
#
# Tomograph has its own names for the penalties and constraints of RegularizedLeastSquares.jl, so
# that it can check them and fill in the shape of the image. A term of
# [RegularizedLeastSquares.jl](https://github.com/JuliaImageRecon/RegularizedLeastSquares.jl) can
# also be passed as it is, in `penalties` or `constraints`. That is useful for terms Tomograph
# doesn't have, such as your own regularization, or a term restricted to a region of the image.
# Here we penalize only the values outside a region of interest.

using Tomograph, Tomograms, CTOperators, LinearOperatorCollection, RegularizedLeastSquares
using Tomograph: Context, DataTerm, LinearInverseProblem, Penalty, L2, FISTASpec
using Tomograms: axiscoords
include(joinpath(pkgdir(Tomograph), "docs", "utils", "data.jl")) #hide
include(joinpath(pkgdir(Tomograph), "docs", "utils", "figures.jl")) #hide
using Random
Random.seed!(8)
nothing #hide

n = 128
grid = GridGeometry((n, n); center=(0, 0))
truth = Float32.(slice_phantom(grid))
A = JosephProjector(grid, parallel_beam(; angles=range(0, pi, 46)[1:45], nu=192, nv=1, du=1.0))
b = A * truth
b .+= 0.02f0 * maximum(b) .* randn(Float32, size(b))
xdomain = ImageDomain(grid; axes=(x=GridAxis(1), y=GridAxis(2)))
term = DataTerm(A=A, AHA=normalOperator(A), b=vec(b))
ctx = Context(Vector{Float32})
nothing #hide

# ## A penalty outside a region
#
# Suppose we know that the object lies inside a circle of 60 mm radius. Outside it, the image
# should be zero, and inside it we don't want to bias the values. RegularizedLeastSquares'
# `MaskedRegularization` applies a term to the values selected by a mask. The mask is a flat
# vector over the unknown of a block, in the memory order of the domain. A masked L2 term is
# applied by its proximal map, so it needs a solver with proximal steps, such as FISTA or ADMM:

outside = vec([hypot(x, y) > 60 for x in axiscoords(grid, 1), y in axiscoords(grid, 2)])
masked = MaskedRegularization(L2Regularization(500.0), outside)
withmask = Tomograph.solve(LinearInverseProblem(xdomain, term; penalties=[masked]), FISTASpec(; iterations=100);
                           ctx, eltype=Float32)
nomask = Tomograph.solve(LinearInverseProblem(xdomain, term), FISTASpec(; iterations=100); ctx, eltype=Float32)
images_figure(["phantom" => Tomogram(truth, grid), "no penalty" => nomask, "penalty outside" => withmask]; #hide
              truth=Tomogram(truth, grid), colorrange=(0, 0.4)) #hide

# The penalty removes the noise outside the circle and leaves the inside as it is.
#
# ## What Tomograph checks
#
# Tomograph sorts a term of the backend into the penalties or the projections, so that it can
# check how many terms the solver takes, and passes it to the solver of every block. It doesn't
# check that the term fits the unknown of a block (here, that the mask has one value per pixel),
# and it can't fill in shapes. With a basis, the term acts on the coefficients, not on the image.
# With [`OnPart`](@ref Tomograph.OnPart), Tomograph wraps it so that it acts on the values of the
# part.
#
# The same term object is passed to every block. If blocks run in parallel and the term keeps
# buffers, build it inside the block function instead; that is not possible for the penalties of
# the problem, so use a parallel executor only with terms that are safe to share. Prefer
# Tomograph's own terms where they exist.
