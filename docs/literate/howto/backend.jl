# # Use Terms of the Backend
#
# Tomograph names the penalties and constraints that RegularizedLeastSquares.jl offers, so that it
# can check them and fill in the shape of the image. A term of
# [RegularizedLeastSquares.jl](https://github.com/JuliaImageRecon/RegularizedLeastSquares.jl) can
# also be passed as it is, in `penalties` or `constraints`. That is useful for terms Tomograph
# doesn't name: your own regularization, or a term restricted to a region of the image. This page
# penalizes only the values outside a region of interest.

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
# should be zero, inside it, we don't want to bias the values. RegularizedLeastSquares'
# `MaskedRegularization` applies a term to the values selected by a mask; the mask is a flat
# vector over the unknown of a block, in the memory order of the domain:

outside = vec([hypot(x, y) > 60 for x in axiscoords(grid, 1), y in axiscoords(grid, 2)])
masked = MaskedRegularization(L2Regularization(500.0), outside)
withmask = Tomograph.solve(LinearInverseProblem(xdomain, term; penalties=[masked]), FISTASpec(; iterations=100);
                           ctx, eltype=Float32)
nomask = Tomograph.solve(LinearInverseProblem(xdomain, term), FISTASpec(; iterations=100); ctx, eltype=Float32)
images_figure(["phantom" => Tomogram(truth, grid), "no penalty" => nomask, "penalty outside" => withmask]; #hide
              truth=Tomogram(truth, grid), colorrange=(0, 0.4)) #hide

# ## What Tomograph knows of such terms
#
# Little. Tomograph sorts a term of the backend into the penalties or the projections, so that it
# can check how many terms the solver takes, and gives it to the solver of every block unchanged.
# It doesn't check that the term fits the unknown of a block (here the mask has one value per
# pixel), and it can't fill in shapes. Prefer Tomograph's own terms where they exist.
