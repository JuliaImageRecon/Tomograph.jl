# # Use Terms of the Backend
#
# Tomograph names a few penalties and constraints of its own: [`L2`](@ref Tomograph.L2),
# [`L1`](@ref Tomograph.L1), [`PositiveProjection`](@ref Tomograph.PositiveProjection) and
# [`RealProjection`](@ref Tomograph.RealProjection). Anything else the solver backend offers can be
# passed as it is: a regularization term of
# [RegularizedLeastSquares.jl](https://github.com/JuliaImageRecon/RegularizedLeastSquares.jl) goes
# into `penalties` or `constraints` unchanged. This page uses its total variation.

using Tomograph, Tomograms, CTOperators, LinearOperatorCollection, RegularizedLeastSquares
using Tomograph: Context, DataTerm, LinearInverseProblem, Penalty, L2, CGNRSpec, FISTASpec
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

# ## Total variation
#
# Total variation, the sum of the magnitudes of the differences between neighboring pixels,
# prefers images made of flat regions with sharp edges. RegularizedLeastSquares.jl's
# `TVRegularization` needs the shape of the image; it is passed among the penalties:

tv = TVRegularization(3.0; shape=(n, n))
withtv = Tomograph.solve(LinearInverseProblem(xdomain, term; penalties=[tv]), FISTASpec(; iterations=100);
                         ctx, eltype=Float32)
withl2 = Tomograph.solve(LinearInverseProblem(xdomain, term; penalties=[Penalty(L2(10.0))]), CGNRSpec(; iterations=50);
                         ctx, eltype=Float32)
images_figure(["phantom" => Tomogram(truth, grid), "L2" => withl2, "total variation" => withtv]; #hide
              truth=Tomogram(truth, grid), colorrange=(0, 0.4)) #hide

# ## What Tomograph knows of such terms
#
# Nothing: a term of the backend is not checked against the problem, and its weight is not
# scaled. It is given to the solver of every block as it is, so it must fit the unknown of a
# block (here the shape `(n, n)`), and the solver must accept it: CGNR, for example, takes no
# total variation. Prefer Tomograph's own terms where they exist: Tomograph checks them against
# the problem and the solver spec before it solves.
