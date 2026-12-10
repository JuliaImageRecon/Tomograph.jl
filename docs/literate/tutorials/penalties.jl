# # Choose Penalties and Constraints
#
# With few views and noisy data, many images fit the data about equally well, and the plain
# least-squares solution amplifies the noise. Penalties and constraints select a plausible image
# among them. Here we reconstruct a CT slice from 45 noisy views (projection directions) with
# different choices.

using Tomograph, Tomograms, CTOperators, LinearOperatorCollection
using Tomograph: Context, DataTerm, LinearInverseProblem, Penalty, L2, TV, PositiveProjection, CGNRSpec,
                 FISTASpec
include(joinpath(pkgdir(Tomograph), "docs", "utils", "data.jl")) #hide
include(joinpath(pkgdir(Tomograph), "docs", "utils", "figures.jl")) #hide
using Random
Random.seed!(4)
nothing #hide

# The scan is set up as in [Getting Started](@ref), with fewer views and 2 % noise.
# `slice_phantom` (from `docs/utils/data.jl`) is the Shepp-Logan phantom on the grid.

n = 128
grid = GridGeometry((n, n); center=(0, 0))
truth = Float32.(slice_phantom(grid))
A = JosephProjector(grid, parallel_beam(; angles=range(0, pi, 46)[1:45], nu=192, nv=1, du=1.0))
b = A * truth
b .+= 0.02f0 * maximum(b) .* randn(Float32, size(b))
term = DataTerm(A=A, AHA=normalOperator(A), b=vec(b))
xdomain = ImageDomain(grid; axes=(x=GridAxis(1), y=GridAxis(2)))
ctx = Context(Vector{Float32})
solvewith(spec; kwargs...) = Tomograph.solve(LinearInverseProblem(xdomain, term; kwargs...), spec; ctx, eltype=Float32)
nothing #hide

# ## An L2 penalty
#
# The penalty `λ ‖x‖²` keeps the image small where the data say little:
#
# ```math
# \min_x \; \| A x - b \|_2^2 + \lambda \| x \|_2^2
# ```

cgnr = CGNRSpec(; iterations=50)
plain = solvewith(cgnr)
mild, strong = solvewith(cgnr; penalties=[Penalty(L2(10.0))]), solvewith(cgnr; penalties=[Penalty(L2(200.0))])
images_figure(["no penalty" => plain, "λ = 10" => mild, "λ = 200" => strong]; truth=Tomogram(truth, grid), #hide
              colorrange=(0, 0.4)) #hide

# Without a penalty, 50 iterations fit the noise, and streaks and grain cover the image. `λ = 10`
# reduces the noise. `λ = 200` removes more of it, but blurs and darkens the image.
#
# How large `λ` should be depends on the scale of `A'A`. A pixel here lies on a ray in each of the
# 45 views, so the diagonal of `A'A` is about 35 (140 with the 180 views of [Getting
# Started](@ref)), and `λ` is measured against that. With fewer views or a weaker
# operator, the same `λ` is a stronger penalty. A practical way is to try values a factor of 3
# apart. The solver specs also take `normalizeReg = MeasurementBasedNormalization()` (from
# RegularizedLeastSquares), which scales `λ` with the data, so that one value suits blocks of
# different scale.
#
# ## A constraint
#
# Attenuation can't be negative, and [`PositiveProjection`](@ref Tomograph.PositiveProjection)
# enforces this. CGNR applies it only once, after its last iteration, which just cuts off the
# negative values. FISTA applies it in every iteration. We compare FISTA with and without the
# constraint, each with 100 iterations:

fista = FISTASpec(; iterations=100)
free = solvewith(fista; penalties=[Penalty(L2(10.0))])
positive = solvewith(fista; penalties=[Penalty(L2(10.0))], constraints=[PositiveProjection()])
cut = solvewith(cgnr; penalties=[Penalty(L2(10.0))], constraints=[PositiveProjection()])
images_figure(["CGNR, cut off" => cut, "FISTA" => free, "FISTA, nonnegative" => positive]; #hide
              truth=Tomogram(truth, grid), colorrange=(0, 0.4)) #hide

# The constraint lowers the error further, mostly outside the head, where the values must be zero.
#
# ## Total variation
#
# The L2 penalty prefers small values everywhere, so it smooths edges along with the noise. Total
# variation, the sum of the magnitudes of the differences between neighboring pixels, prefers
# images made of flat regions with sharp edges. [`TV`](@ref Tomograph.TV) takes the differences
# along the dimensions of the domain, and Tomograph passes the shape of the image to the solver.
# CGNR doesn't support TV, so we use FISTA:

tv = solvewith(fista; penalties=[Penalty(TV(3.0))], constraints=[PositiveProjection()])
images_figure(["L2, nonnegative" => positive, "total variation, nonnegative" => tv]; #hide
              truth=Tomogram(truth, grid), colorrange=(0, 0.4)) #hide

# The noise is gone and the edges stay sharp. The price is a patchy look: small, low-contrast
# details merge with their surroundings. In a volume or a time series solved as one block,
# `TV(λ; dims=(:x, :y))` takes differences only along `x` and `y`.
#
# ## Other penalties
#
# Tomograph also has penalties for group sparsity ([`L21`](@ref Tomograph.L21)), low rank of an
# image series ([`Nuclear`](@ref Tomograph.Nuclear), [`LLR`](@ref Tomograph.LLR)), learned
# denoisers ([`PlugAndPlay`](@ref Tomograph.PlugAndPlay)), and sparsity of a transform of the image
# ([Reconstruct from Few Samples](@ref)). The docstrings of the solver specs list which solver
# takes which penalties. [Use Terms of the Backend](@ref) passes terms that Tomograph doesn't have.
