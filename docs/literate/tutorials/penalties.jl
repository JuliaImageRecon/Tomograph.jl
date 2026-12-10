# # Choose Penalties and Constraints
#
# With few views and noisy data, many images fit the data about equally well, and the plain
# least-squares solution amplifies the noise. Penalties and constraints choose among them. This
# tutorial reconstructs a CT slice from 45 noisy views with different choices.

using Tomograph, Tomograms, CTOperators, LinearOperatorCollection
using Tomograph: Context, DataTerm, LinearInverseProblem, Penalty, L2, TV, PositiveProjection, CGNRSpec,
                 FISTASpec
include(joinpath(pkgdir(Tomograph), "docs", "utils", "data.jl")) #hide
include(joinpath(pkgdir(Tomograph), "docs", "utils", "figures.jl")) #hide
using Random
Random.seed!(4)
nothing #hide

n = 128
grid = GridGeometry((n, n); center=(0, 0))
truth = Float32.(slice_phantom(grid))
A = JosephProjector(grid, parallel_beam(; angles=range(0, pi, 46)[1:45], nu=192, nv=1, du=1.0))
b = A * truth
b .+= 0.02f0 * maximum(b) .* randn(Float32, size(b))
term = DataTerm(A=A, AHA=normalOperator(A), b=vec(b))
xdomain = ImageDomain(grid; axes=(x=GridAxis(1), y=GridAxis(2)))
ctx = Context(Vector{Float32})
solveit(; kwargs...) = Tomograph.solve(LinearInverseProblem(xdomain, term; kwargs...), CGNRSpec(; iterations=50); ctx,
                                       eltype=Float32)
nothing #hide

# ## Without a penalty
#
# Fifty iterations without a penalty fit the noise: streaks and grain cover the image.

plain = solveit()
nothing #hide

# ## An L2 penalty
#
# The penalty `λ ‖x‖²` keeps the image small where the data says little. A suitable weight removes
# most of the noise; a too large one blurs and darkens the image:
#
# ```math
# \min_x \; \| A x - b \|_2^2 + \lambda \| x \|_2^2
# ```

good, large = solveit(penalties=[Penalty(L2(10.0))]), solveit(penalties=[Penalty(L2(200.0))])
images_figure(["no penalty" => plain, "λ = 10" => good, "λ = 200" => large]; truth=Tomogram(truth, grid), #hide
              colorrange=(0, 0.4)) #hide

# ## A constraint
#
# Attenuation is never negative. [`PositiveProjection`](@ref Tomograph.PositiveProjection) says so.
# How much it helps depends on the solver. CGNR can only project once, after its last iteration,
# which just cuts off the negative values. FISTA projects in every iteration, so the
# constraint shapes the whole reconstruction:

problem = LinearInverseProblem(xdomain, term; penalties=[Penalty(L2(10.0))], constraints=[PositiveProjection()])
cut = Tomograph.solve(problem, CGNRSpec(; iterations=50); ctx, eltype=Float32)
positive = Tomograph.solve(problem, FISTASpec(; iterations=100); ctx, eltype=Float32)
images_figure(["λ = 10" => good, "CGNR, nonnegative" => cut, "FISTA, nonnegative" => positive]; #hide
              truth=Tomogram(truth, grid), colorrange=(0, 0.4)) #hide

# ## Total variation
#
# The L2 penalty prefers small values everywhere, so it smooths edges along with the noise. Total
# variation, the sum of the magnitudes of the differences between neighboring pixels, prefers
# images made of flat regions with sharp edges. [`TV`](@ref Tomograph.TV) takes the differences
# along the dimensions of the domain; Tomograph tells the solver the shape of the image. CGNR can't
# handle it, FISTA can:

tvproblem = LinearInverseProblem(xdomain, term; penalties=[Penalty(TV(3.0))], constraints=[PositiveProjection()])
tv = Tomograph.solve(tvproblem, FISTASpec(; iterations=100); ctx, eltype=Float32)
images_figure(["λ = 10, nonnegative" => positive, "total variation, nonnegative" => tv]; #hide
              truth=Tomogram(truth, grid), colorrange=(0, 0.4)) #hide

# `TV(λ; dims=(:x, :y))` would take differences only along `x` and `y`, for example in a volume or
# a time series.
#
# ## Other penalties
#
# Tomograph also names group sparsity ([`L21`](@ref Tomograph.L21)), low rank of an image series
# ([`Nuclear`](@ref Tomograph.Nuclear), [`LLR`](@ref Tomograph.LLR)), learned denoisers
# ([`PlugAndPlay`](@ref Tomograph.PlugAndPlay)) and sparsity of a transform of the image
# ([Reconstruct from Few Samples](@ref)). Which solver takes which penalties is listed with the
# solver specs in the reference; [Use Terms of the Backend](@ref) passes terms that Tomograph
# doesn't name.
