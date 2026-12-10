# # Weight the Data
#
# Some measured values are more reliable than others. Some views of a CT scan are noisier than
# others, and MPI frequencies have different signal-to-noise ratios. Weighted least squares gives
# each value a weight `w_i`:
#
# ```math
# \min_x \; \sum_i w_i^2 \, |(A x)_i - b_i|^2 + \text{penalties}(x) .
# ```
#
# Tomograph has no weights of its own. Weights are part of the operator and the data, and so are
# chosen by the package that builds them. The same mechanism serves weights that don't come from
# noise, such as the density compensation of non-Cartesian MRI, which evens out samples that lie
# closer together near the center of k-space. Here we build a weighted operator and data with
# [LinearOperatorCollection.jl](https://github.com/JuliaImageRecon/LinearOperatorCollection.jl).

using Tomograph, Tomograms, CTOperators, LinearOperatorCollection
using Tomograph: Context, DataTerm, LinearInverseProblem, Penalty, L2, CGNRSpec
include(joinpath(pkgdir(Tomograph), "docs", "utils", "data.jl")) #hide
include(joinpath(pkgdir(Tomograph), "docs", "utils", "figures.jl")) #hide
using Random
Random.seed!(9)
nothing #hide

# ## A scan with noisy views
#
# A slice is scanned from 90 directions, but every second view is five times as noisy as the
# others:

n = 128
grid = GridGeometry((n, n); center=(0, 0))
truth = Float32.(slice_phantom(grid))
A = JosephProjector(grid, parallel_beam(; angles=range(0, pi, 91)[1:90], nu=192, nv=1, du=1.0))
b = A * truth
noise = [isodd(view) ? 0.005f0 : 0.025f0 for u in 1:192, v in 1:1, view in 1:90] .* maximum(b)
b .+= noise .* randn(Float32, size(b))
nothing #hide

# ## The weighted operator and data
#
# With weights `w`, the data term is `‖W A x − W b‖²` for the diagonal matrix `W` of the weights.
# The weighted operator is the product `W A`, and the weighted data is `w .* b`. For noise of
# standard deviation `σ_i`, the weights are proportional to `1 / σ_i`. Here they are scaled so that
# the quiet views have weight 1 and the noisy ones 0.2:

w = minimum(noise) ./ vec(noise)
WA = ProdOp(WeightingOp(w), A)
weighted = DataTerm(A=WA, AHA=normalOperator(WA), b=w .* vec(b))
nothing #hide

# `normalOperator` of the product is the weighted normal operator `A' W² A`. It projects forward,
# weights and projects back, so `W A` is never stored as a matrix. Kaczmarz's method needs the rows
# of the operator, so for it the package builds the weighted matrix itself, for example
# `Diagonal(w) * M` for a system matrix `M`.
#
# ## Solve
#
# The problem is set up as without weights. The weights make `A' W² A` smaller than `A'A`, so the
# same `λ` is a somewhat stronger penalty in the weighted problem. Because the quiet views keep
# weight 1, the difference is moderate, and we use the same `λ` for both:

xdomain = ImageDomain(grid; axes=(x=GridAxis(1), y=GridAxis(2)))
ctx = Context(Vector{Float32})
plain = DataTerm(A=A, AHA=normalOperator(A), b=vec(b))
unweighted = Tomograph.solve(LinearInverseProblem(xdomain, plain; penalties=[Penalty(L2(5.0))]),
                             CGNRSpec(; iterations=30); ctx, eltype=Float32)
withweights = Tomograph.solve(LinearInverseProblem(xdomain, weighted; penalties=[Penalty(L2(5.0))]),
                              CGNRSpec(; iterations=30); ctx, eltype=Float32)
images_figure(["phantom" => Tomogram(truth, grid), "unweighted" => unweighted, "weighted" => withweights]; #hide
              truth=Tomogram(truth, grid), colorrange=(0, 0.4)) #hide

# The weighted reconstruction relies more on the quiet views and has less noise.
#
# ## Where weights belong
#
# Which weights are right depends on the scanner and the data: a noise model, a sampling density,
# a selection of frequencies. That knowledge belongs to the modality package, which builds the
# weighted operator and data for each block, in the block function. Tomograph sees a data term like
# any other.
