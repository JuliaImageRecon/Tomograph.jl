# # Chain Problems
#
# A reconstruction can be several problems in a row, the result of one the data of the next. A
# modality package simply solves them one after the other; Tomograph does not need to know. This
# page undoes the blur of a CT detector in a first problem, view by view, and reconstructs the
# image from the sharpened views in a second.

using Tomograph, Tomograms, CTOperators, LinearOperatorCollection
using Tomograph: Context, Blocks, DataTerm, LinearInverseProblem, Penalty, L2, CGNRSpec
include(joinpath(pkgdir(Tomograph), "docs", "utils", "data.jl")) #hide
include(joinpath(pkgdir(Tomograph), "docs", "utils", "figures.jl")) #hide
using Random
Random.seed!(7)
nothing #hide

# ## A blurring detector
#
# Each detector cell picks up the signal of its neighbors: every view is the true projection
# blurred along the detector by `D`, plus noise.

n, nu, nviews = 96, 144, 120
grid = GridGeometry((n, n); center=(0, 0))
truth = Float32.(slice_phantom(grid))
P = JosephProjector(grid, parallel_beam(; angles=range(0, pi, nviews + 1)[1:nviews], nu=nu, nv=1, du=1.0))
D = Float32[exp(-(i - j)^2 / (2 * 2.5^2)) for i in 1:nu, j in 1:nu]
D ./= sum(D; dims=2)
sharp = dropdims(P * truth; dims=2)
blurred = D * sharp .+ 0.002f0 * maximum(sharp) .* randn(Float32, nu, nviews)
nothing #hide

# ## Stage 1: sharpen every view
#
# The unknown of the first problem is the sinogram: detector cells by views. It has no grid in
# image space, so the modality defines its domain (see [Reconstruct Unknowns of Several Parts](@ref)).
# The views are independent: one block per view, all with the same matrix `D`.

struct SinogramDomain <: Tomograms.AbstractDomain
  nu::Int
  nviews::Int
end
Tomograms.dims(::SinogramDomain) = (:u, :view)
Base.size(d::SinogramDomain) = (d.nu, d.nviews)

perview = Blocks(:view, nviews) do v, ctx
  DataTerm(A=D, b=blurred[:, v])
end
ctx = Context(Vector{Float32})
stage1 = LinearInverseProblem(SinogramDomain(nu, nviews), perview; penalties=[Penalty(L2(1e-3))])
sharpened = Tomograph.solve(stage1, CGNRSpec(; iterations=30); ctx, eltype=Float32)
size(sharpened)

# ## Stage 2: reconstruct the image
#
# The sharpened sinogram is the data of the second problem:

stage2 = LinearInverseProblem(ImageDomain(grid; axes=(x=GridAxis(1), y=GridAxis(2))),
                              DataTerm(A=P, AHA=normalOperator(P), b=vec(sharpened)); penalties=[Penalty(L2(1.0))])
twostep = Tomograph.solve(stage2, CGNRSpec(; iterations=30); ctx, eltype=Float32)
direct = Tomograph.solve(LinearInverseProblem(stage2.xdomain, DataTerm(A=P, AHA=normalOperator(P), b=vec(blurred));
                                              penalties=[Penalty(L2(1.0))]), CGNRSpec(; iterations=30); ctx, eltype=Float32)
images_figure(["phantom" => Tomogram(truth, grid), "from the blurred views" => direct, "two stages" => twostep]; #hide
              truth=Tomogram(truth, grid), colorrange=(0, 0.4)) #hide

# Each stage is an ordinary problem with its own domain, blocks and penalties. Chaining them is the
# modality's code; a single problem with the operator `D P` would be the alternative, with the
# blur and the projection in one solve.
