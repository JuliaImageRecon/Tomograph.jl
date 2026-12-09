# # Getting Started
#
# Tomography images the inside of an object from measurements taken outside of it: X-rays through
# the body in computed tomography (CT), radio signals in magnetic resonance imaging (MRI), the
# response of magnetic particles in magnetic particle imaging (MPI). The image is never measured
# directly. A scanner measures data that depend on the image, and a reconstruction computes the
# image back from the data. Most reconstructions are inverse problems: a linear operator `A`
# describes how the scanner turns an image `x` into data `b`, and the reconstruction finds the `x`
# for which `A x` is close to `b`.
#
# Tomograph.jl describes such problems and solves them. This page reconstructs a CT slice: it
# simulates the data, describes the problem, solves it, and looks at the result, a `Tomogram`.
# [Tomography and Inverse Problems](@ref) explains the background.

using Tomograph, Tomograms, CTOperators, LinearOperatorCollection
using Tomograph: Context, DataTerm, LinearInverseProblem, Penalty, L2, CGNRSpec
using Tomograms: axiscoords
include(joinpath(pkgdir(Tomograph), "docs", "utils", "data.jl")) #hide
include(joinpath(pkgdir(Tomograph), "docs", "utils", "figures.jl")) #hide
using Random
Random.seed!(1)
nothing #hide

# ## The image
#
# The image is a slice of 128 × 128 pixels of 1 mm, centered at the origin. Its grid comes from
# [Tomograms.jl](https://github.com/JuliaImageRecon/Tomograms.jl): a `GridGeometry` places every
# pixel in space. The object is the Shepp-Logan phantom, a model of a head slice.

n = 128
grid = GridGeometry((n, n); center=(0, 0))
truth = Float32.(slice_phantom(grid))
images_figure(["phantom" => Tomogram(truth, grid)]; px=300) #hide

# ## The scan
#
# A CT scanner sends X-rays through the object from many directions and measures how much each ray
# is attenuated: the line integral of the image along the ray. Here the rays are parallel, 180
# directions over half a turn, recorded by a detector of 192 cells of 1 mm. The projector of
# [CTOperators.jl](https://github.com/JuliaImageRecon/CTOperators.jl) computes these line
# integrals; it is the operator `A`. The data is the sinogram, one detector row per direction,
# with a little noise. The solver below also applies `A` and its adjoint together, as the normal
# operator `A'A`; `normalOperator` of
# [LinearOperatorCollection.jl](https://github.com/JuliaImageRecon/LinearOperatorCollection.jl)
# builds it from the projector.

scan = parallel_beam(; angles=range(0, pi, 181)[1:180], nu=192, nv=1, du=1.0)
A = JosephProjector(grid, scan)
b = A * truth
b .+= 0.01f0 * maximum(b) .* randn(Float32, size(b))
sinogram_figure(b) #hide

# ## The problem
#
# The unknown lies on an image domain: the grid and a name for every dimension, `x` and `y`. A
# [`DataTerm`](@ref Tomograph.DataTerm) holds the operator, its normal operator and the data; the
# projector is passed as it is, Tomograph does not look into it. The data is a flat vector in the order of the operator's
# rows. A small penalty keeps the solution stable against the noise:
#
# ```math
# \min_x \; \| A x - b \|_2^2 + \lambda \| x \|_2^2 .
# ```

xdomain = ImageDomain(grid; axes=(x=GridAxis(1), y=GridAxis(2)))
problem = LinearInverseProblem(xdomain, DataTerm(A=A, AHA=normalOperator(A), b=vec(b));
                               penalties=[Penalty(L2(1.0))])

# ## The solution
#
# [`solve`](@ref Tomograph.solve) takes a solver spec, here 30 iterations of conjugate gradients
# on the normal equations, and a [`Context`](@ref Tomograph.Context): the storage the problem is
# solved in, single-precision arrays on the CPU.

ctx = Context(Vector{Float32})
reco = Tomograph.solve(problem, CGNRSpec(; iterations=30); ctx, eltype=Float32)
images_figure(["phantom" => Tomogram(truth, grid), "reconstruction" => reco]; truth=Tomogram(truth, grid), #hide
              colorrange=(0, 0.4), px=300) #hide

# The gray scale runs from 0 to 0.4 to show the soft tissue; the skull, at 1, is saturated.
#
# ## The result is a Tomogram
#
# The result is not a plain array but a `Tomogram`: the values together with where they lie. It
# knows its grid, the size of its pixels and the names of its dimensions,

summary(reco)

#-

geometry(reco) == grid, voxelsize(geometry(reco)), Tomograms.dims(reco)

# and the positions of its pixels in millimeters, with which it is drawn above:

axiscoords(geometry(reco), 1)[1:3]

# Packages that register, segment or display images can work with it without knowing how it was
# reconstructed. [Tomograms.jl](https://juliaimagerecon.github.io/Tomograms.jl/dev) describes
# grids, spaces and dimensions in detail.
#
# ## Where to go next
#
# * [Reconstruct a Stack of Slices](@ref) splits a problem into independent blocks.
# * [Use Operators from Other Packages](@ref) passes other operators.
# * [Modalities, Problems and Backends](@ref) explains how Tomograph divides the work.
