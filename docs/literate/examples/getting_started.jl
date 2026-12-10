# # Getting Started
#
# Tomography images the inside of an object from measurements taken outside of it. Computed
# tomography (CT) sends X-rays through the body, magnetic resonance imaging (MRI) records radio
# signals, magnetic particle imaging (MPI) records the response of magnetic nanoparticles. In each
# case the scanner never sees the image directly. It measures data that depend on the image, and
# the reconstruction has to work its way back.
#
# For most scanners this dependence is linear: a matrix or operator `A` turns an image `x` into
# data `b = A x`. Reconstruction then means finding the `x` for which `A x` is close to the
# measured `b`. Tomograph.jl describes such problems and solves them. On this page we simulate a
# CT scan of one slice, reconstruct it, and look at what comes back. [Tomography and Inverse
# Problems](@ref) has more background.
#
# The figures on these pages are drawn by small helpers that we load invisibly
# (`docs/utils/` in the repository); the phantom is the Shepp-Logan head phantom of
# [ImagePhantoms.jl](https://github.com/JuliaImageRecon/ImagePhantoms.jl).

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
# Our slice has 128 × 128 pixels of 1 mm and is centered at the origin. A `GridGeometry` from
# [Tomograms.jl](https://github.com/JuliaImageRecon/Tomograms.jl) describes this grid: how many
# pixels, how large, and where.

n = 128
grid = GridGeometry((n, n); center=(0, 0))
truth = Float32.(slice_phantom(grid))
images_figure(["phantom" => Tomogram(truth, grid)]; px=300) #hide

# ## The scan
#
# The scanner sends parallel X-rays through the slice from 180 directions over half a turn, and a
# detector of 192 cells of 1 mm records how much each ray was attenuated. That is the integral of
# the image along the ray. The projector of
# [CTOperators.jl](https://github.com/JuliaImageRecon/CTOperators.jl) computes these integrals: it
# is our operator `A`. Its output, one detector row per direction, is called a sinogram. We add a
# little noise to make it realistic.

scan = parallel_beam(; angles=range(0, pi, 181)[1:180], nu=192, nv=1, du=1.0)
A = JosephProjector(grid, scan)
b = A * truth
b .+= 0.01f0 * maximum(b) .* randn(Float32, size(b))
sinogram_figure(b) #hide

# ## The problem
#
# The unknown lies on an *image domain*: the grid plus a name for each dimension, here `x` and `y`.
# A [`DataTerm`](@ref Tomograph.DataTerm) holds the operator and the data. The data is passed as a
# flat vector in the order of the operator's rows; the projector itself is passed as it is, because
# Tomograph never looks inside an operator.
#
# The solver below works with the *normal operator* `A'A`, forward and back projection in one. It
# would form `A' * A` itself, but a projector has no such product, so we pass it:
# `normalOperator` from
# [LinearOperatorCollection.jl](https://github.com/JuliaImageRecon/LinearOperatorCollection.jl)
# builds one that projects forward and back through a shared buffer.
#
# Noise makes the plain least-squares solution grainy, so we add a penalty on the size of the
# image:
#
# ```math
# \min_x \; \| A x - b \|_2^2 + \lambda \| x \|_2^2 .
# ```
#
# The weight `λ` only means something relative to `A'A`. Here a ray crosses about a hundred pixels,
# so the entries of `A'A` are large and `λ = 1` is a mild penalty.

xdomain = ImageDomain(grid; axes=(x=GridAxis(1), y=GridAxis(2)))
problem = LinearInverseProblem(xdomain, DataTerm(A=A, AHA=normalOperator(A), b=vec(b));
                               penalties=[Penalty(L2(1.0))])

# ## The solution
#
# [`solve`](@ref Tomograph.solve) takes a solver spec, here 30 iterations of conjugate gradients
# on the normal equations (CGNR). Two keywords say what to compute with. The
# [`Context`](@ref Tomograph.Context) names the storage that the parts of a problem are built for;
# it matters once a problem is split into blocks that build their own operators, and here it is
# just passed along. `eltype` is the element type of the result. Its default is `ComplexF64`
# because MRI and MPI data are complex, so a CT reconstruction asks for `Float32`.

ctx = Context(Vector{Float32})
reco = Tomograph.solve(problem, CGNRSpec(; iterations=30); ctx, eltype=Float32)
images_figure(["phantom" => Tomogram(truth, grid), "reconstruction" => reco]; truth=Tomogram(truth, grid), #hide
              colorrange=(0, 0.4), px=300) #hide

# The gray scale runs from 0 to 0.4 to show the soft tissue, so the skull at 1 is saturated. The
# titles here and on the other pages give the relative error to the phantom, `‖x − x_true‖ /
# ‖x_true‖`. Some noise remains; a stronger penalty would smooth it at the cost of sharpness
# ([Choose Penalties and Constraints](@ref)).
#
# ## The result is a Tomogram
#
# What comes back is not a plain array but a `Tomogram`: the values together with the grid they
# live on. It knows its size, the names of its dimensions, and the coordinate system ("space") its
# positions are given in. `DefaultSpace` means none was specified; scanners and patients have
# their own spaces in Tomograms.jl.

summary(reco)

#-

geometry(reco) == grid, voxelsize(geometry(reco)), Tomograms.dims(reco)

# The positions of the pixels are in millimeters, and the figures above use them for their axes:

axiscoords(geometry(reco), 1)[1:3]

# Packages that register, segment or display images can use a Tomogram without knowing how it was
# reconstructed. The [Tomograms.jl documentation](https://juliaimagerecon.github.io/Tomograms.jl/dev)
# describes grids, spaces and dimensions in detail.
#
# ## Where to go next
#
# * [Reconstruct a Stack of Slices](@ref) splits a problem into independent blocks.
# * [Use Operators from Other Packages](@ref) passes other kinds of operators.
# * [Modalities, Problems, Backends and Executors](@ref) explains how Tomograph divides the work.
