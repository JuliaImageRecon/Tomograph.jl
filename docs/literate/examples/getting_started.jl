# # Getting Started
#
# Tomographic scanners never see the image they produce. CT, MRI and MPI all measure signals
# outside the body, and the image is computed from those signals. For most scanners the signals
# depend linearly on the image: a matrix or operator `A` maps an image `x` to the data `b = A x`.
# Reconstruction means finding an `x` for which `A x` is close to the measured `b`. Tomograph.jl
# sets up such problems and solves them.
#
# Here we simulate a CT scan of one slice and reconstruct it. [Tomography and Inverse Problems](@ref)
# has more background.

using Tomograph, Tomograms, CTOperators, LinearOperatorCollection, ImagePhantoms
using Tomograph: Context, DataTerm, LinearInverseProblem, Penalty, L2, CGNRSpec
using Tomograms: axiscoords
include(joinpath(pkgdir(Tomograph), "docs", "utils", "figures.jl")) #hide
using Random
Random.seed!(1)
nothing #hide

# Tomograph exports no names, so we import the ones we use and call `Tomograph.solve` with its
# module name. The figures on these pages come from small plotting helpers such as
# `images_figure`, which are defined in `docs/utils/` of the repository and loaded invisibly.
#
# ## The image
#
# The slice has 128 × 128 pixels of 1 mm and is centered at the origin. A `GridGeometry` from
# [Tomograms.jl](https://github.com/JuliaImageRecon/Tomograms.jl) describes this grid by its size,
# spacing and center. The phantom is the Shepp-Logan head phantom of
# [ImagePhantoms.jl](https://github.com/JuliaImageRecon/ImagePhantoms.jl), sampled at the pixel
# centers.

n = 128
grid = GridGeometry((n, n); spacing=(1.0, 1.0), center=(0, 0))
head = shepp_logan(SheppLoganToft(); fovs=(n, n))
truth = Float32.(phantom(axiscoords(grid, 1), axiscoords(grid, 2), head, 2))
images_figure(["phantom" => Tomogram(truth, grid)]; colorrange=(0, 0.4), px=300) #hide

# The gray scale runs from 0 to 0.4 to show the soft tissue, so the skull, at 1, is saturated. We
# use the same scale for all images of this page.
#
# ## The scan
#
# The image holds the X-ray attenuation coefficient of each pixel. A CT scanner sends X-rays
# through the slice and measures the intensity that arrives at the detector. The negative
# logarithm of the measured intensity, relative to the intensity without an object, is the
# integral of the attenuation along the ray. After this logarithm, the data depend linearly on the
# image.
#
# We simulate parallel rays from 180 directions over half a turn, the *views*. Each view hits a
# detector of 192 cells of 1 mm in a single row. The projector of
# [CTOperators.jl](https://github.com/JuliaImageRecon/CTOperators.jl) computes the line integrals
# (Joseph's method interpolates the image along each ray), and it is our operator `A`. We add
# Gaussian noise of 1 % of the largest value.

angles = range(0, pi, 181)[1:180]                  # 180 angles in [0, π); π would repeat 0
scan = parallel_beam(; angles, nu=192, nv=1, du=1.0)
A = JosephProjector(grid, scan)
b = A * truth
b .+= 0.01f0 * maximum(b) .* randn(Float32, size(b))
sinogram_figure(b, angles) #hide

# Each row of this image is one view. A point of the object moves along a sine curve from view to
# view, which is why the data of a CT scan are called a *sinogram*. The bright curves at the edges
# come from the skull.
#
# ## The problem
#
# The unknown lies on an *image domain*: the grid plus a name for each of its dimensions.
# `GridAxis(1)` is the first dimension of the grid, which we call `x`, and `GridAxis(2)` the second,
# `y`. A [`DataTerm`](@ref Tomograph.DataTerm) holds the operator and the data. The data is a flat
# vector in the order of the operator's rows. The projector is passed unchanged, since Tomograph
# only checks an operator's size.
#
# The solver below, conjugate gradients on the normal equations (CGNR), works with `A'A x = A'b`.
# For a matrix it could compute `A'A` itself. A projector can only be applied, not multiplied out,
# so we pass the normal operator: `normalOperator` from
# [LinearOperatorCollection.jl](https://github.com/JuliaImageRecon/LinearOperatorCollection.jl)
# applies `A` and then `A'`.
#
# The noise makes the plain least-squares solution grainy, so we add a penalty on the size of the
# image:
#
# ```math
# \min_x \; \| A x - b \|_2^2 + \lambda \| x \|_2^2 .
# ```

xdomain = ImageDomain(grid; axes=(x=GridAxis(1), y=GridAxis(2)))
AHA = normalOperator(A)
problem = LinearInverseProblem(xdomain, DataTerm(A=A, AHA=AHA, b=vec(b)); penalties=[Penalty(L2(1.0))])

# The weight `λ` is compared with `A'A`. Each pixel lies on a ray in each of the 180 views, so the
# diagonal of `A'A` is in the hundreds. Applying `A'A` to the image of a single pixel shows the
# diagonal entry of that pixel:

k = n^2 ÷ 2 + n ÷ 2                 # a pixel near the center
onepixel = zeros(Float32, n^2); onepixel[k] = 1
(AHA * onepixel)[k]

# Next to that, `λ = 1` is a mild penalty.
#
# ## The solution
#
# [`solve`](@ref Tomograph.solve) takes the problem and a *solver spec*, which names the solver and
# its options, here 30 iterations of CGNR. It also needs two keywords. `ctx` is a
# [`Context`](@ref Tomograph.Context), which tells blocks that build their own operators what array
# type to use (see [Run on the GPU](@ref)); in this example it has no effect. `eltype` is the
# element type of the result. Its default is `ComplexF64`, because MRI and MPI data are complex;
# without `eltype=Float32` this CT image would come back as a complex array.

ctx = Context(Vector{Float32})
reco = Tomograph.solve(problem, CGNRSpec(; iterations=30); ctx, eltype=Float32)
images_figure(["phantom" => Tomogram(truth, grid), "reconstruction" => reco]; truth=Tomogram(truth, grid), #hide
              colorrange=(0, 0.4), px=300) #hide

# The titles here and on the other pages give the relative error, `‖x − x_true‖ / ‖x_true‖`. The
# reconstruction is still noisy, also outside the head. Stopping after 30 iterations smooths it a
# little; a stronger penalty, a nonnegativity constraint or total variation do more
# ([Choose Penalties and Constraints](@ref)).
#
# ## The result is a Tomogram
#
# `solve` returns a `Tomogram`, the array of values together with its grid:

summary(reco)

#-

geometry(reco) == grid, voxelsize(geometry(reco)), Tomograms.dims(reco)

# (`voxelsize` is the size of a pixel; Tomograms.jl says voxel in any number of dimensions.) The
# positions of the pixel centers are in millimeters, and the figures above use them for their axes:

axiscoords(geometry(reco), 1)[1:3]

# The `DefaultSpace` in the summary means that no coordinate system was given. Tomograms.jl also
# has the coordinate systems of scanners and patients for images of real scans; its
# [documentation](https://juliaimagerecon.github.io/Tomograms.jl/dev) describes grids, spaces and
# dimensions.
#
# ## Next steps
#
# * [Reconstruct a Stack of Slices](@ref) splits a problem into independent blocks.
# * [Use Operators from Other Packages](@ref) passes other kinds of operators.
# * [Modalities, Problems, Backends and Executors](@ref) explains how Tomograph divides the work.
