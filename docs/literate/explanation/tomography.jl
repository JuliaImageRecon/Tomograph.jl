# # Tomography and Inverse Problems
#
# ## Images that are computed
#
# A tomographic image shows the inside of an object without cutting it open. It is never
# recorded: a scanner measures something outside the object that depends on the inside, and the
# image is computed from it. Computed tomography (CT) measures how X-rays are attenuated along
# lines through the body. Magnetic resonance imaging (MRI) measures radio signals of nuclear
# spins, which sample the Fourier transform of the image. Magnetic particle imaging (MPI) measures
# the response of magnetic nanoparticles to oscillating fields. Each measurement mixes many
# parts of the object, and the reconstruction has to unmix them.

using Tomograph, Tomograms, CTOperators
include(joinpath(pkgdir(Tomograph), "docs", "utils", "data.jl")) #hide
include(joinpath(pkgdir(Tomograph), "docs", "utils", "figures.jl")) #hide
grid = GridGeometry((128, 128); center=(0, 0)) #hide
truth = Float32.(slice_phantom(grid)) #hide
P = JosephProjector(grid, parallel_beam(; angles=range(0, pi, 181)[1:180], nu=192, nv=1, du=1.0)) #hide
fig = Figure(size=(820, 300)) #hide
ax1 = Axis(fig[1, 1]; aspect=DataAspect(), title="object x", xlabel="x (mm)", ylabel="y (mm)") #hide
heatmap!(ax1, axiscoords(grid, 1), axiscoords(grid, 2), truth; colormap=:grays, colorrange=(0, 0.4)) #hide
ax2 = Axis(fig[1, 2]; title="measurement b = A x", xlabel="detector cell", ylabel="view") #hide
heatmap!(ax2, dropdims(P * truth; dims=2); colormap=:grays) #hide
ax3 = Axis(fig[1, 3]; aspect=DataAspect(), title="back projection A'b", xlabel="x (mm)", ylabel="y (mm)") #hide
heatmap!(ax3, axiscoords(grid, 1), axiscoords(grid, 2), adjoint(P) * (P * truth); colormap=:grays) #hide
fig #hide

# ## Linear inverse problems
#
# For most modalities, the measurement depends linearly on the image: twice the attenuation gives
# twice the line integral. With the image as a vector `x` of its values and the data as a vector
# `b`, a matrix `A`, the *forward operator*, describes the scanner: `b = A x`. In CT, every row of
# `A` holds the weights of one ray; in MRI, one Fourier coefficient; in MPI, one frequency of the
# signal of a particle at every position.
#
# Reconstruction inverts this: find `x` from `b`. Rarely can `A` be inverted directly. It may
# have fewer rows than columns (fewer measurements than pixels), its rows may be almost alike
# (measurements that carry the same information), and `b` is noisy. The back projection `A'b`,
# the right image above, mixes all of this: it is blurred and does not equal the object.
# Reconstruction therefore solves an optimization problem:
#
# ```math
# \min_x \; \| A x - b \|_2^2 + \sum_k R_k(x) \quad \text{such that } x \in C .
# ```
#
# The *data term* `‖Ax − b‖²` asks for an image that explains the data. The *penalties* `R_k`
# prefer plausible images: small values (`λ‖x‖²`), few edges (total variation), few coefficients
# in a basis (`λ‖Wx‖₁`). The *constraints* `C` exclude impossible images, such as negative
# attenuation. Iterative solvers find the minimum by applying `A` and its adjoint `A'` again and
# again, without ever forming a matrix.
#
# ## Images that know where they are
#
# The solution `x` is a vector of numbers. To be an image, it needs a grid: how many pixels in
# each direction, how large, where. It needs names for its dimensions: which is space, which is
# time. [Tomograms.jl](https://juliaimagerecon.github.io/Tomograms.jl/dev) stores this as a
# *domain*, and an array on a domain is a `Tomogram`. Tomograph states its problems on domains:
# the unknown is not "a vector of 16384 values" but "an image of 128 × 128 pixels of 1 mm around
# the center, with dimensions `x` and `y`". From the domain, Tomograph knows how the vector of a
# solver becomes an image, which axes a problem may split along, and what the result is.
