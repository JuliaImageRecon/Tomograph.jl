# # Tomography and Inverse Problems
#
# ## Measuring the inside from the outside
#
# A tomographic image shows the inside of an object without cutting it open. No camera records it.
# A scanner measures signals outside the object that depend on its inside, and the image is
# computed from them. Computed tomography (CT) measures how much X-rays are attenuated along
# lines through the body. Magnetic resonance imaging (MRI) measures radio signals of nuclear
# spins, which sample the Fourier transform of the image. Magnetic particle imaging (MPI) measures
# the response of magnetic nanoparticles to oscillating magnetic fields. Each measured value mixes
# signals from many parts of the object, and the reconstruction has to separate them.

using Tomograph, Tomograms, CTOperators
include(joinpath(pkgdir(Tomograph), "docs", "utils", "data.jl")) #hide
include(joinpath(pkgdir(Tomograph), "docs", "utils", "figures.jl")) #hide
grid = GridGeometry((128, 128); center=(0, 0)) #hide
truth = Float32.(slice_phantom(grid)) #hide
angles = range(0, pi, 181)[1:180] #hide
P = JosephProjector(grid, parallel_beam(; angles, nu=192, nv=1, du=1.0)) #hide
fig = Figure(size=(820, 300)) #hide
ax1 = Axis(fig[1, 1]; aspect=DataAspect(), title="object x", xlabel="x (mm)", ylabel="y (mm)") #hide
heatmap!(ax1, axiscoords(grid, 1), axiscoords(grid, 2), truth; colormap=:grays, colorrange=(0, 0.4)) #hide
ax2 = Axis(fig[1, 2]; title="sinogram b = A x", xlabel="detector cell", ylabel="angle (degrees)") #hide
heatmap!(ax2, 1:192, rad2deg.(angles), dropdims(P * truth; dims=2); colormap=:grays) #hide
ax3 = Axis(fig[1, 3]; aspect=DataAspect(), title="back projection A'b", xlabel="x (mm)", ylabel="y (mm)") #hide
heatmap!(ax3, axiscoords(grid, 1), axiscoords(grid, 2), adjoint(P) * (P * truth); colormap=:grays) #hide
fig #hide

# The figure shows a CT example: the object, its measurement, and the back projection of the
# measurement. The measurement of a CT scan is called a *sinogram*, because a point of the object
# traces a sine curve through it.
#
# ## Reconstruction as a linear problem
#
# For most modalities, the measurement depends linearly on the image. In CT, this holds after a
# logarithm: the measured intensity falls exponentially with the attenuation along the ray, so
# the negative logarithm of the intensity, relative to the intensity without an object, is the
# line integral of the attenuation. Twice the attenuation then gives twice the value. With the
# image as a vector `x` of its values and the data as a vector `b`, a matrix `A`, the *forward
# operator*, describes the scanner: `b = A x`. In CT, a row of `A` holds the weights of the pixels
# along one ray. In MRI, it is one Fourier basis function, sampled at the pixels (times the
# sensitivity of the coil). In MPI, it holds the signal of particles at each pixel at one
# frequency, and the rows are usually measured in a calibration scan, as a *system matrix*.
#
# Reconstruction inverts this and finds `x` from `b`. Usually `A` can't simply be inverted. It may
# have fewer rows than columns (fewer measurements than pixels), some rows may be almost alike
# (measurements that carry nearly the same information), and `b` is noisy. Mathematically, `A` is
# *ill-conditioned*: small errors in `b` cause large errors in a naive solution. The back
# projection `A'b`, the right image above, is not a solution either. It is the object blurred by
# `A'A`, which in CT spreads every point into a star of rays. Reconstruction therefore solves an
# optimization problem:
#
# ```math
# \min_x \; \| A x - b \|_2^2 + \sum_k R_k(x) \quad \text{such that } x \in C .
# ```
#
# The *data term* `‖Ax − b‖²` asks for an image that explains the data. The *penalties* `R_k`
# favor plausible images, for example small values (`λ‖x‖²`), few edges (total variation), or few
# coefficients in a basis (`λ‖Wx‖₁`). The *constraints* `C` exclude impossible images, such as
# negative attenuation. Iterative solvers find the minimum by applying `A` and its adjoint `A'`
# again and again. They only need these products, so `A` can be an operator that computes them on
# the fly, such as a CT projector or an FFT, instead of a stored matrix.
#
# ## Images with a grid
#
# The solution `x` is a vector of numbers. To be an image, it needs a grid: how many pixels in
# each direction, how large, and where. It also needs names for its dimensions, to tell space from
# time. [Tomograms.jl](https://juliaimagerecon.github.io/Tomograms.jl/dev) stores this as a
# *domain*, and an array on a domain is a `Tomogram`. Tomograph states its problems on domains.
# The unknown is not "a vector of 16384 values" but "an image of 128 × 128 pixels of 1 mm around
# the center, with dimensions `x` and `y`". From the domain, Tomograph knows how to turn the
# vector of a solver into an image, along which dimensions a problem may separate, and what the
# result is.
