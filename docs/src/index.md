# Tomograph.jl

*Inverse problems of tomographic reconstruction, independent of the imaging modality.*

Tomograph.jl describes the inverse problems of image reconstruction and solves them. A problem
says on which domain the unknown image lies, which parts of it are independent, what data and
operator each part has, and which penalties and constraints apply. The operators come from the
package of an imaging modality and stay opaque to Tomograph; a solver backend,
[RegularizedLeastSquares.jl](https://github.com/JuliaImageRecon/RegularizedLeastSquares.jl), solves
each part. The result is an image that knows where it lies: a `Tomogram` of
[Tomograms.jl](https://github.com/JuliaImageRecon/Tomograms.jl).

```@example home
using Tomograph, Tomograms
using Tomograph: Context, DataTerm, LinearInverseProblem, Penalty, L2, CGNRSpec

grid = GridGeometry((32, 32); spacing=(2.0, 2.0), center=(0, 0))  # 32 × 32 pixels of 2 mm
A = randn(800, 32 * 32)                                             # an operator of any package
b = A * vec([hypot(i - 16, j - 16) < 10 for i in 1:32, j in 1:32])  # measured data
problem = LinearInverseProblem(ImageDomain(grid; axes=(x=GridAxis(1), y=GridAxis(2))),
                               DataTerm(A=A, b=b); penalties=[Penalty(L2(1e-3))])
image = Tomograph.solve(problem, CGNRSpec(; iterations=20); ctx=Context(Vector{Float64}), eltype=Float64)
summary(image)
```

!!! warning
    Tomograph.jl is a prototype. Its interface may change with any release.

## What Tomograph does

**Problems on named domains.** The unknown lies on a domain of Tomograms.jl: a grid in
millimeters with named dimensions, such as `x`, `y`, `z` and `time`. Unknowns of several parts, for
example an image and a background, lie on a joint domain.

**Blocks along independent axes.** Slices, time frames or repetitions that are measured
separately are reconstructed separately. Blocks state this, nested like the loops of a
reconstruction, and decide which operators are built once and which per block.

**Penalties, constraints and solvers by name.** `L2`, `L1`, penalties of a transform of the image,
nonnegativity; conjugate gradients, Kaczmarz' method, FISTA. Tomograph checks the problem
against the solver and translates both into the backend's terms; terms of the backend can also be
passed directly.

**Images as results.** The solution is written into a `Tomogram` on the domain of the problem.

## What it leaves to others

Reading data, building operators, pre- and post-processing, and choosing parameters belong to
the package of each modality. Tomograph does not know what a sinogram, a k-space or a system
matrix is; it sees operators with a size, and data.

## Installation

Tomograph.jl is not registered yet. Install it from its repository:

```julia
using Pkg
Pkg.add(url="https://github.com/JuliaImageRecon/Tomograph.jl")
```

## Where to go next

* [Getting Started](generated/examples/getting_started.md) reconstructs a CT slice and introduces
  tomography and Tomograms.
* The tutorials reconstruct stacks of slices, time series, coupled coil data and undersampled
  data.
* The how-to guides answer specific tasks, from passing operators of other packages to
  [connecting a modality package](generated/howto/modality.md).
* The explanation describes the background and the design.

## Related packages

* [Tomograms.jl](https://github.com/JuliaImageRecon/Tomograms.jl): images with their place in
  space, the domains and results of Tomograph.
* [RegularizedLeastSquares.jl](https://github.com/JuliaImageRecon/RegularizedLeastSquares.jl):
  the solvers Tomograph uses.
* [LinearOperatorCollection.jl](https://github.com/JuliaImageRecon/LinearOperatorCollection.jl):
  FFT, NFFT, wavelet and other operators used in the examples.
* [CTOperators.jl](https://github.com/JuliaImageRecon/CTOperators.jl): CT projectors on CPUs and
  GPUs, used in the examples.
* [MRIReco.jl](https://github.com/MagneticResonanceImaging/MRIReco.jl) and
  [MPIReco.jl](https://github.com/MagneticParticleImaging/MPIReco.jl): reconstruction packages for
  MRI and MPI, whose problems Tomograph is designed to express.
