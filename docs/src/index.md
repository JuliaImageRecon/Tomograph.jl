# Tomograph.jl

*Inverse problems of tomographic reconstruction, independent of the imaging modality.*

Most tomographic reconstructions solve the same kind of problem: find the image `x` whose
simulated measurement `A x` comes closest to the measured data `b`, with some penalties that keep
the image plausible. Tomograph.jl describes such problems and solves them. You tell it on which
domain the image lies, which parts of the problem are independent of each other, and what the
operator and the data of each part are. Tomograph hands each part to a solver of
[RegularizedLeastSquares.jl](https://github.com/JuliaImageRecon/RegularizedLeastSquares.jl), one
after the other or in parallel, and returns an image that knows where it lies in space: a
`Tomogram` of [Tomograms.jl](https://github.com/JuliaImageRecon/Tomograms.jl).

```@example home
using Tomograph, Tomograms
using Tomograph: Context, DataTerm, LinearInverseProblem, Penalty, L2, CGNRSpec

# a disc on 32 × 32 pixels of 2 mm, measured by a random operator
grid = GridGeometry((32, 32); spacing=(2.0, 2.0), center=(0, 0))
A = randn(800, 32 * 32)
b = A * vec([hypot(i - 16, j - 16) < 10 for i in 1:32, j in 1:32])
problem = LinearInverseProblem(ImageDomain(grid; axes=(x=GridAxis(1), y=GridAxis(2))),
                               DataTerm(A=A, b=b); penalties=[Penalty(L2(1e-3))])
image = Tomograph.solve(problem, CGNRSpec(; iterations=20); ctx=Context(Vector{Float64}), eltype=Float64)
summary(image)
```

Tomograph exports no names, so the examples import what they use with `using Tomograph: ...` and
call `Tomograph.solve`.

!!! warning
    Tomograph.jl is a prototype. Its interface may change with any release.

## What Tomograph does

**Problems on named domains.** The unknown lies on a domain from Tomograms.jl: a grid in
millimeters whose dimensions have names such as `x`, `y`, `z` and `time`. If the unknown has
several parts, for example an image and a background, a joint domain holds them together.

**Blocks along independent axes.** Slices or time frames that are measured separately can be
reconstructed separately. Blocks say so, nested like the loops of a reconstruction, and decide
which operators are built once and which for every block.

**Penalties, constraints and solvers by name.** `L2`, `L1`, total variation, group sparsity,
low rank, learned denoisers, penalties of a transform of the image, nonnegativity; conjugate
gradients, Kaczmarz's method, FISTA and its relatives, ADMM, split Bregman, OS-SART and direct
solvers. Tomograph checks that the solver can handle the problem and translates both into the terms
of the backend. Terms that need the shape of the image get it from the domain. Terms of the backend
can also be passed directly.

**Serial or parallel.** An executor decides how the blocks run: one after the other, or the blocks
of chosen axes on several threads.

**Images as results.** For an image domain, the solution is written into a `Tomogram`.

## What it leaves to others

Reading data, building operators, pre- and post-processing and choosing parameters belong to the
package of each modality. Tomograph doesn't know what a sinogram, a k-space or a system matrix
is. It sees operators with a size, and data.

## Installation

Tomograph.jl is not registered yet. Install it from its repository:

```julia
using Pkg
Pkg.add(url="https://github.com/JuliaImageRecon/Tomograph.jl")
```

## Where to go next

* [Getting Started](generated/examples/getting_started.md) reconstructs a CT slice and explains
  tomography and Tomograms along the way.
* The [tutorials](generated/tutorials/slices.md) cover stacks of slices, time series, coupled coil
  data, penalties, undersampled data and parallel reconstruction.
* The how-to guides answer specific tasks, from passing operators of other packages to
  [connecting a modality package](generated/howto/modality.md).
* The [explanation](generated/explanation/tomography.md) covers the background and the design.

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
