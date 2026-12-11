# Tomograph.jl

*Turns measured data into tomograms, for any imaging modality.*

A *tomogram* is an image of the inside of an object, slice by slice or as a whole volume. The word
comes from the Greek *tomos*, a slice, and *gramma*, something written. The machine that makes
one is a *tomograph*: a CT, MRI or MPI scanner. Strictly speaking, though, no scanner records a
tomogram. It records X-ray intensities, radio signals or particle responses, and the tomogram has
to be computed from them. This package does that computing step.

The computation is almost always the same kind of problem. We look for the image `x` whose
simulated measurement `A x` comes closest to the measured data `b`, with penalties that keep the
image plausible. You give Tomograph the image grid with names for its dimensions (the *domain*),
say along which dimensions the problem separates into independent *subproblems*, such as slices or
time frames, and give the operator and data of each subproblem.

You describe the problem once, and a solver backend solves it. Tomograph comes with a backend for
[RegularizedLeastSquares.jl](https://github.com/JuliaImageRecon/RegularizedLeastSquares.jl), and
other packages can add their own: a backend defines methods only for its own solver types, so it
needs no type piracy. Tomograph runs the subproblems one after another or in parallel and returns
the image together with its grid, as a `Tomogram` of
[Tomograms.jl](https://github.com/JuliaImageRecon/Tomograms.jl).

```@example home
using Tomograph, Tomograms, LinearAlgebra

# a disc on 32 × 32 pixels of 2 mm, measured by a random operator
grid = GridGeometry((32, 32); spacing=(2.0, 2.0), center=(0, 0))
disc = [hypot(i - 16.5, j - 16.5) < 10 ? 1.0 : 0.0 for i in 1:32, j in 1:32]
A = randn(1200, 32 * 32)
domain = ImageDomain(grid; axes=(x=GridAxis(1), y=GridAxis(2)))
problem = LinearInverseProblem(domain, DataTerm(A=A, b=A * vec(disc)); penalties=[L2(1e-3)])
image = solve(problem, CGNRSpec(; iterations=50); ctx=Context(Vector{Float64}), eltype=Float64)
summary(image), norm(parent(image) - disc) / norm(disc)
```

!!! warning
    Tomograph.jl is a prototype. Its interface may change with any release.

## What Tomograph does

- The unknown lies on a domain from Tomograms.jl: an image grid in millimeters, with named
  dimensions such as `x`, `y` and `z`, and possibly further dimensions such as `time`. An unknown
  with several parts, for example an image and a background, lies on a joint domain.
- A separable problem splits into independent subproblems along dimensions such as slices or
  frames. Subproblems can nest, like the loops of a reconstruction. What you build for an outer
  subproblem, such as the operator of a slice, can then be shared by all subproblems inside it.
- Penalties, constraints and solvers have names in Tomograph, from `L2` and total variation to
  ADMM. Tomograph checks that the chosen solver accepts the problem and translates both for the
  backend. Terms that need the shape of the image get it from the domain. See the
  [reference](reference/problems.md) for the full list.
- An executor decides how the subproblems run: one after another, or in parallel on several threads.
- For an image domain, the solution is written into a `Tomogram`.

Reading data, building operators, pre- and post-processing and choosing parameters stay in the
package of each modality. Tomograph only needs operators and data vectors. It doesn't depend on
how a modality stores its sinograms, k-space data or system matrices.

## Installation

Tomograph.jl is not registered yet, and it needs unreleased versions of its dependencies. For now
it is installed from development checkouts of Tomograph.jl, Tomograms.jl and
RegularizedLeastSquares.jl (see the `[sources]` section of its `Project.toml`). The examples in
these docs also use CTOperators.jl, LinearOperatorCollection.jl, ImagePhantoms.jl and CairoMakie.

## Where to go next

* [Getting Started](generated/examples/getting_started.md) reconstructs a CT slice and explains
  tomography and Tomograms along the way.
* The [tutorials](generated/tutorials/slices.md) cover stacks of slices, time series, coupled coil
  data, penalties, undersampled data and parallel reconstruction.
* The how-to guides answer specific tasks, from passing operators of other packages to
  [connecting a modality package](generated/howto/modality.md).
* The [explanation](generated/explanation/tomography.md) covers the background and the design.

## Related packages

* [Tomograms.jl](https://github.com/JuliaImageRecon/Tomograms.jl): images together with their
  grid and coordinate system; the domains and results of Tomograph.
* [RegularizedLeastSquares.jl](https://github.com/JuliaImageRecon/RegularizedLeastSquares.jl):
  the solvers Tomograph uses.
* [LinearOperatorCollection.jl](https://github.com/JuliaImageRecon/LinearOperatorCollection.jl):
  FFT, NFFT, wavelet and other operators used in the examples.
* [CTOperators.jl](https://github.com/JuliaImageRecon/CTOperators.jl): CT projectors on CPUs and
  GPUs, used in the examples.
* [MRIReco.jl](https://github.com/MagneticResonanceImaging/MRIReco.jl) and
  [MPIReco.jl](https://github.com/MagneticParticleImaging/MPIReco.jl): reconstruction packages for
  MRI and MPI, whose problems Tomograph is designed to express.
