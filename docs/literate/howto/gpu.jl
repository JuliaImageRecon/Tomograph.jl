# # Run on the GPU
#
# Tomograph doesn't move data to a device. The operators and the data of a subproblem live where the
# function of the `Separable` puts them, and the solver backend computes where they are. To run on
# a GPU, the function builds them there. The problem's `storage` names the array type, and the
# function reads it from the [`Context`](@ref Tomograph.Context) it receives.
#
# This page shows the code for an NVIDIA GPU with CUDA.jl. The documentation is built without a
# GPU, so it runs the same code with CPU arrays; only the line that chooses the array type
# differs.

using Tomograph, Tomograms, CTOperators, LinearOperatorCollection
include(joinpath(pkgdir(Tomograph), "docs", "utils", "data.jl")) #hide
include(joinpath(pkgdir(Tomograph), "docs", "utils", "figures.jl")) #hide

# ## Choosing the array type
#
# ```julia
# using CUDA
# gpu = CuArray
# ```
gpu = Array #hide
nothing #hide

# AMD GPUs use `ROCArray` of AMDGPU.jl, Apple GPUs `MtlArray` of Metal.jl (without `Float64`).
#
# ## Building operators and data on the device
#
# We use a stack of slices as in [Reconstruct a Stack of Slices](@ref). The problem's `storage` is
# the vector type of the device, and the context holds it. A function reads it with `storage(ctx)`
# and builds its operator and data there. The projector of CTOperators.jl takes the array type as
# `storage`:

n, nz = 128, 2
volume = GridGeometry((n, n, nz); spacing=(1.0, 1.0, 8.0), center=(0, 0, 0))
truth = Float32.(volume_phantom(volume))
slice = GridGeometry((n, n); center=(0, 0))
scan = parallel_beam(; angles=range(0, pi, 181)[1:180], nu=192, nv=1, du=1.0)
sinograms = [Array(JosephProjector(slice, scan) * truth[:, :, z]) for z in 1:nz]

perslice = Separable(:z, nz) do z, ctx
  S = storage(ctx)                                          # CuVector{Float32} on the GPU
  A = JosephProjector(slice, scan; storage=gpu)
  DataTerm(A=A, AHA=normalOperator(A), b=convert(S, vec(sinograms[z])))
end
xdomain = ImageDomain(volume; axes=(x=GridAxis(1), y=GridAxis(2), z=GridAxis(3)))
problem = TomographicProblem(xdomain, perslice; storage=gpu{Float32,1}, penalties=[L2(1.0)])
nothing #hide

# ## Solving on the device
#
# The context is passed to every call of the function. The solver then computes with the arrays it
# built:

reco = solve(problem, CGNRSpec(; iterations=30))
summary(reco)

# The solution of each subproblem is computed on the device and copied to the host, into the result.
# The result is a `Tomogram` in host memory.

images_figure(["slice $z" => reco[z=z] for z in 1:nz]; colorrange=(0, 0.4)) #hide

# ## What must run on the device
#
# Everything the solver touches must be on the device: the operator, its normal operator, the
# data, an initial guess, and the operators of penalties (a transform, a basis). Mixing host and
# device arrays usually raises an error from the GPU package, or falls back to slow element-wise
# access. Operators of LinearOperatorCollection.jl take the storage type as the keyword `S`, for
# example `FFTOp(ComplexF32; shape, S=CuVector{ComplexF32})`.

