# # Run on the GPU
#
# Tomograph doesn't move data to a device. The operators and the data of a block live where the
# block function puts them, and the solver backend computes where they are. To run on a GPU, the
# block functions build them there. The [`Context`](@ref Tomograph.Context) passed to `solve`
# carries the storage type, and the block functions read it.
#
# This page shows the code for an NVIDIA GPU with CUDA.jl. The documentation is built without a
# GPU, so it runs the same code with CPU arrays; only the line that chooses the array type
# differs.
#
# !!! note
#     The device tests of Tomograph run with `julia test/gpu/run.jl <backend>`. They have passed
#     with JLArrays (GPU arrays on the CPU) and on an AMD GPU with AMDGPU.jl; CUDA and Metal are
#     not tested yet.

using Tomograph, Tomograms, CTOperators, LinearOperatorCollection
include(joinpath(pkgdir(Tomograph), "docs", "utils", "data.jl")) #hide
include(joinpath(pkgdir(Tomograph), "docs", "utils", "figures.jl")) #hide

# ## Choose the array type
#
# ```julia
# using CUDA
# gpu = CuArray
# ```
gpu = Array #hide
nothing #hide

# AMD GPUs use `ROCArray` of AMDGPU.jl, Apple GPUs `MtlArray` of Metal.jl (without `Float64`).
#
# ## Build operators and data on the device
#
# We use a stack of slices as in [Reconstruct a Stack of Slices](@ref). The context holds the
# vector type of the device. A block function reads it with `storage(ctx)` and builds its operator
# and data there. The projector of CTOperators.jl takes the array type as `storage`:

n, nz = 128, 2
volume = GridGeometry((n, n, nz); spacing=(1.0, 1.0, 8.0), center=(0, 0, 0))
truth = Float32.(volume_phantom(volume))
slice = GridGeometry((n, n); center=(0, 0))
scan = parallel_beam(; angles=range(0, pi, 181)[1:180], nu=192, nv=1, du=1.0)
sinograms = [Array(JosephProjector(slice, scan) * truth[:, :, z]) for z in 1:nz]

blocks = Blocks(:z, nz) do z, ctx
  S = storage(ctx)                                          # CuVector{Float32} on the GPU
  A = JosephProjector(slice, scan; storage=gpu)
  DataTerm(A=A, AHA=normalOperator(A), b=convert(S, vec(sinograms[z])))
end
xdomain = ImageDomain(volume; axes=(x=GridAxis(1), y=GridAxis(2), z=GridAxis(3)))
problem = LinearInverseProblem(xdomain, blocks; penalties=[L2(1.0)])
nothing #hide

# ## Solve
#
# The context is passed to every block function. The solver then computes with the arrays the
# block functions built:

ctx = Context(gpu{Float32,1})
reco = solve(problem, CGNRSpec(; iterations=30); ctx, eltype=Float32)
summary(reco)

# The solution of each block is computed on the device and copied to the host, into the result.
# The result is a `Tomogram` in host memory.

images_figure(["slice $z" => reco[z=z] for z in 1:nz]; colorrange=(0, 0.4)) #hide

# ## What must run on the device
#
# Everything the solver touches must be on the device: the operator, its normal operator, the
# data, an initial guess, and the operators of penalties (a transform, a basis). Mixing host and
# device arrays usually raises an error from the GPU package, or falls back to slow element-wise
# access. Operators of LinearOperatorCollection.jl take the storage type as the keyword `S`, for
# example `FFTOp(ComplexF32; shape, S=CuVector{ComplexF32})`.
#
# The tests of Tomograph run the main solvers, transforms, penalties restricted with
# [`OnPart`](@ref Tomograph.OnPart) and threaded blocks on GPU arrays (`test/gpu/run.jl`).
# Different L2 weights per part of a [`JointDomain`](@ref Tomograph.JointDomain), which only
# Kaczmarz's method takes, are built on the host and not tested on a device.
