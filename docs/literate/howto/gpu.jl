# # Run on the GPU
#
# Tomograph moves no data itself. The operators and the data of a block live where the block
# function puts them, and the solver backend computes where they are. To run on a GPU, build them
# there: the [`Context`](@ref Tomograph.Context) passed to `solve` carries the storage type, and
# the block functions read it.
#
# This page shows the code for an NVIDIA GPU with CUDA.jl. The documentation is built without a
# GPU, so it runs the same code with CPU arrays: only the line that chooses the array type
# differs.

using Tomograph, Tomograms, CTOperators, LinearOperatorCollection
using Tomograph: Context, Blocks, DataTerm, LinearInverseProblem, Penalty, L2, CGNRSpec, storage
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
# A stack of slices as in [Reconstruct a Stack of Slices](@ref). The context holds the vector type
# of the device; a block function reads it with `storage(ctx)` and builds its operator and data
# there. The projector of CTOperators.jl takes the array type as `storage`:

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
problem = LinearInverseProblem(xdomain, blocks; penalties=[Penalty(L2(1.0))])
nothing #hide

# ## Solve
#
# The context says which vector type the solver works with:

ctx = Context(gpu{Float32,1})
reco = Tomograph.solve(problem, CGNRSpec(; iterations=30); ctx, eltype=Float32)
summary(reco)

# The solution of each block is computed on the device and copied into the result, a `Tomogram`
# in host memory.

images_figure(["slice $z" => reco[z=z] for z in 1:nz]; colorrange=(0, 0.4)) #hide

# ## What must run on the device
#
# Everything the solver touches: the operator, its normal operator, the data, and the operators
# inside penalties (a transform, a basis). Mixing host and device arrays raises an error from the
# GPU package. Operators of LinearOperatorCollection.jl take the storage type as the keyword `S`,
# for example `FFTOp(ComplexF32; shape, S=CuVector{ComplexF32})`.
