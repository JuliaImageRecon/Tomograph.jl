# # Share or Copy Operators Across Blocks
#
# Building an operator can be expensive: a system matrix is loaded from disk, a non-uniform FFT
# plans its transforms. Blocks decide how often that happens by where it is built. Tomograph
# calls the code of every block once, in the order of the nesting, and never copies an operator:
# what a block receives is what its function built or captured.

using Tomograph, Tomograms, LinearAlgebra
using Tomograph: Context, Blocks, DataTerm, LinearInverseProblem, Penalty, L2, CGNRSpec

grid = GridGeometry((4, 4))
xdomain = ImageDomain(grid; axes=(x=GridAxis(1), y=GridAxis(2), frame=1:3))
builds = Ref(0)
operator() = (builds[] += 1; Matrix(1.0I, 16, 16))
solveit(blocks) = Tomograph.solve(LinearInverseProblem(xdomain, blocks; penalties=[Penalty(L2(1e-6))]), CGNRSpec();
                                  ctx=Context(Vector{Float64}), eltype=Float64)
nothing #hide

# ## One operator for all blocks
#
# Built outside the blocks and captured, one operator serves every block:

builds[] = 0
A = operator()
solveit(Blocks(:frame, 3) do f, ctx
  DataTerm(A=A, b=fill(Float64(f), 16))
end)
builds[]

# ## One operator per block
#
# Built inside the block function, every block gets its own:

builds[] = 0
solveit(Blocks(:frame, 3) do f, ctx
  DataTerm(A=operator(), b=fill(Float64(f), 16))
end)
builds[]

# ## Shared at one level, separate at another
#
# With nested blocks, an operator built in an outer block is shared by its inner blocks; see
# [Write Blocks with Macros](@ref).
#
# ## Operators with state
#
# Many operators keep buffers for their products, so two products with the same operator must not
# run at the same time. Today Tomograph solves the blocks one after another, and a shared
# operator is safe. When blocks run in parallel, a shared operator must be safe to use from
# several tasks at once, or each block must get its own copy. Which one is cheaper, and whether an
# operator is safe, only the modality knows; Tomograph will not copy or lock operators for it.
