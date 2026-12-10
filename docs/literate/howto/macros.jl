# # Write Blocks with Macros
#
# The reconstruction loop of a modality package is often nested: slices, then repetitions, then
# time frames, with operators built at some level and shared below it. The macros
# [`@blocks`](@ref Tomograph.@blocks) and [`@problem`](@ref Tomograph.@problem) keep the shape of
# that loop and turn it into nested [`Blocks`](@ref Tomograph.Blocks).

using Tomograph, Tomograms, LinearAlgebra
using Tomograph: Context, Blocks, DataTerm, LinearInverseProblem, Penalty, L2, CGNRSpec, @blocks, @problem, @storage,
                 @context

# A toy acquisition: 3 slices of 4 × 4 pixels, measured twice each. The operator depends on the
# slice, and the data on slice and repetition. `encoding` counts how often it is called.

nz, nrep = 3, 2
grid = GridGeometry((4, 4, nz))
xdomain = ImageDomain(grid; axes=(x=GridAxis(1), y=GridAxis(2), z=GridAxis(3), repetition=1:nrep))
calls = Ref(0)
encoding(z) = (calls[] += 1; Matrix(1.0I, 16, 16) .+ 0.1z)
data(z, r) = encoding(z) * fill(Float64(10z + r), 16)
nothing #hide

# ## The loop
#
# Each `@independent` line starts an axis of the domain, named as in the domain. Its range is
# always `1:n`, the numbers of the blocks. The statements after it run once per block of that axis.
# The operator is built once per slice and shared by both repetitions:

problem = @problem xdomain penalties = [Penalty(L2(1e-6))] begin
  @independent z in 1:nz
  E = encoding(z)
  @independent repetition in 1:nrep
  DataTerm(A=E, b=E * fill(Float64(10z + repetition), 16))
end

# Building the problem runs none of the block code yet. `solve` runs it once per block:

calls[] = 0
reco = Tomograph.solve(problem, CGNRSpec(; iterations=20); ctx=Context(Vector{Float64}), eltype=Float64)
calls[], parent(reco)[1, 1, :, :]

# The output shows three calls of `encoding` for six blocks, and the value of pixel (1, 1) of every
# slice (rows) and repetition (columns), `10z + repetition`. Moving `E = encoding(z)` below the
# second `@independent` would build it once per block, six times. Statements before the first
# `@independent` run once, when the problem is built.
#
# ## Named data axes
#
# When the axis has another name in the measured data than in the image, `=>` gives both. The
# blocks run along `z` of the image, and `slice` is only a label, shown when the blocks are
# printed:

blocks = @blocks begin
  @independent z in 1:nz => :slice
  E = encoding(z)
  @independent repetition in 1:nrep
  DataTerm(A=E, b=E * fill(Float64(10z + repetition), 16))
end
blocks

# ## Storage and helper functions
#
# `@storage` is the storage type of the context passed to `solve`, for building operators and data
# on the right device. It is available after the first `@independent`. Helper functions receive
# the context with `@context` and may use `@storage` themselves:

function devicedata(z, r, @context)
  convert(@storage, data(z, r))
end
blocks = @blocks begin
  @independent z in 1:nz
  E = encoding(z)
  @independent repetition in 1:nrep
  DataTerm(A=E, b=devicedata(z, repetition, @context))
end
blocks

# ## What the macros expand to
#
# `@blocks` writes nested `Blocks` with `do` blocks and nothing else. The first problem above is

problem = LinearInverseProblem(xdomain, Blocks(:z, nz) do z, ctx
  E = encoding(z)
  Blocks(:repetition, nrep) do repetition, ctx
    DataTerm(A=E, b=E * fill(Float64(10z + repetition), 16))
  end
end; penalties=[Penalty(L2(1e-6))])

# When every block has the same term, `Blocks(:repetition, term, nrep)` shares one term without a
# function; when the terms exist already, `Blocks(:repetition, [term1, term2])` takes them as a
# vector.
