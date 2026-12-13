# # Write Separable Problems with Macros
#
# The reconstruction loop of a modality package is often nested: slices, then repetitions, then time
# frames, with operators built at some level and shared below it. The macros [`@separable`](@ref
# Tomograph.@separable) and [`@problem`](@ref Tomograph.@problem) keep the shape of that loop and
# turn it into nested [`Separable`](@ref Tomograph.Separable).

using Tomograph, Tomograms, LinearAlgebra

# A toy acquisition: 3 slices of 4 × 4 pixels, measured twice each. The operator depends on the
# slice, and the data on slice and repetition. `encoding` counts how often it is called.

nz, nrep = 3, 2
grid = GridGeometry((4, 4, nz))
xdomain = ImageDomain(grid; axes=(x=GridAxis(1), y=GridAxis(2), z=GridAxis(3), repetition=1:nrep))
calls = Ref(0)
encoding(z) = (calls[] += 1; Matrix(1.0I, 16, 16) .+ 0.1z)
data(z, r) = encoding(z) * fill(Float64(10z + r), 16)
nothing #hide

# ## Writing the loop
#
# Each `@separate` line separates the problem along a dimension of the domain, named as in the
# domain. Its range is always `1:n`, the numbers of the subproblems. The statements after it run
# once per subproblem of that dimension. The keywords before the body are those of
# `TomographicProblem`; `storage` is required, since the data are only built when the problem is
# solved. The operator is built once per slice and shared by both repetitions:

problem = @problem xdomain storage = Vector{Float64} penalties = [L2(1e-6)] begin
  @separate z in 1:nz
  E = encoding(z)
  @separate repetition in 1:nrep
  DataTerm(A=E, b=E * fill(Float64(10z + repetition), 16))
end

# Building the problem runs none of the code of the subproblems yet. `solve` runs it once per
# subproblem:

calls[] = 0
reco = solve(problem, CGNRSpec(; iterations=20))
calls[], parent(reco)[1, 1, :, :]

# The output shows three calls of `encoding` for six subproblems, and the value of pixel (1, 1) of
# every slice (rows) and repetition (columns), `10z + repetition`. Moving `E = encoding(z)` below
# the second `@separate` would build it once per subproblem, six times. Statements before the first
# `@separate` run once, when the problem is built.
#
# ## Naming a dimension differently in the data
#
# When the dimension has another name in the measured data than in the image, `=>` gives both. The
# problem separates along `z` of the image, and `slice` is only a label, shown when the problem is
# printed:

separable = @separable begin
  @separate z in 1:nz => :slice
  E = encoding(z)
  @separate repetition in 1:nrep
  DataTerm(A=E, b=E * fill(Float64(10z + repetition), 16))
end
separable

# ## Using the storage type and helper functions
#
# `@storage` is the storage type of the context, the problem's `storage`, for building operators and
# data on the right device. It is available after the first `@separate`. Helper functions receive
# the context with `@context` and may use `@storage` themselves:

function devicedata(z, r, @context)
  convert(@storage, data(z, r))
end
separable = @separable begin
  @separate z in 1:nz
  E = encoding(z)
  @separate repetition in 1:nrep
  DataTerm(A=E, b=devicedata(z, repetition, @context))
end
separable

# ## Expanding the macros
#
# `@separable` writes nested `Separable` with `do` blocks and nothing else. The first problem above
# is

problem = TomographicProblem(xdomain, Separable(:z, nz) do z, ctx
  E = encoding(z)
  Separable(:repetition, nrep) do repetition, ctx
    DataTerm(A=E, b=E * fill(Float64(10z + repetition), 16))
  end
end; storage=Vector{Float64}, penalties=[L2(1e-6)])

# When every subproblem has the same term, `Separable(:repetition, term, nrep)` shares one term
# without a function; when the terms exist already, `Separable(:repetition, [term1, term2])` takes
# them as a vector.
